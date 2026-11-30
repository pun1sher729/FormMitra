from __future__ import annotations

import asyncio
import re
import time
import uuid
from collections import deque
from dataclasses import dataclass
from dataclasses import field
from typing import Any

from loguru import logger
from pipecat.frames.frames import BotStartedSpeakingFrame
from pipecat.frames.frames import BotStoppedSpeakingFrame
from pipecat.frames.frames import EndFrame
from pipecat.frames.frames import Frame
from pipecat.frames.frames import InputAudioRawFrame
from pipecat.frames.frames import InterimTranscriptionFrame
from pipecat.frames.frames import OutputTransportMessageUrgentFrame
from pipecat.frames.frames import ProposedUserStartedSpeakingFrame
from pipecat.frames.frames import ProposedUserStoppedSpeakingFrame
from pipecat.frames.frames import TranscriptionFrame
from pipecat.frames.frames import TTSAudioRawFrame
from pipecat.frames.frames import TTSSpeakFrame
from pipecat.frames.frames import TTSStartedFrame
from pipecat.frames.frames import UserStartedSpeakingFrame
from pipecat.frames.frames import UserStoppedSpeakingFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams
from pipecat.pipeline.worker import PipelineWorker
from pipecat.pipeline.worker import ProcessorUnusablePolicy
from pipecat.processors.frame_processor import FrameDirection
from pipecat.processors.frame_processor import FrameProcessor
from pipecat.processors.frameworks.rtvi import RTVIClientMessageFrame
from pipecat.services.sarvam.stt import SarvamRealtimeSTTService
from pipecat.services.sarvam.tts import SarvamTTSService
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.connection import SmallWebRTCConnection
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport
from pipecat.turns.user_stop import ExternalUserTurnStopStrategy
from pipecat.turns.user_turn_processor import UserTurnProcessor
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner

from . import confirmation
from . import language as language_module
from . import llm
from . import session_lifecycle
from . import turn_control
from .activity import Activity
from .activity import Op
from .agent.controller import unspoken_tail
from .config import settings
from .database import connect
from .engine import FormMitraError
from .engine import get_state
from .engine import preview_updates
from .engine import process_message
from .filler import FILLER_MODES
from .filler import FillerController
from .filler import FillerPolicy
from .filler import QueuedSpeech
from .filler import SpeechQueue
from .filler import SpeechState
from .filler_clips import Clip
from .filler_clips import Lang
from .filler_clips import Step
from .filler_clips import Subject
from .filler_clips import cached_speech
from .filler_clips import pick_clip
from .filler_metrics import FillerTelemetry
from .rag_agent import prefetch_chunk_id
from .replies import reply
from .speech_cache import CachedSpeechFrame
from .speech_cache import CachedSpeechProcessor
from .voice_hooks import LanguagePolicy
from .voice_hooks import SilenceWatchdog
from .voice_hooks import TurnGate
from .voice_hooks import TurnLanguage

SPEECH_KEY = "formmitra_speech_key"
GOODBYE_PLAYBACK_CAP_S = 10.0
REPLY_MAX_CHARS = 320
# A streamed reply's remaining tail may still use this much, so a closing
# question is never cut for lack of budget.
STREAM_TAIL_MIN_CHARS = 160
# How long the agent thread waits for one streamed sentence to be queued.
STREAM_HANDOFF_TIMEOUT_S = 5.0
# After the user stops speaking, how long to wait for an accepted turn before
# treating the sound as a blip (no transcript) and re-arming the silence timer.
USER_QUIET_GRACE_S = 1.5

WELCOME_MESSAGE = reply(
    "welcome", confirmation.lang_for(settings.default_reply_style)
)


@dataclass
class TurnLatency:
    generation_id: str | None = None
    speech_started_at: float | None = None
    first_partial_at: float | None = None
    final_transcript_at: float | None = None
    agent_finished_at: float | None = None
    tts_queued_at: float | None = None
    tts_started_generation: str | None = None
    filler_queued_at: float | None = None
    filler_turn_id: str | None = None
    gate_ignored: int = 0
    lock_ms: int | None = None


@dataclass
class _StreamedReply:
    """Sentences of one turn's reply already sent to speech."""

    sentences: list[str] = field(default_factory=list)
    chars: int = 0
    closed: bool = False


class BotSpeechMicGate(FrameProcessor):
    """Keeps the user's audio from the STT while the bot is speaking.

    Sits between the transport input and the STT. Bot speaking frames reach
    it upstream from the output transport. While the bot speaks, and for a
    short tail afterwards (room echo), mic audio is replaced with silence so
    the STT keeps a continuous stream but hears nothing.
    """

    def __init__(self, enabled: bool = True, tail_s: float = 0.3) -> None:
        super().__init__()
        self._enabled = enabled
        self._tail_s = tail_s
        self._bot_speaking = False
        self._open_at = 0.0

    @property
    def muted(self) -> bool:
        """Whether mic audio is currently withheld from the STT."""
        return self._enabled and (
            self._bot_speaking or time.monotonic() < self._open_at
        )

    async def process_frame(
        self, frame: Frame, direction: FrameDirection
    ) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
            self._open_at = time.monotonic() + self._tail_s
        elif isinstance(frame, InputAudioRawFrame) and self.muted:
            frame.audio = bytes(len(frame.audio))
        await self.push_frame(frame, direction)


# A danda ends a sentence even with no space after it ("hai.Ab").
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|(?<=\u0964)\s*(?=\S)")
_MUST_KEEP = re.compile(r"submitted|bheja nahi gaya", re.IGNORECASE)


def _cut_at_word(text: str, limit: int) -> str:
    """Cuts `text` to at most `limit` characters, ending with a period."""
    cut = text[: max(limit - 1, 0)]
    space = cut.rfind(" ")
    if space >= len(cut) // 2:
        cut = cut[:space]
    cut = cut.rstrip(" ,;:.!?")
    return f"{cut}." if cut else ""


def cap_reply(text: str, max_total: int = REPLY_MAX_CHARS) -> str:
    """Trims a reply to `max_total` characters at a sentence boundary.

    Whole sentences are kept while they fit. A final question or "not
    submitted" sentence is always kept when it fits. If the first sentence
    alone is too long, it is cut at the last word that fits and ended with a
    period. The result never exceeds `max_total` characters.

    Args:
        text: The reply text.
        max_total: Maximum number of characters to speak.

    Returns:
        The reply, unchanged when it already fits.
    """
    text = text.strip()
    if len(text) <= max_total:
        return text
    sentences = _SENTENCE_END.split(text)
    last = sentences[-1] if len(sentences) > 1 else ""
    must_keep = last.endswith("?") or bool(_MUST_KEEP.search(last))
    if must_keep and len(last) <= max_total:
        sentences = sentences[:-1]
        budget = max_total - len(last) - 1
    else:
        last = ""
        budget = max_total
    kept = ""
    for sentence in sentences:
        candidate = f"{kept} {sentence}".strip()
        if len(candidate) > budget:
            break
        kept = candidate
    if last:
        if not kept:
            kept = _cut_at_word(sentences[0], budget)
        return f"{kept} {last}".strip()
    if kept:
        return kept
    return _cut_at_word(text, max_total)


def split_for_tts(
    text: str, max_chars: int = 120, max_total: int = REPLY_MAX_CHARS
) -> list[str]:
    """Splits a reply into phrases for TTS, capped at `max_total` characters.

    Args:
        text: The reply text.
        max_chars: Longest single phrase.
        max_total: Hard cap on the characters spoken (sentence boundary).

    Returns:
        The phrases to speak, in order. Empty when there is no text.
    """
    text = cap_reply(text, max_total)
    sentences = [
        item.strip()
        for item in re.split(_SENTENCE_END, text.strip())
        if item.strip()
    ]
    phrases: list[str] = []
    for sentence in sentences:
        remaining = sentence
        while len(remaining) > max_chars:
            split_at = max(
                remaining.rfind(separator, 0, max_chars + 1)
                for separator in (", ", "; ", ": ", " ")
            )
            if split_at < max_chars // 2:
                split_at = max_chars
            phrases.append(remaining[:split_at].strip())
            remaining = remaining[split_at:].lstrip(" ,;:")
        if remaining:
            phrases.append(remaining)
    return phrases


def _is_hinglish(transcript: str) -> bool:
    lowered = transcript.casefold()
    return bool(re.search(r"[\u0900-\u097f]", transcript)) or any(
        token in lowered.split()
        for token in (
            "kya",
            "mujhe",
            "mera",
            "meri",
            "batao",
            "nahi",
            "haan",
            "badlo",
            "ruko",
        )
    )


def context_filler(transcript: str, hinglish: bool | None = None) -> str:
    """Picks a legacy filler line for the transcript.

    Args:
        transcript: The user's final transcript.
        hinglish: Whether to answer in Hinglish. None guesses from the
            transcript; the voice layer passes the turn language instead so
            the line matches the language TTS was switched to.

    Returns:
        The filler text.
    """
    lowered = transcript.casefold()
    is_hinglish = _is_hinglish(transcript) if hinglish is None else hinglish
    if any(
        token in lowered
        for token in ("correct", "change", "update", "badlo", "galat", "sorry")
    ):
        return (
            "Ek pal, main correction ko safely check kar raha hoon."
            if is_hinglish
            else "One moment, I’m checking that correction safely."
        )
    if any(
        token in lowered
        for token in (
            "document",
            "proof",
            "aadhaar",
            "eligible",
            "why",
            "what does",
            "kya",
        )
    ):
        return (
            "Ek pal, main reviewed guidance check kar raha hoon."
            if is_hinglish
            else "One moment, I’m checking the reviewed guidance."
        )
    if any(
        token in lowered
        for token in ("review", "recap", "what is left", "missing", "progress")
    ):
        return (
            "Ek pal, main aapka saved draft check kar raha hoon."
            if is_hinglish
            else "One moment, I’m checking your saved draft."
        )
    if any(
        token in lowered
        for token in ("date", "pin", "name", "address", "number", "dob")
    ):
        return (
            "Ek pal, main us detail ko carefully check kar raha hoon."
            if is_hinglish
            else "One moment, I’m checking that detail carefully."
        )
    return (
        "Ek pal, main isko dhyan se dekh raha hoon."
        if is_hinglish
        else "One moment while I work through that."
    )


class FormConversationProcessor(FrameProcessor):

    def __init__(
        self,
        session_id: str,
        latency: TurnLatency,
        active_field: str | None,
        *,
        filler_mode: str | None = None,
        filler_policy: FillerPolicy | None = None,
        speech_state: SpeechState | None = None,
        telemetry: FillerTelemetry | None = None,
        language: LanguagePolicy | None = None,
        gate: TurnGate | None = None,
        watchdog: SilenceWatchdog | None = None,
        completed: bool = False,
    ) -> None:
        super().__init__()
        self._session_id = session_id
        self._latency = latency
        self._turn_index = 0
        self._active_generation = 0
        self._agent_task: asyncio.Task[Any] | None = None
        self._filler_task: asyncio.Task[Any] | None = None
        self._filler_emitted = False
        self._prefetched_card_id: str | None = None
        self._active_field = active_field
        self._candidate_signature: tuple[tuple[str, str], ...] = ()
        mode = filler_mode or settings.voice_filler_mode
        if mode not in FILLER_MODES:
            logger.warning("Unknown VOICE_FILLER_MODE {!r}; using legacy", mode)
            mode = "legacy"
        self._filler_mode = mode
        self._filler_policy = filler_policy or (
            FillerPolicy.from_settings(settings) if mode == "activity" else None
        )
        self._filler: FillerController | None = None
        self._speech_state = speech_state or SpeechState()
        self._speech_queue = SpeechQueue()
        self._recent_clips: deque[str] = deque(maxlen=8)
        self.telemetry = telemetry or FillerTelemetry()
        self._last_turn_id: str | None = None
        self._language = language or language_module.build(settings, session_id)
        self._gate = gate or turn_control.build(settings)
        self._watchdog = watchdog or session_lifecycle.build(
            settings,
            speak=self._silence_speak,
            end=self._silence_end,
            current_language=self._language.current,
            session_id=session_id,
            emit=self._queue_message,
        )
        self._awaiting: str | None = None
        self._silence_audio = False
        self._completed = completed
        self._auto_end_task: asyncio.Task[Any] | None = None
        self._goodbye_done: asyncio.Event | None = None
        self._answer_audio_turn_id: str | None = None
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._prewarm_task: asyncio.Future[Any] | None = None
        self._quiet_task: asyncio.Future[Any] | None = None
        self._auto_end_committed = False
        self._ending_written = False
        self._goodbye_expected = 0
        self._goodbye_stops = 0
        if (reg := getattr(self._gate, "set_lock_listener", None)) is not None:
            reg(self._on_lock_change)
        if (attach := getattr(self._gate, "attach_watchdog", None)) is not None:
            attach(self._watchdog)

    @property
    def gate(self) -> TurnGate:
        """The turn gate, shared with the turn-start strategy."""
        return self._gate

    @property
    def watchdog(self) -> SilenceWatchdog:
        """The silence watchdog, read by the turn-start strategy."""
        return self._watchdog

    def _on_lock_change(
        self, locked: bool, turn_id: str, reason: str, held_ms: int
    ) -> None:
        """Sends `input_locked` and records the lock duration."""
        if not locked:
            self._latency.lock_ms = held_ms
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        task = asyncio.ensure_future(
            self._message(
                {
                    "type": "input_locked",
                    "locked": locked,
                    "turn_id": turn_id,
                    "reason": reason,
                }
            )
        )
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    def _watchdog_call_gate(self, name: str, *args: Any) -> None:
        """Calls an optional turn-gate hook."""
        if (hook := getattr(self._gate, name, None)) is not None:
            hook(*args)

    def _end_gate_turn(self, turn_id: str, reason: str) -> None:
        if (ended := getattr(self._gate, "on_turn_ended", None)) is not None:
            ended(turn_id, reason)

    def _turn_task_done(self, turn_id: str, task: asyncio.Task[Any]) -> None:
        turn_control.clear_voice_turn(self._session_id, turn_id)

    async def _tts_language(self, lang: TurnLanguage) -> None:
        """Switches TTS to the turn's language when stream 04 provides it."""
        apply = getattr(language_module, "apply_tts_language", None)
        if apply is not None:
            await apply(self, lang)

    def _watchdog_call(self, name: str, *args: Any) -> None:
        """Calls an optional watchdog hook that older watchdogs may lack."""
        if (hook := getattr(self._watchdog, name, None)) is not None:
            hook(*args)

    def _prewarm_llm(self) -> None:
        """Fire-and-forget LLM warm-up on a partial transcript."""
        if not settings.llm_prewarm_on_partial:
            return
        if getattr(self._gate, "input_frozen", False):
            return
        if self._prewarm_task is not None and not self._prewarm_task.done():
            return
        task = self._prewarm_task = asyncio.ensure_future(
            asyncio.to_thread(llm.prewarm)
        )
        self._background_tasks.add(task)
        task.add_done_callback(self._prewarm_done)

    def _prewarm_done(self, task: asyncio.Task[Any]) -> None:
        self._background_tasks.discard(task)
        if task.cancelled():
            return
        if (error := task.exception()) is not None:
            logger.debug("LLM prewarm failed: {}", error)

    @property
    def _processing(self) -> bool:
        return self._agent_task is not None and not self._agent_task.done()

    def _note_answer_audio(self, turn_id: str | None) -> None:
        if turn_id is not None and turn_id != self._answer_audio_turn_id:
            self._answer_audio_turn_id = turn_id
            self._gate.on_answer_audio_started(turn_id)

    async def cleanup(self) -> None:
        """Stops the watchdog and abandons any running turn at pipeline end.

        The generation bump makes `is_current` false, so a turn still
        running in a worker thread cannot commit after the call is gone.
        """
        self._watchdog.stop()
        self._cancel_auto_end()
        self._cancel_quiet_check()
        self._active_generation += 1
        self._speech_queue.cancel_generation(self._active_generation)
        if self._agent_task is not None and not self._agent_task.done():
            self._agent_task.cancel()
        self._cancel_filler("cleanup")
        if (stop := getattr(self._gate, "shutdown", None)) is not None:
            stop()
        turn_control.set_voice_turn(self._session_id, None)
        await super().cleanup()

    async def _message(self, payload: dict[str, Any]) -> None:
        await self.push_frame(OutputTransportMessageUrgentFrame(payload))

    async def _queue_message(self, payload: dict[str, Any]) -> None:
        await self.queue_frame(OutputTransportMessageUrgentFrame(payload))

    async def _silence_speak(self, text: str, kind: str) -> None:
        """Queues a silence nudge or disconnect line (stream 05)."""
        key = self._speech_queue.queue_silence(
            kind,  # type: ignore[arg-type]
            self._active_generation,
            text,
            self._reply_lang(),
        )
        frame = TTSSpeakFrame(text, append_to_context=False)
        frame.metadata[SPEECH_KEY] = key
        await self.queue_frame(frame)

    async def _silence_end(self, reason: str) -> None:
        """Ends the call after the disconnect message finished playing."""
        await self.queue_frame(EndFrame(reason=reason))

    def _write_completed_ending(
        self, text: str
    ) -> tuple[dict[str, Any], bool, bool]:
        """Writes the completed teardown and tells whether it wrote one.

        Args:
            text: The goodbye line.

        Returns:
            The `session_ending` event, whether a new ending was recorded,
            and whether the session is still completed.
        """
        sql = (
            "SELECT COUNT(*) FROM events WHERE session_id=? "
            "AND event_type='session_ending'"
        )
        with connect() as db:
            before = db.execute(sql, (self._session_id,)).fetchone()[0]
        event = session_lifecycle.end_session(
            self._session_id, "completed", text
        )
        with connect() as db:
            after = db.execute(sql, (self._session_id,)).fetchone()[0]
            row = db.execute(
                "SELECT completed_at FROM sessions WHERE id=?",
                (self._session_id,),
            ).fetchone()
        return event, after > before, row is not None and bool(row[0])

    def _cancel_quiet_check(self) -> None:
        task, self._quiet_task = self._quiet_task, None
        if task is not None and not task.done():
            task.cancel()

    def _schedule_quiet_check(self) -> None:
        """Re-arms the silence timer if no turn follows the user's speech.

        A blank final (cough, VAD blip) produces no transcript, so nothing
        else would re-arm the timer that the speech start disarmed.
        """
        self._cancel_quiet_check()
        self._quiet_task = asyncio.ensure_future(self._quiet_check())

    async def _quiet_check(self) -> None:
        try:
            await asyncio.sleep(USER_QUIET_GRACE_S)
        except asyncio.CancelledError:
            return
        if (
            not self._processing
            and not self._speech_state.speaking
            and self._speech_queue.empty
        ):
            if self._completed:
                # Noise or a dropped utterance cancelled the auto-end; with
                # no turn to answer, nothing else would start it again.
                self._arm_auto_end_if_idle()
            else:
                self._watchdog.on_utterance_rejected()

    def _cancel_auto_end(self) -> None:
        self._goodbye_done = None
        self._auto_end_committed = False
        task, self._auto_end_task = self._auto_end_task, None
        if task is not None and not task.done():
            task.cancel()

    def _start_auto_end(self) -> None:
        if self._auto_end_committed:
            return  # The call is already ending.
        self._cancel_auto_end()
        self._auto_end_task = asyncio.ensure_future(self._auto_end())
        self._background_tasks.add(self._auto_end_task)
        self._auto_end_task.add_done_callback(self._background_tasks.discard)

    def _arm_auto_end_if_idle(self) -> None:
        """Starts the auto-end once a completed session has gone quiet.

        The bot-stopped handler only arms it when the agent turn is over, so
        a reply that finished speaking (streamed) before the turn ended would
        otherwise never end the call. A running auto-end is left alone; a
        bot start still cancels this one and the next stop re-arms it.
        """
        if not self._completed or self._speech_state.speaking:
            return
        if self._auto_end_task is not None and not self._auto_end_task.done():
            return
        self._start_auto_end()

    async def _auto_end(self) -> None:
        """Says goodbye and ends the call if the user stays quiet."""
        try:
            await asyncio.sleep(settings.voice_end_after_complete_s)
        except asyncio.CancelledError:
            return
        self._auto_end_committed = True
        lang = confirmation.lang_for(self._language.current().style)
        text = reply("complete.goodbye", lang)
        if not self._ending_written:
            # Once per completion: a barge-in during the goodbye must not
            # write a second `session_ending` when the goodbye restarts.
            try:
                event, wrote, completed = await asyncio.to_thread(
                    self._write_completed_ending, text
                )
            except FormMitraError:
                logger.warning("Could not record the completed teardown")
            else:
                if not completed:
                    # An edit cleared the completion: the session is live.
                    return
                self._ending_written = True
                if wrote:
                    await self._queue_message(event)
                # Already ended (a reconnect): no new event, but the call
                # still gets its goodbye and ends.
        self._goodbye_expected = len(split_for_tts(text))
        self._goodbye_stops = 0
        # EndFrame must not overtake the held goodbye speech: wait until
        # the goodbye has finished playing (capped in case playback fails).
        done = self._goodbye_done = asyncio.Event()
        await self._queue_answer(self._active_generation, text)
        try:
            await asyncio.wait_for(done.wait(), GOODBYE_PLAYBACK_CAP_S)
        except TimeoutError:
            logger.warning("Goodbye playback did not finish; ending anyway")
        await self.queue_frame(EndFrame(reason="completed"))

    def _start_completion_end(self, phrases: int) -> None:
        """Ends the call as soon as the approval turn's reply has played."""
        self._cancel_auto_end()
        self._auto_end_committed = True
        self._auto_end_task = asyncio.ensure_future(
            self._end_after_completion(phrases)
        )
        self._background_tasks.add(self._auto_end_task)
        self._auto_end_task.add_done_callback(self._background_tasks.discard)

    async def _end_after_completion(self, phrases: int) -> None:
        """Records the completed ending and ends the call, without a goodbye.

        Args:
            phrases: TTS phrases of the reply still to play; the call ends
                after the last one (capped in case playback fails).
        """
        lang = confirmation.lang_for(self._language.current().style)
        text = reply("complete.ready", lang)
        if not self._ending_written:
            try:
                event, wrote, completed = await asyncio.to_thread(
                    self._write_completed_ending, text
                )
            except FormMitraError:
                logger.warning("Could not record the completed teardown")
            else:
                if not completed:
                    return
                self._ending_written = True
                if wrote:
                    await self._queue_message(event)
        if phrases > 0 or self._speech_state.speaking:
            self._goodbye_expected = max(phrases, 1)
            self._goodbye_stops = 0
            done = self._goodbye_done = asyncio.Event()
            try:
                await asyncio.wait_for(done.wait(), GOODBYE_PLAYBACK_CAP_S)
            except TimeoutError:
                logger.warning("Completion reply did not finish; ending anyway")
        await self.queue_frame(EndFrame(reason="completed"))

    def _cancel_filler(
        self,
        reason: str = "cancelled",
        controller: FillerController | None = None,
    ) -> None:
        if self._filler_task and not self._filler_task.done():
            self._filler_task.cancel()
        target = controller or self._filler
        if target is not None:
            target.cancel(reason)

    def _controller_for(self, turn_id: str) -> FillerController | None:
        if self._filler is not None and self._filler.turn_id == turn_id:
            return self._filler
        return None

    def _start_activity_filler(
        self, turn_id: str, generation: int, lang: Lang
    ) -> None:
        if self._filler is not None:
            self._filler.cancel("superseded")
        assert self._filler_policy is not None
        used: list[Clip] = []

        def pick(
            step: Step, subject: Subject, from_subject: Subject
        ) -> str | None:
            clip = pick_clip(
                step,
                subject,
                lang,
                from_subject=from_subject,
                used_this_turn=tuple(used),
                session_recent=tuple(self._recent_clips),
            )
            if clip is None:
                return None
            used.append(clip)
            self._recent_clips.append(clip.id)
            return clip.text

        async def speak(text: str, tier: int, op: Op) -> None:
            clip = next(clip for clip in reversed(used) if clip.text == text)
            await self._speak_filler(
                clip, tier, turn_id, generation, controller.phase
            )

        controller = self._filler = FillerController(
            turn_id=turn_id,
            policy=self._filler_policy,
            is_current=lambda: generation == self._active_generation,
            speak=speak,
            pick=pick,
            wait_idle=self._speech_state.wait_idle,
        )
        self._filler.start(
            lambda coroutine: self.create_task(
                coroutine, name=f"formmitra-filler-{turn_id}"
            )
        )

    async def _speak_filler(
        self,
        clip: Clip,
        tier: int,
        turn_id: str,
        generation: int,
        phase: str | None = None,
    ) -> None:
        controller = self._controller_for(turn_id)
        if (
            generation != self._active_generation
            or controller is None
            or controller.stop_reason is not None
        ):
            return  # The answer is ready (or the turn is gone): too late.
        payload = {
            "type": "assistant_filler",
            "generation": generation,
            "text": clip.text,
            "turn_id": turn_id,
            "tier": tier + 1,
            "op": clip.op.value,
            "phase": phase,
            "clip_id": clip.id,
            "lang": clip.lang,
            "mode": "activity",
        }
        key = self._speech_queue.queue_filler(
            generation, clip.text, payload, turn_id, clip.lang
        )
        frame = TTSSpeakFrame(clip.text, append_to_context=False)
        frame.metadata[SPEECH_KEY] = key
        await self.queue_frame(frame)

    async def _queue_answer(
        self,
        generation: int,
        reply: str,
        turn_id: str | None = None,
        max_total: int = REPLY_MAX_CHARS,
    ) -> None:
        phrases = split_for_tts(reply, max_total=max_total)
        keys = self._speech_queue.queue_answer(
            generation, phrases, turn_id, self._reply_lang()
        )
        for phrase, key in zip(phrases, keys):
            if generation != self._active_generation:
                return
            frame = TTSSpeakFrame(phrase, append_to_context=False)
            frame.metadata[SPEECH_KEY] = key
            await self.queue_frame(frame)

    def _reply_lang(self) -> str:
        """Returns the reply-table language of the current turn."""
        return confirmation.lang_for(self._language.current().style)

    def _cached_frame(self, frame: TTSSpeakFrame, item: QueuedSpeech) -> Frame:
        """Swaps a fixed line for its cached audio when a clip exists.

        The line is looked up in its own language (`item.lang`), not the
        language last sent to TTS. Text is spoken for everything except
        fillers, which must stay out of the transcript.

        Args:
            frame: The released speech frame.
            item: The queued speech the frame belongs to.

        Returns:
            A `CachedSpeechFrame` on a cache hit, else the frame itself, so
            the line is spoken through live TTS.
        """
        lang = item.lang or getattr(self, "_tts_language_sent", None)
        audio = cached_speech(frame.text, lang or "hi")
        if audio is not None:
            return CachedSpeechFrame(
                audio=audio,
                text=frame.text,
                emit_text=item.kind != "filler",
            )
        return frame

    async def _release_speech(
        self, frame: TTSSpeakFrame, direction: FrameDirection
    ) -> None:
        """Queue boundary: queued speech comes back through here before TTS."""
        item = self._speech_queue.mark_started(frame.metadata.pop(SPEECH_KEY))
        if item is None:
            return
        if (
            item.kind == "filler"
            and item.turn_id is not None
            and item.turn_id == self._answer_audio_turn_id
        ):
            return  # Answer audio already started: a filler would trail it.
        if item.kind == "filler" and item.payload is not None:
            self._filler_emitted = True
            final_at = self._latency.final_transcript_at
            await self._message(
                {
                    **item.payload,
                    "delay_ms": (
                        round((time.perf_counter() - final_at) * 1000)
                        if final_at
                        else None
                    ),
                }
            )
            self._latency.filler_queued_at = time.perf_counter()
            self._latency.filler_turn_id = item.payload["turn_id"]
        self._speech_state.mark_released(item.kind)
        frame = self._cached_frame(frame, item)
        if item.kind in ("silence_nudge", "silence_disconnect"):
            self._silence_audio = True
        if item.kind == "answer":
            self._note_answer_audio(item.turn_id)
        if item.turn_id is not None:
            self.telemetry.released(
                item.kind,
                item.turn_id,
                time.perf_counter(),
                item.payload.get("clip_id") if item.payload else None,
            )
        await self.push_frame(frame, direction)

    async def _delayed_filler(
        self,
        transcript: str,
        turn_id: str,
        generation: int,
        turn_lang: TurnLanguage | None = None,
    ) -> None:
        try:
            await asyncio.sleep(settings.voice_filler_delay_ms / 1000)
            if generation != self._active_generation:
                return
            filler = context_filler(
                transcript,
                None if turn_lang is None else turn_lang.style != "english",
            )
            self._filler_emitted = True
            await self._queue_message(
                {
                    "type": "assistant_filler",
                    "generation": generation,
                    "text": filler,
                    "delay_ms": settings.voice_filler_delay_ms,
                }
            )
            self._latency.filler_queued_at = time.perf_counter()
            self._latency.filler_turn_id = turn_id
            await self.queue_frame(
                TTSSpeakFrame(filler, append_to_context=False)
            )
        except asyncio.CancelledError:
            return

    def _on_activity(self, activity: Activity, generation: int) -> None:
        if generation != self._active_generation:
            return
        final_at = self._latency.final_transcript_at
        since_final_ms = (
            round((time.perf_counter() - final_at) * 1000) if final_at else None
        )
        logger.debug(
            "activity turn_id={} op={} phase={} since_final_ms={}",
            activity.turn_id,
            activity.op,
            activity.phase,
            since_final_ms,
        )
        if controller := self._controller_for(activity.turn_id):
            controller.on_activity(activity)
        if activity.op is Op.RAG and activity.phase == "started":
            self.telemetry.rag_started(activity.turn_id, time.perf_counter())

    async def _finish_metrics(self, turn_id: str | None, reason: str) -> None:
        if self._filler_mode != "activity" or turn_id is None:
            return
        if snapshot := self.telemetry.finish(turn_id, reason):
            await self._message(snapshot)

    def _apply_completion(
        self, result: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Swaps in the "draft ready, not submitted" reply on completion.

        Args:
            result: The turn result from the engine.

        Returns:
            The (possibly updated) result and the `session_completed` message
            to send, or None when the turn did not complete the session or
            the result already carries that event.
        """
        state = result.get("state") or {}
        completed_at = state.get("completed_at")
        was_completed, self._completed = self._completed, bool(completed_at)
        if not completed_at or not was_completed:
            self._ending_written = False  # A new completion may end again.
        if not completed_at or was_completed:
            return result, None
        lang = confirmation.lang_for(self._language.current().style)
        text = reply("complete.ready", lang)
        result = {**result, "reply": text, "assistant_message": text}
        if any(
            event.get("type") == "session_completed"
            for event in result.get("ui_events", [])
        ):
            return result, None
        sid = self._session_id
        return result, {
            "type": "session_completed",
            "revision": result.get("revision"),
            "completed_at": completed_at,
            "pdf_url": f"/api/sessions/{sid}/draft.pdf",
            "json_url": f"/api/sessions/{sid}/draft.json",
        }

    async def _run_agent(
        self,
        transcript: str,
        turn_id: str,
        generation: int,
        lang: TurnLanguage | None = None,
    ) -> None:
        agent_started_at = time.perf_counter()
        loop = asyncio.get_running_loop()
        controller = self._controller_for(turn_id)

        def bridge(activity: Activity) -> None:
            loop.call_soon_threadsafe(self._on_activity, activity, generation)

        streamed = _StreamedReply()

        def on_sentence(text: str) -> None:
            # Runs in the agent's worker thread; waiting keeps the order.
            asyncio.run_coroutine_threadsafe(
                self._speak_streamed(text, turn_id, generation, streamed), loop
            ).result(timeout=STREAM_HANDOFF_TIMEOUT_S)

        try:
            state = await asyncio.to_thread(get_state, self._session_id)
            result = await asyncio.to_thread(
                process_message,
                self._session_id,
                message=transcript,
                turn_id=turn_id,
                idempotency_key=turn_id,
                expected_revision=state["revision"],
                is_current=lambda: generation == self._active_generation,
                on_activity=bridge,
                language=lang,
                on_reply_sentence=(
                    on_sentence if settings.voice_stream_reply else None
                ),
            )
        except FormMitraError as error:
            self._cancel_filler("error", controller)
            await self._finish_metrics(turn_id, "error")
            if generation != self._active_generation:
                self._end_gate_turn(turn_id, "stale")
                self._watchdog_call("on_turn_ended")
                return
            await self._queue_message(
                {
                    "type": "error",
                    "code": error.code,
                    "message": error.message,
                    "retryable": error.retryable,
                }
            )
            self._note_answer_audio(turn_id)
            await self.queue_frame(TTSSpeakFrame(error.message))
            return
        except asyncio.CancelledError:
            self._cancel_filler("cancelled", controller)
            self._end_gate_turn(turn_id, "cancelled")
            self._watchdog_call("on_turn_ended")
            raise
        except Exception:
            self._cancel_filler("error", controller)
            await self._finish_metrics(turn_id, "error")
            logger.exception("Asynchronous agent turn failed")
            self._end_gate_turn(turn_id, "error")
            if generation == self._active_generation:
                await self._queue_message(
                    {
                        "type": "error",
                        "code": "AGENT_TURN_FAILED",
                        "message": "I could not process that turn. Your saved draft is unchanged.",
                        "retryable": True,
                    }
                )
            # Nothing is spoken, so nothing else would re-arm the timer.
            self._watchdog_call("on_turn_ended")
            self._schedule_quiet_check()
            return
        if generation != self._active_generation:
            self._cancel_filler("stale", controller)
            await self._finish_metrics(turn_id, "stale")
            self._end_gate_turn(turn_id, "stale")
            self._watchdog_call("on_turn_ended")
            return
        self._cancel_filler("answer_ready", controller)
        now = time.perf_counter()
        if self._filler_mode == "activity" and not streamed.sentences:
            # Once streaming started, unstarted items are answer phrases.
            self._speech_queue.cancel_unstarted(generation)
            self.telemetry.answer_ready(turn_id, now, "answer_ready")
        self._active_field = result["state"].get("active_field")
        self._awaiting = result["state"].get("awaiting")
        self._watchdog_call_gate("note_awaiting", self._awaiting)
        self._candidate_signature = ()
        was_completed = self._completed
        result, completion = self._apply_completion(result)
        just_completed = self._completed and not was_completed
        generation_id = str(uuid.uuid4())
        self._latency.generation_id = generation_id
        self._latency.agent_finished_at = now
        self._latency.tts_queued_at = now
        self._latency.tts_started_generation = None
        final_at = self._latency.final_transcript_at or agent_started_at
        await self._queue_message(
            {
                "type": "turn_result",
                "generation_id": generation_id,
                "reply": result["reply"],
                "revision": result["revision"],
                "changes": result["changes"],
                "state": result["state"],
                "source": result["source"],
                "latency": {
                    "agent_ms": round((now - agent_started_at) * 1000),
                    "final_to_tts_queued_ms": round((now - final_at) * 1000),
                    "partial_prefetch": self._prefetched_card_id is not None,
                    "filler_emitted": self._filler_emitted,
                },
            }
        )
        for ui_event in result.get("ui_events", []):
            await self._queue_message(ui_event)
        if completion is not None:
            await self._queue_message(completion)
        speech = result["reply"]
        budget = REPLY_MAX_CHARS
        if streamed.sentences:
            # Speak only what streaming did not already say.
            speech = unspoken_tail(speech, streamed.sentences)
            budget = max(
                REPLY_MAX_CHARS - streamed.chars, STREAM_TAIL_MIN_CHARS
            )
        if self._filler_mode == "activity":
            if speech:
                await self._queue_answer(generation, speech, turn_id, budget)
            self._end_or_arm(just_completed, speech, budget)
            return
        phrases = split_for_tts(speech, max_total=budget)
        # A fixed reply (a field question, the completion) plays from the
        # audio cache, skipping the live TTS round trip. Only a reply whose
        # every phrase is cached: without the speech queue, cached audio
        # would overtake a live phrase still being synthesized before it.
        clips = [
            cached_speech(phrase, self._reply_lang()) for phrase in phrases
        ]
        all_cached = bool(clips) and all(clip is not None for clip in clips)
        for index, (phrase, clip) in enumerate(
            zip(phrases, clips, strict=True)
        ):
            if generation != self._active_generation:
                return
            if index == 0 and not streamed.sentences:
                self._note_answer_audio(turn_id)
            await self.queue_frame(
                CachedSpeechFrame(audio=clip, text=phrase, emit_text=True)
                if all_cached and clip is not None
                else TTSSpeakFrame(phrase, append_to_context=False)
            )
        self._end_or_arm(just_completed, speech, budget)

    def _end_or_arm(
        self, just_completed: bool, speech: str, budget: int
    ) -> None:
        """Ends the call on the turn that completed it; else arms auto-end."""
        if just_completed:
            phrases = (
                len(split_for_tts(speech, max_total=budget)) if speech else 0
            )
            self._start_completion_end(phrases)
        else:
            self._arm_auto_end_if_idle()

    async def _speak_streamed(
        self,
        text: str,
        turn_id: str,
        generation: int,
        streamed: _StreamedReply,
    ) -> None:
        """Speaks one sentence of the agent's reply while it still streams.

        The first sentence ends any filler, as a ready answer would. Once a
        sentence would pass the reply cap, streaming stops and the rest of
        the reply is capped and spoken after the turn finishes.
        """
        if generation != self._active_generation or streamed.closed:
            return
        if streamed.chars + len(text) > REPLY_MAX_CHARS:
            streamed.closed = True
            return
        if not streamed.sentences:
            self._cancel_filler("answer_ready", self._controller_for(turn_id))
            if self._filler_mode == "activity":
                self._speech_queue.cancel_unstarted(generation)
                self.telemetry.answer_ready(
                    turn_id, time.perf_counter(), "answer_ready"
                )
        first = not streamed.sentences
        streamed.sentences.append(text)
        streamed.chars += len(text)
        if self._filler_mode == "activity":
            await self._queue_answer(generation, text, turn_id)
            return
        for index, phrase in enumerate(split_for_tts(text)):
            if generation != self._active_generation:
                return
            if first and index == 0:
                self._note_answer_audio(turn_id)
            await self.queue_frame(
                TTSSpeakFrame(phrase, append_to_context=False)
            )

    async def process_frame(
        self, frame: Frame, direction: FrameDirection
    ) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSSpeakFrame) and SPEECH_KEY in frame.metadata:
            await self._release_speech(frame, direction)
            return
        if isinstance(frame, BotStartedSpeakingFrame):
            self._speech_state.on_bot_started()
            # Every TTS phrase ends with a stop, so a stop alone does not mean
            # the answer is over: hold the timers until the next stop.
            self._watchdog_call("on_bot_speaking")
            if not self._auto_end_committed:
                self._cancel_auto_end()
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._speech_state.on_bot_stopped()
            self._watchdog_call("on_bot_stopped")
            if self._goodbye_done is not None:
                # The goodbye is several TTS sentences, each its own stop:
                # only the stop after the last one completes it.
                self._goodbye_stops += 1
                if (
                    self._goodbye_stops >= self._goodbye_expected
                    and self._speech_queue.empty
                    and not self._processing
                ):
                    self._goodbye_done.set()
                await self.push_frame(frame, direction)
                return
            silence_done, self._silence_audio = self._silence_audio, False
            if silence_done:
                self._watchdog.on_speech_finished()
            only_silence = silence_done and self._speech_state.last_kind in (
                "silence_nudge",
                "silence_disconnect",
            )
            if (
                self._speech_queue.empty
                and not self._processing
                and not only_silence
            ):
                if self._completed:
                    self._start_auto_end()
                else:
                    self._watchdog.on_bot_idle(self._awaiting)
        elif isinstance(frame, RTVIClientMessageFrame):
            if frame.type == "mic_muted":
                data = frame.data if isinstance(frame.data, dict) else {}
                self._watchdog.on_mute(bool(data.get("muted")))
        elif isinstance(
            frame, (UserStoppedSpeakingFrame, ProposedUserStoppedSpeakingFrame)
        ):
            self._schedule_quiet_check()
        elif isinstance(frame, ProposedUserStartedSpeakingFrame):
            self._cancel_quiet_check()
        elif isinstance(frame, UserStartedSpeakingFrame):
            self._cancel_quiet_check()
            self._watchdog.on_user_activity()
            if not self._auto_end_committed:
                self._cancel_auto_end()
            consume = getattr(self._gate, "consume_late_start", None)
            if consume is not None and consume():
                # The turn start followed its own final transcript, which
                # already began this turn. Do not cancel it.
                pass
            elif not self._auto_end_committed and self._gate.allow_interrupt(
                bot_speaking=self._speech_state.speaking,
                processing=self._processing,
            ):
                await self._handle_user_started_speaking()
        elif isinstance(frame, InterimTranscriptionFrame):
            self._prewarm_llm()
            await self._handle_interim(frame)
        elif isinstance(frame, TranscriptionFrame) and frame.finalized:
            await self._handle_final_transcript(frame.text, frame.language)
        await self.push_frame(frame, direction)

    async def _handle_user_started_speaking(self) -> None:
        self._active_generation += 1
        self._speech_queue.cancel_generation(self._active_generation)
        if self._filler_mode == "activity":
            self.telemetry.barge_in(time.perf_counter())
            await self._finish_metrics(self._last_turn_id, "barge_in")
        if self._agent_task and not self._agent_task.done():
            self._agent_task.cancel()
        self._cancel_filler("barge_in")
        self._filler_emitted = False
        self._prefetched_card_id = None
        self._candidate_signature = ()
        self._latency.generation_id = None
        self._latency.speech_started_at = time.perf_counter()
        self._latency.first_partial_at = None
        self._latency.final_transcript_at = None
        self._latency.filler_queued_at = None
        self._latency.filler_turn_id = None
        await self._message(
            {
                "type": "voice_state",
                "state": "listening",
                "barge_in": True,
            }
        )

    async def _handle_interim(self, frame: InterimTranscriptionFrame) -> None:
        if getattr(self._gate, "input_frozen", False):
            return  # Speech that will be dropped must not leak partials.
        if self._latency.first_partial_at is None:
            self._latency.first_partial_at = time.perf_counter()
        card_id = prefetch_chunk_id(frame.text)
        if card_id and card_id != self._prefetched_card_id:
            self._prefetched_card_id = card_id
            await self._message(
                {
                    "type": "agent_prefetch",
                    "source_card_id": card_id,
                    "mutating": False,
                }
            )
        candidates = preview_updates(frame.text, self._active_field)
        signature = tuple(
            (candidate["field_id"], str(candidate["value"]))
            for candidate in candidates
        )
        if candidates and signature != self._candidate_signature:
            self._candidate_signature = signature
            await self._message(
                {
                    "type": "value_candidate",
                    "updates": candidates,
                    "active_field": self._active_field,
                    "committed": False,
                }
            )
        await self._message(
            {
                "type": "transcript_partial",
                "text": frame.text,
                "committed": False,
            }
        )

    async def _handle_final_transcript(
        self, text: str, stt_language: Any = None
    ) -> str | None:
        # CONTRACTS section 6 fixes this order: on_final, then classify_final.
        turn_lang = self._language.on_final(text, stt_language)
        decision = self._gate.classify_final(
            text,
            bot_speaking=self._speech_state.speaking,
            processing=self._processing,
            awaiting=self._awaiting,
        )
        if decision.reason != "noise":
            # Ignored speech is still the user being active (silence timer).
            self._watchdog.on_user_activity()
        if not decision.accept:
            self._watchdog.on_utterance_rejected()
            self._latency.gate_ignored += 1
            await self._message(
                {
                    "type": "utterance_ignored",
                    "reason": decision.reason,
                    "text_preview": turn_control.safe_preview(text),
                }
            )
            return None
        if self._auto_end_committed:
            return None  # The call is ending; take no new turns.
        self._turn_index += 1
        turn_id = f"voice-{self._turn_index}-{uuid.uuid4().hex[:8]}"
        self._latency.gate_ignored = 0
        self._latency.lock_ms = None
        self._watchdog.on_processing_started()
        self._cancel_quiet_check()
        self._cancel_auto_end()
        self._gate.on_processing_started(turn_id)
        await self._tts_language(turn_lang)
        generation = self._active_generation
        self._filler_emitted = False
        self._latency.final_transcript_at = time.perf_counter()
        await self._message(
            {"type": "transcript_final", "text": text, "turn_id": turn_id}
        )
        if self._filler_mode == "activity":
            await self._finish_metrics(self._last_turn_id, "superseded")
            self._last_turn_id = turn_id
            # Controller exists before the agent task so the task can capture it.
            filler_lang: Lang = "en" if turn_lang.style == "english" else "hi"
            self.telemetry.start_turn(
                turn_id,
                self._latency.final_transcript_at or time.perf_counter(),
                filler_lang,
            )
            logger.debug(
                "filler_language turn_id={} stt={} lang={}",
                turn_id,
                stt_language,
                filler_lang,
            )
            self._start_activity_filler(turn_id, generation, filler_lang)
        self._agent_task = self.create_task(
            self._run_agent(text, turn_id, generation, turn_lang),
            name=f"formmitra-agent-{turn_id}",
        )
        if getattr(self._gate, "locks_input", False):
            turn_control.set_voice_turn(self._session_id, turn_id)
            self._agent_task.add_done_callback(
                lambda task, tid=turn_id: self._turn_task_done(tid, task)
            )
        if self._filler_mode == "legacy":
            self._filler_task = self.create_task(
                self._delayed_filler(text, turn_id, generation, turn_lang),
                name=f"formmitra-filler-{turn_id}",
            )
        return turn_id


class VoiceLatencyProcessor(FrameProcessor):

    def __init__(
        self, latency: TurnLatency, telemetry: FillerTelemetry | None = None
    ) -> None:
        super().__init__()
        self._latency = latency
        self._telemetry = telemetry

    async def process_frame(
        self, frame: Frame, direction: FrameDirection
    ) -> None:
        await super().process_frame(frame, direction)
        await self.push_frame(frame, direction)
        if self._telemetry is not None:
            if isinstance(frame, TTSStartedFrame) and frame.context_id:
                self._telemetry.tts_started(frame.context_id)
            elif isinstance(frame, TTSAudioRawFrame) and frame.context_id:
                seconds = len(frame.audio) / (
                    2 * frame.num_channels * frame.sample_rate
                )
                snapshot = self._telemetry.audio(
                    frame.context_id, seconds, time.perf_counter()
                )
                if snapshot:
                    await self.push_frame(
                        OutputTransportMessageUrgentFrame(snapshot), direction
                    )
        if (
            isinstance(frame, TTSAudioRawFrame)
            and self._latency.filler_queued_at is not None
        ):
            filler_ms = round(
                (time.perf_counter() - self._latency.filler_queued_at) * 1000
            )
            logger.info(
                "filler_tts_first_audio turn_id={} ms={}",
                self._latency.filler_turn_id,
                filler_ms,
            )
            self._latency.filler_queued_at = None
            self._latency.filler_turn_id = None
        if (
            isinstance(frame, TTSStartedFrame)
            and self._latency.generation_id
            and self._latency.tts_started_generation
            != self._latency.generation_id
        ):
            self._latency.tts_started_generation = self._latency.generation_id
            now = time.perf_counter()
            final_at = self._latency.final_transcript_at or now
            speech_at = self._latency.speech_started_at or final_at
            await self.push_frame(
                OutputTransportMessageUrgentFrame(
                    {
                        "type": "latency",
                        "generation_id": self._latency.generation_id,
                        "final_to_tts_start_ms": round((now - final_at) * 1000),
                        "speech_start_to_tts_start_ms": round(
                            (now - speech_at) * 1000
                        ),
                        "gate_ignored": self._latency.gate_ignored,
                        "lock_ms": self._latency.lock_ms,
                    }
                ),
                direction,
            )


async def run_voice_session(
    connection: SmallWebRTCConnection,
    session_id: str,
    welcome_played: bool = False,
) -> None:
    transport = SmallWebRTCTransport(
        webrtc_connection=connection,
        params=TransportParams(
            audio_in_enabled=True,
            audio_in_sample_rate=16000,
            audio_out_enabled=True,
            audio_out_sample_rate=24000,
        ),
    )
    stt = SarvamRealtimeSTTService(
        api_key=settings.sarvam_api_key,
        endpointing="vad",
        sample_rate=16000,
        keyterms=[
            "FormMitra",
            "Aadhaar",
            "EPIC",
            "constituency",
            "Form 6",
            "Form 8",
        ],
        prefix_padding_ms=300,
        should_interrupt=True,
        settings=SarvamRealtimeSTTService.Settings(
            model=settings.stt_model,
            language=None,
            mode=settings.stt_mode,
            stream_type=settings.stt_stream_type,
            min_speech_duration_ms=250,
            silence_duration_ms=settings.stt_silence_duration_ms,
        ),
    )
    initial_state = await asyncio.to_thread(get_state, session_id)
    # The welcome and the first TTS language follow the session's language.
    start_style = initial_state.get("response_style") or "english"
    welcome = reply("welcome", confirmation.lang_for(start_style))
    tts = SarvamTTSService(
        api_key=settings.sarvam_api_key,
        sample_rate=24000,
        settings=SarvamTTSService.Settings(
            model=settings.tts_model,
            voice=settings.tts_voice_id,
            language="en-IN" if start_style == "english" else "hi-IN",
            min_buffer_size=30,
            pace=settings.tts_pace,
        ),
    )
    latency = TurnLatency()
    conversation = FormConversationProcessor(
        session_id,
        latency,
        initial_state.get("active_field"),
        completed=bool(initial_state.get("completed_at")),
    )
    latency_processor = VoiceLatencyProcessor(
        latency,
        conversation.telemetry
        if settings.voice_filler_mode == "activity"
        else None,
    )
    # Sarvam STT only proposes speech starts; this resolves them (F1). The
    # lock-aware strategy drops proposals during the input lock and holds
    # them until real words arrive while the bot speaks (F2 option c).
    user_turn = UserTurnProcessor(
        user_turn_strategies=UserTurnStrategies(
            start=[
                turn_control.LockAwareStartStrategy(
                    gate=conversation.gate,
                    watchdog=conversation.watchdog,
                    min_words=turn_control.interrupt_min_words(),
                )
            ],
            stop=[ExternalUserTurnStopStrategy()],
        )
    )
    pipeline = Pipeline(
        [
            transport.input(),
            BotSpeechMicGate(settings.voice_mute_mic_while_speaking),
            stt,
            user_turn,
            conversation,
            tts,
            CachedSpeechProcessor(),
            latency_processor,
            transport.output(),
        ]
    )
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=16000,
            audio_out_sample_rate=24000,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        idle_timeout_secs=max(
            settings.voice_idle_seconds,
            settings.voice_silence_disconnect_s + 30,
        ),
        processor_unusable_policy=ProcessorUnusablePolicy.END,
    )

    @transport.event_handler("on_client_connected")
    async def welcome_connected_client(
        _transport: SmallWebRTCTransport,
        _connection: SmallWebRTCConnection,
    ) -> None:
        await worker.queue_frames(
            [
                OutputTransportMessageUrgentFrame(
                    {"type": "assistant_welcome", "text": welcome}
                ),
            ]
        )
        if (
            initial_state.get("mode") == "EXPLORE"
            and not initial_state.get("revision")
            and not welcome_played
        ):
            # A fresh session hears the welcome; when it finishes playing,
            # the bot-stopped handler arms the silence timer.
            await worker.queue_frames(
                [TTSSpeakFrame(welcome, append_to_context=False)]
            )
        elif not initial_state.get("completed_at"):
            # A reconnect (or a welcome the browser already played) only
            # shows the welcome, so no bot "stopped speaking" arms the
            # silence timer: arm it here.
            conversation.watchdog.on_bot_idle(None)

    try:
        runner = WorkerRunner()
        await runner.add_workers(worker)
        await runner.run()
    except asyncio.CancelledError:
        await worker.cancel(reason="Voice session cancelled")
        raise
    except Exception:
        logger.exception("Voice session failed for session {}", session_id)
        await worker.cancel(reason="Voice provider failure")
