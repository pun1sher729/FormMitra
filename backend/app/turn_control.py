"""Turn gating, input lock, backchannel and overlap handling (stream 06).

The voice layer asks a `TurnGate` two questions: may this speech start
interrupt the current turn, and should this final transcript start a turn.
`LockingTurnGate` answers them with the Round 2 rules: new input is frozen
from an accepted final transcript until the first answer phrase is released
to TTS, backchannels ("hmm", "haan") and background speech never start a
turn, and only a real multi-word interjection cuts the bot off.
"""

from __future__ import annotations

import asyncio
import os
import re
import time
from collections.abc import Callable
from typing import Any

from loguru import logger
from pipecat.frames.frames import BotStartedSpeakingFrame
from pipecat.frames.frames import BotStoppedSpeakingFrame
from pipecat.frames.frames import Frame
from pipecat.frames.frames import InterimTranscriptionFrame
from pipecat.frames.frames import ProposedUserStartedSpeakingFrame
from pipecat.frames.frames import TranscriptionFrame
from pipecat.turns.user_start import ExternalUserTurnStartStrategy

from . import voice_hooks

# Seconds added to FORM_AGENT_TIMEOUT_S before a stuck lock is released.
LOCK_TIMEOUT_MARGIN_S = 5.0
# Words needed to interrupt the bot while it speaks (backchannel guard).
DEFAULT_INTERRUPT_MIN_WORDS = 2

_EDGE_PUNCTUATION = ".,!?;:\"'()[]{}<>-_*~`|\\/…।"
_TAG = re.compile(r"[\[(<][^\])>]{0,30}[\])>]")
_WORD_SPLIT = re.compile(r"[\s,.;:!?…।]+")

BACKCHANNEL_WORDS = frozenset(
    {
        "hmm",
        "hm",
        "hmmm",
        "mm",
        "mhm",
        "haan",
        "han",
        "haa",
        "ji",
        "achha",
        "accha",
        "acha",
        "ok",
        "okay",
        "right",
        "yes",
        "yeah",
        "yep",
        "uhhuh",
        "हाँ",
        "हां",
        "जी",
        "अच्छा",
        "हम्म",
    }
)
_FILLER_SOUNDS = frozenset(
    {
        "uh",
        "uhh",
        "um",
        "umm",
        "ummm",
        "er",
        "erm",
        "ah",
        "ahh",
        "eh",
        "oh",
        "huh",
        "mmm",
    }
)
# Phrases a TV or bystander says that are not an answer to the form.
_AMBIENT_WORDS = frozenset(
    {
        "haan",
        "han",
        "yehi",
        "yahi",
        "hai",
        "chalo",
        "arey",
        "are",
        "arre",
        "acha",
        "achha",
        "accha",
        "ji",
        "ok",
        "okay",
        "theek",
        "dekho",
        "suno",
        "yaar",
        "bas",
        "ho",
        "gaya",
        "toh",
        "to",
        "abhi",
    }
)
_QUESTION_WORDS = frozenset(
    {
        "kya",
        "kitni",
        "kitne",
        "kaunsa",
        "konsa",
        "kaun",
        "kab",
        "kahan",
        "kyun",
        "kyon",
        "kaise",
        "kitna",
        "what",
        "why",
        "when",
        "where",
        "which",
        "who",
        "how",
        "kon",
    }
)
_ADDRESSEES = frozenset(
    {
        "mummy",
        "mama",
        "papa",
        "maa",
        "ma",
        "mom",
        "dad",
        "bhaiya",
        "bhai",
        "didi",
        "beta",
        "dadi",
        "nani",
        "bhabhi",
        "uncle",
        "aunty",
    }
)
_CORRECTION_MARKERS = re.compile(
    r"\b(sorry|i mean|galti|actually|matlab|rather|correction|change|"
    r"nahi|nahin|no)\b",
    re.IGNORECASE,
)
_STOP_PHRASE = re.compile(
    r"\b(bas|ruko|rukiye|ruk|stop|wait|ek\s+minute|hold\s+on)\b|रुको|बस",
    re.IGNORECASE,
)
_CONFIRM_AWAITING = ("confirm:", "draft_consent", "export_approval")

_DRAFT_NOUN = re.compile(r"\b(draft|ड्राफ्ट|ड्राफ़्ट)\b", re.IGNORECASE)
_DRAFT_VERB = re.compile(
    r"\b(generate|create|make|prepare|produce|export|finali[sz]e|download|"
    r"banao|bana|banado|banaiye|banaye|tayaar|taiyar|tayyar|nikalo|"
    r"nikaal|karo|kardo)\b|बनाओ|बना|तैयार",
    re.IGNORECASE,
)
_NEGATION = re.compile(
    r"\b(no|not|don'?t|dont|do not|never|nahi|nahin|nhi|mat|wait|stop|"
    r"cancel|hold on|ruko|later|baad|without|don't)\b|नहीं|मत|रुको",
    re.IGNORECASE,
)
_QUESTION_START = re.compile(
    r"^\s*(should|shall|can|could|would|will|do|does|is|are|what|why|when|"
    r"where|which|who|how|if|kya|kab|kaun|kyun|kaise|agar)\b|^\s*क्या",
    re.IGNORECASE,
)
_MAX_APPROVAL_WORDS = 14
# Words that turn an approval into a question or a condition.
_HEDGES = frozenset(
    {"but", "lekin", "magar", "pehle", "first", "if", "agar", "however"}
)


def _clean(text: str) -> str:
    """Removes STT noise tags and trims punctuation."""
    return _TAG.sub(" ", text).strip(_EDGE_PUNCTUATION + " \t\r\n")


def _words(text: str) -> list[str]:
    """Splits a transcript into lowercase words without punctuation."""
    cleaned = _TAG.sub(" ", text).casefold()
    return [
        word.strip(_EDGE_PUNCTUATION)
        for word in _WORD_SPLIT.split(cleaned)
        if word.strip(_EDGE_PUNCTUATION)
    ]


def is_noise(text: str) -> bool:
    """Returns True for empty text, filler sounds or STT noise tags.

    Args:
        text: A final transcript.
    """
    if not _clean(text):
        return True
    words = _words(text)
    return not words or all(word in _FILLER_SOUNDS for word in words)


def is_backchannel(text: str, max_words: int) -> bool:
    """Returns True if the text is only a short acknowledgement.

    Args:
        text: A transcript.
        max_words: Longest utterance that can count as a backchannel.
    """
    words = _words(text)
    return 0 < len(words) <= max_words and all(
        word in BACKCHANNEL_WORDS for word in words
    )


def _is_question(text: str, words: list[str]) -> bool:
    return "?" in text or any(word in _QUESTION_WORDS for word in words)


def _matches_field_kind(field_id: str, text: str) -> bool:
    """Returns True if the text holds a value for the field's kind.

    Free-text kinds (name, text) never match: only the ambient-phrase list
    can make them background speech.
    """
    from .domain import FIELD_MAP
    from .normalizers import normalize_field

    field = FIELD_MAP.get(field_id)
    if field is None:
        return False
    if not field.options and field.kind in ("name", "text", "manual"):
        return False
    try:
        result = normalize_field(field, text)
    except Exception:  # Defensive: a normalizer must not break the gate.
        return False
    return result.error is None


def is_background(text: str, awaiting: str | None) -> bool:
    """Returns True if the text is a known ambient phrase.

    Conservative: only a short phrase made of ambient words, with no
    question and no value for the active field, counts.

    Args:
        text: A final transcript.
        awaiting: What the bot's last question expected.
    """
    if _STOP_PHRASE.search(text):
        return False  # "bas", "ruko", "wait": always a real barge-in.
    if not awaiting or awaiting.startswith(_CONFIRM_AWAITING):
        return False  # A short "haan" answers a confirmation.
    if not awaiting.startswith("field:"):
        return False
    words = _words(text)
    if not 0 < len(words) <= 3:
        return False
    if _is_question(text, words):
        return False
    if not all(word in _AMBIENT_WORDS for word in words):
        return False
    return not _matches_field_kind(awaiting[len("field:") :], text)


class LockingTurnGate:
    """Turn gate with the Round 2 input lock.

    Attributes:
        locks_input: True when the processing lock is enabled.
    """

    def __init__(
        self,
        *,
        lock_mode: str = "processing",
        backchannel_max_words: int = 2,
        lock_timeout_s: float = 25.0,
    ) -> None:
        """Initializes the gate.

        Args:
            lock_mode: "processing" to freeze input while a reply is being
                prepared, "off" to allow everything.
            backchannel_max_words: Longest backchannel, in words.
            lock_timeout_s: Seconds after which a lock releases itself.
        """
        self.locks_input = lock_mode != "off"
        self._backchannel_max_words = backchannel_max_words
        self._lock_timeout_s = lock_timeout_s
        self._lock_turn_id: str | None = None
        self._locked_at = 0.0
        self._deadline = 0.0
        self._timer: asyncio.TimerHandle | None = None
        self._listener: Callable[[bool, str, str, int], None] | None = None
        self._late_start = False
        self._late_start_at = 0.0
        self._dropped_utterance = False
        self._watchdog: voice_hooks.SilenceWatchdog | None = None
        self._awaiting: str | None = None
        self.interrupts_allowed = 0
        self.interrupts_blocked = 0
        self.ignored: dict[str, int] = {}

    @property
    def backchannel_max_words(self) -> int:
        """Longest utterance, in words, that counts as a backchannel."""
        return self._backchannel_max_words

    @property
    def locked(self) -> bool:
        """True while a turn is being prepared and input is frozen."""
        if self._lock_turn_id is None:
            return False
        if time.perf_counter() >= self._deadline:
            self._release("timeout")
            return False
        return True

    def set_lock_listener(
        self, listener: Callable[[bool, str, str, int], None] | None
    ) -> None:
        """Registers a callback `(locked, turn_id, reason, held_ms)`."""
        self._listener = listener

    def allow_interrupt(self, *, bot_speaking: bool, processing: bool) -> bool:
        """Returns False while the lock is held.

        Args:
            bot_speaking: Whether the bot is speaking.
            processing: Whether an agent turn is running (the gate tracks
                its own lock and ignores this).
        """
        return not self.locked

    @property
    def input_frozen(self) -> bool:
        """True while speech is ignored: locked, or a dropped utterance."""
        return self.locked or self._dropped_utterance

    def attach_watchdog(
        self, watchdog: voice_hooks.SilenceWatchdog | None
    ) -> None:
        """Lets the gate read `interrupt_policy()` when classifying."""
        self._watchdog = watchdog

    def note_awaiting(self, awaiting: str | None) -> None:
        """Records what the bot's last question expects (for barge-in)."""
        self._awaiting = awaiting

    def is_ambient(self, text: str) -> bool:
        """Returns True if `classify_final` would reject text as background.

        The turn-start strategy asks this before cutting the bot off, so
        speech that the gate will drop never interrupts a question.
        """
        return is_background(text, self._awaiting)

    def note_interrupt(self, allowed: bool) -> None:
        """Counts one barge-in decision made by the turn-start strategy.

        A dropped proposal marks its utterance, so the final transcript that
        follows is ignored even if the lock has been released meanwhile.
        """
        if allowed:
            self.interrupts_allowed += 1
            self._dropped_utterance = False
            logger.info("barge_in allowed")
        else:
            self.interrupts_blocked += 1
            self._dropped_utterance = True
            logger.info("barge_in blocked reason=locked")

    def clear_dropped_utterance(self) -> None:
        """Forgets a dropped utterance; a new speech start is a new one.

        A dropped utterance that never produced a final (a cough, VAD noise)
        must not swallow the next utterance's transcript.
        """
        self._dropped_utterance = False

    def shutdown(self) -> None:
        """Releases the lock and detaches the listener at pipeline end."""
        self._listener = None
        self._release("pipeline_end")

    def classify_final(
        self,
        text: str,
        *,
        bot_speaking: bool,
        processing: bool,
        awaiting: str | None,
    ) -> voice_hooks.GateDecision:
        """Decides whether a final transcript starts a turn.

        Args:
            text: The final transcript.
            bot_speaking: Whether the bot is speaking.
            processing: Whether an agent turn is running.
            awaiting: What the bot's last question expected.

        Returns:
            The decision, with a reason when it is not accepted.
        """
        decision = self._decide(text, bot_speaking, awaiting)
        if not decision.accept:
            self.ignored[decision.reason] = (
                self.ignored.get(decision.reason, 0) + 1
            )
        logger.info(
            "gate_decision accept={} reason={}",
            decision.accept,
            decision.reason,
        )
        return decision

    def _decide(
        self, text: str, bot_speaking: bool, awaiting: str | None
    ) -> voice_hooks.GateDecision:
        dropped, self._dropped_utterance = self._dropped_utterance, False
        if is_noise(text):
            return voice_hooks.GateDecision(False, "noise")
        if self.locked or dropped:
            return voice_hooks.GateDecision(False, "locked")
        if self._watchdog is not None and (
            self._watchdog.interrupt_policy() == "block"
        ):
            # The silence nudge is playing: the answer is accepted (05 §1).
            return voice_hooks.GateDecision(True, "ok")
        # A short "haan" while a confirmation is open is an answer only once
        # the bot has finished speaking, so `bot_speaking` alone decides.
        if bot_speaking and is_backchannel(text, self._backchannel_max_words):
            return voice_hooks.GateDecision(False, "backchannel")
        if is_background(text, awaiting):
            return voice_hooks.GateDecision(False, "background")
        return voice_hooks.GateDecision(True, "ok")

    def on_processing_started(self, turn_id: str) -> None:
        """Starts the lock for an accepted turn."""
        if not self.locks_input:
            return
        if self._lock_turn_id is not None:
            self._release("superseded")
        now = time.perf_counter()
        self._lock_turn_id = turn_id
        self._locked_at = now
        self._deadline = now + self._lock_timeout_s
        try:
            self._timer = asyncio.get_running_loop().call_later(
                self._lock_timeout_s, self._expire, turn_id
            )
        except RuntimeError:
            self._timer = None  # The lazy deadline check still applies.
        logger.info("input_lock start")
        self._notify(True, turn_id, "processing", 0)

    def on_answer_audio_started(self, turn_id: str) -> None:
        """Ends the lock when the first answer phrase is released."""
        if turn_id == self._lock_turn_id:
            self._release("answer_started")

    def on_turn_ended(self, turn_id: str, reason: str) -> None:
        """Ends the lock when its turn failed, was cancelled or went stale."""
        if turn_id == self._lock_turn_id:
            self._release(reason)

    def mark_late_start(self) -> None:
        """Notes that a turn start follows the final transcript it began."""
        self._late_start = True
        self._late_start_at = time.perf_counter()

    def clear_late_start(self) -> None:
        """Forgets a mark whose turn start never came."""
        self._late_start = False

    def consume_late_start(self) -> bool:
        """Returns True once after `mark_late_start`, then resets.

        A mark older than two seconds is stale and ignored.
        """
        late, self._late_start = self._late_start, False
        return late and time.perf_counter() - self._late_start_at < 2.0

    def _expire(self, turn_id: str) -> None:
        if turn_id == self._lock_turn_id:
            self._release("timeout")

    def _release(self, reason: str) -> None:
        turn_id = self._lock_turn_id
        if turn_id is None:
            return
        self._lock_turn_id = None
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        held_ms = round((time.perf_counter() - self._locked_at) * 1000)
        logger.info("input_lock end reason={} held_ms={}", reason, held_ms)
        self._notify(False, turn_id, reason, held_ms)

    def _notify(
        self, locked: bool, turn_id: str, reason: str, held_ms: int
    ) -> None:
        if self._listener is not None:
            try:
                self._listener(locked, turn_id, reason, held_ms)
            except Exception:
                logger.exception("Lock listener failed")


class LockAwareStartStrategy(ExternalUserTurnStartStrategy):
    """Resolves speech starts under the input lock and backchannel rule.

    Proposals are dropped while the gate is locked or the silence nudge plays.
    While the bot speaks, a proposal is held until the interim transcript has
    `min_words` words that are not all backchannel words, so "hmm" does not
    cut the bot off but "no, change the year" does. When the bot is silent,
    a proposal starts the turn at once. This is option (c) of F2 (speech and
    N words) in one strategy: it avoids the delayed turn start and the stale
    decisions of a `StrategyMode.ALL` list.
    """

    def __init__(
        self,
        *,
        gate: voice_hooks.TurnGate,
        watchdog: voice_hooks.SilenceWatchdog | None = None,
        min_words: int = DEFAULT_INTERRUPT_MIN_WORDS,
        enable_interruptions: bool = True,
        **kwargs: Any,
    ) -> None:
        """Initializes the strategy.

        Args:
            gate: The turn gate that decides whether input is locked.
            watchdog: Silence watchdog whose `interrupt_policy()` is read.
            min_words: Words needed to interrupt while the bot speaks.
            enable_interruptions: Broadcast an interruption on turn start.
            **kwargs: Passed to the base strategy.
        """
        super().__init__(enable_interruptions=enable_interruptions, **kwargs)
        self._gate = gate
        self._watchdog = watchdog
        self._min_words = max(1, min_words)
        self._bot_speaking = False
        self._held = False
        self.blocked = 0

    async def handle_user_turn_started(self) -> None:
        """Clears the held proposal when a turn starts."""
        self._held = False
        await super().handle_user_turn_started()

    async def process_frame(self, frame: Frame) -> None:
        """Resolves proposals and transcripts into turn starts.

        Args:
            frame: The frame to inspect.
        """
        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
        if isinstance(frame, ProposedUserStartedSpeakingFrame):
            await self._on_proposal(frame)
        elif isinstance(frame, (InterimTranscriptionFrame, TranscriptionFrame)):
            await self._on_transcript(frame)
        elif not isinstance(
            frame, BotStartedSpeakingFrame | BotStoppedSpeakingFrame
        ):
            await super().process_frame(frame)

    async def _on_proposal(
        self, frame: ProposedUserStartedSpeakingFrame
    ) -> None:
        policy = (
            self._watchdog.interrupt_policy()
            if self._watchdog is not None
            else None
        )
        if (clear := getattr(self._gate, "clear_late_start", None)) is not None:
            clear()
        # Every proposal starts a new utterance. The normal path below marks
        # it again if it is dropped while locked.
        if (
            forget := getattr(self._gate, "clear_dropped_utterance", None)
        ) is not None:
            forget()
        if policy == "block":
            self._drop("nudge_playing")
            return
        if policy == "immediate":
            await super().process_frame(frame)
            return
        allowed = self._gate.allow_interrupt(
            bot_speaking=self._bot_speaking,
            processing=bool(getattr(self._gate, "locked", False)),
        )
        if (note := getattr(self._gate, "note_interrupt", None)) is not None:
            note(allowed)
        if not allowed:
            self._drop("locked")
            return
        if self._bot_speaking and self._min_words > 1:
            self._held = True
            return
        await super().process_frame(frame)

    async def _on_transcript(
        self, frame: InterimTranscriptionFrame | TranscriptionFrame
    ) -> None:
        if not self._held:
            return
        words = _words(frame.text)
        final = isinstance(frame, TranscriptionFrame)
        qualifies = len(words) >= self._min_words and not all(
            word in BACKCHANNEL_WORDS for word in words
        )
        if qualifies and (
            ambient := getattr(self._gate, "is_ambient", None)
        ) is not None:
            # Same check as classify_final: ambient speech must not cut the
            # bot's question, since it would then be dropped and never re-asked.
            qualifies = not ambient(frame.text)
        if qualifies or (final and words and not self._bot_speaking):
            self._held = False
            logger.info("barge_in allowed words={}", len(words))
            if final:
                # Speech starts are system frames and normally come before the
                # final. Here the final itself released the held proposal, so
                # it reaches the voice layer first; tell it that the start
                # belongs to the turn that final began.
                mark = getattr(self._gate, "mark_late_start", None)
                if mark is not None:
                    mark()
            await self.report_user_turn_started()
        elif final:
            self._held = False
            logger.info("backchannel kept bot speaking")

    def _drop(self, reason: str) -> None:
        self.blocked += 1
        logger.info("barge_in dropped reason={}", reason)
        if self._watchdog is not None:
            self._watchdog.on_user_activity()


def interrupt_min_words() -> int:
    """Returns the words needed to interrupt the bot while it speaks.

    Read from `VOICE_INTERRUPT_MIN_WORDS` (default 2) so the F2 option can be
    tuned live without a code change. 1 disables the backchannel hold.
    """
    try:
        return max(1, int(os.getenv("VOICE_INTERRUPT_MIN_WORDS", "")))
    except ValueError:
        return DEFAULT_INTERRUPT_MIN_WORDS


def build(settings: Any) -> voice_hooks.TurnGate:
    """Builds the turn gate.

    Args:
        settings: Application settings.

    Returns:
        A `LockingTurnGate` configured from `VOICE_INPUT_LOCK`,
        `VOICE_BACKCHANNEL_MAX_WORDS` and `FORM_AGENT_TIMEOUT_S`.
    """
    return LockingTurnGate(
        lock_mode=(
            "processing" if settings.voice_input_lock_enabled else "off"
        ),
        backchannel_max_words=settings.voice_backchannel_max_words,
        lock_timeout_s=settings.form_agent_timeout_s + LOCK_TIMEOUT_MARGIN_S,
    )


_VOICE_TURNS: dict[str, str] = {}


def set_voice_turn(session_id: str, turn_id: str | None) -> None:
    """Records the voice turn that is processing for a session.

    Args:
        session_id: The session.
        turn_id: The processing turn, or None to clear the flag.
    """
    if turn_id is None:
        _VOICE_TURNS.pop(session_id, None)
    else:
        _VOICE_TURNS[session_id] = turn_id


def clear_voice_turn(session_id: str, turn_id: str) -> None:
    """Clears the flag only if `turn_id` still owns it.

    Args:
        session_id: The session.
        turn_id: The turn that finished.
    """
    if _VOICE_TURNS.get(session_id) == turn_id:
        del _VOICE_TURNS[session_id]


def voice_turn_in_progress(session_id: str) -> bool:
    """Returns True while a voice turn is processing for the session.

    Args:
        session_id: The session.
    """
    return session_id in _VOICE_TURNS


def _value_runs(text: str, kind: str) -> set[str]:
    """Finds digit runs that have the right length for a PIN or phone."""
    runs: set[str] = set()
    for segment in re.split(r"[^\d\s-]+", text):
        tokens = [re.sub(r"\D", "", token) for token in segment.split()]
        tokens = [token for token in tokens if token]
        candidates = [token for token in tokens if len(token) > 1]
        candidates.append("".join(tokens))
        for digits in candidates:
            if kind == "pin" and len(digits) == 6:
                runs.add(digits)
            elif kind == "phone":
                if len(digits) == 10:
                    runs.add(digits)
                elif len(digits) == 12 and digits.startswith("91"):
                    runs.add(digits[2:])
    return runs


def _conflicting_values(text: str, awaiting: str) -> bool:
    """Two different values for the active field, without a correction."""
    from .domain import FIELD_MAP

    field = FIELD_MAP.get(awaiting[len("field:") :])
    if field is None or _CORRECTION_MARKERS.search(text):
        return False
    if field.kind == "pin":
        return len(_value_runs(text, "pin")) >= 2
    if field.kind == "phone":
        return len(_value_runs(text, "phone")) >= 2
    if field.kind == "email":
        return len(set(re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]+", text))) >= 2
    if field.kind == "date":
        dates = re.findall(
            r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", text
        )
        return len(set(dates)) >= 2
    return False


def detect_overlap(text: str, awaiting: str | None) -> bool:
    """Returns True if the transcript shows signs of two speakers.

    The signs are two different values for the active field with no
    correction marker, or a question to someone else mixed with an answer.
    Never identifies a speaker.

    Args:
        text: The user's utterance.
        awaiting: What the bot's last question expected.
    """
    words = _words(text)
    if not words:
        return False
    addressed = any(word in _ADDRESSEES for word in words)
    has_answer = bool(re.search(r"\d{2,}", text)) or any(
        word in _SPOKEN_DIGITS for word in words
    )
    if addressed and _is_question(text, words) and has_answer:
        return True
    if awaiting and awaiting.startswith("field:"):
        return _conflicting_values(text, awaiting)
    return False


_SPOKEN_DIGITS = frozenset(
    {
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "shunya",
        "ek",
        "do",
        "teen",
        "char",
        "paanch",
        "chhe",
        "saat",
        "aath",
        "nau",
    }
)


def is_explicit_export_approval(text: str) -> bool:
    """Returns True only for an explicit instruction to generate the draft.

    Needs a draft noun and a generate verb ("yes, generate the draft",
    "haan, draft banao", "draft bana do"). A bare "yes", "haan", "okay" or
    "theek hai" is rejected, as is any text with a negation, a question or
    more than 14 words.

    Args:
        text: The user's utterance.
    """
    normalized = re.sub(r"\s+", " ", text).strip()
    words = _words(normalized)
    if not words or len(words) > _MAX_APPROVAL_WORDS:
        return False
    if "?" in normalized or _QUESTION_START.search(normalized):
        return False
    if any(word in _QUESTION_WORDS or word in _HEDGES for word in words):
        return False
    if _NEGATION.search(normalized):
        return False
    return bool(
        _DRAFT_NOUN.search(normalized) and _DRAFT_VERB.search(normalized)
    )


def safe_preview(text: str, limit: int = 24) -> str:
    """Returns a short preview with digits and spoken digit words removed.

    Args:
        text: The ignored utterance.
        limit: Maximum length of the preview.
    """
    digit_words = "|".join(sorted(_SPOKEN_DIGITS))
    stripped = re.sub(r"\d", "", text)
    stripped = re.sub(rf"\b(?:{digit_words})\b", "", stripped, flags=re.I)
    return stripped[:limit]
