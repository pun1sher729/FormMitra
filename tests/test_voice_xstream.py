"""Cross-stream voice fixes: silence timer, barge-in, fillers, cleanup."""

from __future__ import annotations

import asyncio
import dataclasses
from typing import Any

import pytest
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    InterimTranscriptionFrame,
    ProposedUserStartedSpeakingFrame,
    TranscriptionFrame,
    TTSSpeakFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from backend.app import replies, session_lifecycle, turn_control, voice
from backend.app.config import settings
from backend.app.database import initialize_database
from backend.app.filler import FillerPolicy, SpeechState
from backend.app.filler_clips import CLIPS
from backend.app.session_lifecycle import State, TimedSilenceWatchdog
from backend.app.turn_control import LockAwareStartStrategy, LockingTurnGate
from backend.app.voice import FormConversationProcessor, TurnLatency
from backend.app.voice_hooks import GateDecision, NullTurnGate, TurnLanguage

DOWN = FrameDirection.DOWNSTREAM
ENGLISH = TurnLanguage("en-IN", "english", "hi-IN", "sticky")
HINGLISH = TurnLanguage("hi-IN", "hinglish", "hi-IN", "stt")


@pytest.fixture(autouse=True)
def _database() -> None:
    initialize_database()


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def at(self, seconds: float) -> None:
        self.now = 100.0 + seconds


class _Rig:
    """A voice processor wired to a real watchdog on a fake clock."""

    def __init__(self, gate: Any = None) -> None:
        self.clock = _Clock()
        self.spoken: list[tuple[str, str]] = []

        async def speak(text: str, kind: str) -> None:
            self.spoken.append((text, kind))

        async def end(reason: str) -> None:
            pass

        self.dog = TimedSilenceWatchdog(
            speak,
            end,
            lambda: ENGLISH,
            lambda: "unfilled",
            self.clock,
            nudge_s=6.0,
            disconnect_s=12.0,
            autorun=False,
        )
        self.processor = FormConversationProcessor(
            "xstream",
            TurnLatency(),
            None,
            filler_mode="legacy",
            speech_state=SpeechState(pending_timeout_s=0.02),
            gate=gate or NullTurnGate(),
            watchdog=self.dog,
        )
        self.sent: list[Any] = []

        async def record(
            frame: Any, direction: Any = None, callback: Any = None
        ) -> None:
            self.sent.append(frame)

        self.processor.push_frame = record  # type: ignore[method-assign]
        self.processor.queue_frame = record  # type: ignore[method-assign]
        self.processor.create_task = (  # type: ignore[method-assign]
            lambda coroutine, name=None: asyncio.get_running_loop()
            .create_task(coroutine)
        )

    async def frame(self, frame: Any) -> None:
        await self.processor.process_frame(frame, DOWN)

    async def run_to(self, seconds: float) -> None:
        self.clock.at(seconds)
        await self.dog.poll()

    def nudges(self) -> list[str]:
        return [kind for _, kind in self.spoken if kind == "silence_nudge"]


# Finding 1: the timer arms only after the last phrase of an answer.
def test_multi_phrase_answer_arms_only_after_the_last_phrase() -> None:
    async def scenario() -> None:
        rig = _Rig()
        await rig.frame(BotStartedSpeakingFrame())
        rig.clock.at(3)
        await rig.frame(BotStoppedSpeakingFrame())  # Phrase 1 ends.
        assert rig.dog.state is State.ARMED
        rig.clock.at(4)
        await rig.frame(BotStartedSpeakingFrame())  # Phrase 2 begins.
        assert rig.dog.state is State.DISARMED
        await rig.run_to(10)  # Would be 3 + 6 = 9 with the old t0.
        assert rig.nudges() == []
        rig.clock.at(12)
        await rig.frame(BotStoppedSpeakingFrame())  # Last phrase ends.
        await rig.run_to(17.9)
        assert rig.nudges() == []
        await rig.run_to(18)  # NUDGE_S after the last stop.
        assert rig.nudges() == ["silence_nudge"]

    asyncio.run(scenario())


def test_goodbye_timer_waits_for_the_last_answer_phrase(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        monkeypatch.setattr(
            voice,
            "settings",
            dataclasses.replace(settings, voice_end_after_complete_s=30.0),
        )
        rig = _Rig()
        rig.processor._completed = True
        await rig.frame(BotStoppedSpeakingFrame())
        first = rig.processor._auto_end_task
        assert first is not None
        await rig.frame(BotStartedSpeakingFrame())  # Next phrase starts.
        await asyncio.sleep(0)
        assert first.cancelled() or first.cancelling() or first.done()
        await rig.frame(BotStoppedSpeakingFrame())
        assert rig.processor._auto_end_task is not first
        rig.processor._cancel_auto_end()

    asyncio.run(scenario())


# Finding 2: rejected speech or a blip does not leave the timer off.
def _armed_then_user_spoke(rig: _Rig) -> None:
    rig.dog.on_bot_idle(None)
    rig.clock.at(2)
    rig.dog.on_user_activity()
    assert rig.dog.state is State.DISARMED


class _RejectGate(NullTurnGate):
    def classify_final(self, text: str, **_: Any) -> GateDecision:
        return GateDecision(False, "background")


def test_background_rejection_rearms_from_a_fresh_t0() -> None:
    async def scenario() -> None:
        rig = _Rig(_RejectGate())
        _armed_then_user_spoke(rig)
        rig.clock.at(3)
        await rig.processor._handle_final_transcript("haan yehi hai")
        assert rig.dog.state is State.ARMED
        await rig.run_to(8.9)
        assert rig.nudges() == []
        await rig.run_to(9)
        assert rig.nudges() == ["silence_nudge"]

    asyncio.run(scenario())


def test_rejection_while_the_bot_speaks_does_not_arm() -> None:
    async def scenario() -> None:
        rig = _Rig(_RejectGate())
        rig.dog.on_bot_idle(None)
        await rig.frame(BotStartedSpeakingFrame())
        rig.dog.on_user_activity()
        await rig.processor._handle_final_transcript("haan")
        assert rig.dog.state is State.DISARMED

    asyncio.run(scenario())


def test_vad_blip_without_a_final_rearms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        monkeypatch.setattr(voice, "USER_QUIET_GRACE_S", 0.02)
        rig = _Rig()
        rig.dog.on_bot_idle(None)
        await rig.frame(UserStartedSpeakingFrame())
        assert rig.dog.state is State.DISARMED
        await rig.frame(UserStoppedSpeakingFrame())
        await asyncio.sleep(0.1)
        assert rig.dog.state is State.ARMED

    asyncio.run(scenario())


def test_blip_check_is_cancelled_by_new_speech(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        monkeypatch.setattr(voice, "USER_QUIET_GRACE_S", 0.05)
        rig = _Rig()
        rig.dog.on_bot_idle(None)
        await rig.frame(UserStartedSpeakingFrame())
        await rig.frame(UserStoppedSpeakingFrame())
        await rig.frame(UserStartedSpeakingFrame())
        await asyncio.sleep(0.1)
        assert rig.dog.state is State.DISARMED

    asyncio.run(scenario())


# Finding 3: ambient speech that the gate will drop must not cut the bot.
def _strategy(gate: LockingTurnGate) -> tuple[LockAwareStartStrategy, list]:
    started: list[Any] = []
    strategy = LockAwareStartStrategy(gate=gate, min_words=2)

    async def on_started(_strategy: Any, params: Any) -> None:
        started.append(params)

    strategy.add_event_handler("on_user_turn_started", on_started)
    return strategy, started


def test_ambient_speech_does_not_interrupt_the_bot() -> None:
    async def scenario() -> None:
        gate = LockingTurnGate()
        gate.note_awaiting("field:residence.pin")
        strategy, started = _strategy(gate)
        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(ProposedUserStartedSpeakingFrame())
        await strategy.process_frame(
            InterimTranscriptionFrame("haan yehi hai", "u", "now")
        )
        assert started == []
        assert gate.classify_final(
            "haan yehi hai",
            bot_speaking=True,
            processing=False,
            awaiting="field:residence.pin",
        ) == GateDecision(False, "background")
        await strategy.process_frame(
            InterimTranscriptionFrame("pin is 560068", "u", "now")
        )
        assert len(started) == 1

    asyncio.run(scenario())


# Finding 4: bare yes/no in both scripts is a turn after the readback.
@pytest.mark.parametrize(
    "text",
    ["हाँ", "हां", "जी हाँ", "जी हां", "नहीं", "haan", "ji", "nahi", "Haan."],
)
def test_bare_yes_no_after_readback_is_a_turn(text: str) -> None:
    gate = LockingTurnGate()
    decision = gate.classify_final(
        text,
        bot_speaking=False,
        processing=False,
        awaiting="confirm:applicant.full_name",
    )
    assert decision.accept


@pytest.mark.parametrize("text", ["हाँ", "जी हाँ", "नहीं", "haan"])
def test_bare_yes_no_final_after_bot_stops_starts_the_turn(text: str) -> None:
    async def scenario() -> None:
        gate = LockingTurnGate()
        strategy, started = _strategy(gate)
        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(ProposedUserStartedSpeakingFrame())
        await strategy.process_frame(BotStoppedSpeakingFrame())
        await strategy.process_frame(TranscriptionFrame(text, "u", "now"))
        assert len(started) == 1

    asyncio.run(scenario())


# Finding 5: the legacy filler follows the 04 turn language.
def test_legacy_filler_uses_the_turn_language(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        monkeypatch.setattr(
            voice,
            "settings",
            dataclasses.replace(settings, voice_filler_delay_ms=0),
        )
        rig = _Rig()
        await rig.processor._delayed_filler("kya hai", "t1", 0, ENGLISH)
        await rig.processor._delayed_filler("what is it", "t2", 0, HINGLISH)
        texts = [f.text for f in rig.sent if isinstance(f, TTSSpeakFrame)]
        assert texts == [
            voice.context_filler("kya hai", hinglish=False),
            voice.context_filler("what is it", hinglish=True),
        ]
        assert texts[0] != texts[1]

    asyncio.run(scenario())


# Finding 6: a filler never trails its own answer.
def test_speak_filler_after_the_controller_stopped_queues_nothing() -> None:
    async def scenario() -> None:
        rig = _Rig()
        processor = rig.processor
        processor._active_generation = 3
        processor._filler_policy = FillerPolicy()
        processor._start_activity_filler("t1", 3, "en")
        controller = processor._filler
        assert controller is not None
        clip = CLIPS[0]
        controller.answer_ready()
        await processor._speak_filler(clip, 0, "t1", 3)
        assert processor._speech_queue.empty
        assert rig.sent == []
        controller.cancel("test")

    asyncio.run(scenario())


def test_queued_filler_is_dropped_once_answer_audio_started() -> None:
    async def scenario() -> None:
        rig = _Rig()
        processor = rig.processor
        key = processor._speech_queue.queue_filler(
            0, "One moment.", {"turn_id": "t1", "clip_id": "c"}, "t1", "en"
        )
        processor._answer_audio_turn_id = "t1"
        frame = TTSSpeakFrame("One moment.", append_to_context=False)
        frame.metadata[voice.SPEECH_KEY] = key
        await processor.process_frame(frame, DOWN)
        assert rig.sent == []

    asyncio.run(scenario())


# Finding 7: cleanup abandons the running turn.
def test_cleanup_cancels_the_turn_and_invalidates_its_generation() -> None:
    async def scenario() -> None:
        rig = _Rig()
        processor = rig.processor
        task = asyncio.ensure_future(asyncio.sleep(30))
        processor._agent_task = task
        generation = processor._active_generation
        is_current = lambda: generation == processor._active_generation
        assert is_current()
        await processor.cleanup()
        await asyncio.sleep(0)
        assert task.cancelled()
        assert not is_current()

    asyncio.run(scenario())


# Finding 8: the completed teardown is written once per completion.
def test_goodbye_writes_the_ending_once_per_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        writes: list[str] = []

        def fake_write(_self: Any, text: str) -> tuple[dict, bool, bool]:
            writes.append("completed")
            return {"type": "session_ending"}, True, True

        monkeypatch.setattr(
            FormConversationProcessor, "_write_completed_ending", fake_write
        )
        monkeypatch.setattr(voice, "GOODBYE_PLAYBACK_CAP_S", 0.02)
        monkeypatch.setattr(
            voice,
            "settings",
            dataclasses.replace(settings, voice_end_after_complete_s=0.0),
        )
        rig = _Rig()
        rig.processor._completed = True
        await rig.processor._auto_end()
        await rig.processor._auto_end()  # A restart after a barge-in.
        assert writes == ["completed"]
        # An edit clears completion; the next completion writes again.
        rig.processor._apply_completion({"state": {"completed_at": None}})
        rig.processor._apply_completion({"state": {"completed_at": "now"}})
        await rig.processor._auto_end()
        assert writes == ["completed", "completed"]

    asyncio.run(scenario())


def test_goodbye_waits_for_every_sentence_to_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        monkeypatch.setattr(
            FormConversationProcessor,
            "_write_completed_ending",
            lambda _self, text: ({"type": "x"}, True, True),
        )
        monkeypatch.setattr(
            voice,
            "settings",
            dataclasses.replace(settings, voice_end_after_complete_s=0.0),
        )
        rig = _Rig()
        rig.processor._completed = True
        task = asyncio.ensure_future(rig.processor._auto_end())
        await asyncio.sleep(0.05)
        # Both sentences were already released (queue empty): the first stop
        # alone must not end the call.
        for item in [f for f in rig.sent if isinstance(f, TTSSpeakFrame)]:
            await rig.frame(item)
        expected = rig.processor._goodbye_expected
        assert expected >= 2
        await rig.frame(BotStoppedSpeakingFrame())
        await asyncio.sleep(0.05)
        assert not task.done()
        for _ in range(expected - 1):
            await rig.frame(BotStoppedSpeakingFrame())
        await asyncio.wait_for(task, 1)

    asyncio.run(scenario())


# Finding 9: a turn that speaks nothing re-arms the timer.
def test_failed_turn_without_speech_rearms_the_timer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        monkeypatch.setattr(voice, "USER_QUIET_GRACE_S", 0.02)
        monkeypatch.setattr(voice, "get_state", lambda _id: {"revision": 0})

        def boom(*_: Any, **__: Any) -> None:
            raise RuntimeError("boom")

        monkeypatch.setattr(voice, "process_message", boom)
        rig = _Rig()
        rig.dog.on_bot_idle(None)
        rig.dog.on_user_activity()
        rig.dog.on_processing_started()
        await rig.processor._run_agent("hello", "t1", 0, ENGLISH)
        await asyncio.sleep(0.1)
        assert rig.dog.state is State.ARMED

    asyncio.run(scenario())


# Finding 10: no prewarm thread when disabled or input is frozen.
def test_prewarm_is_skipped_when_disabled_or_frozen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        calls: list[int] = []
        monkeypatch.setattr(voice.llm, "prewarm", lambda: calls.append(1))
        monkeypatch.setattr(
            voice,
            "settings",
            dataclasses.replace(settings, llm_prewarm_on_partial=False),
        )
        rig = _Rig()
        rig.processor._prewarm_llm()
        assert rig.processor._prewarm_task is None
        monkeypatch.setattr(
            voice,
            "settings",
            dataclasses.replace(settings, llm_prewarm_on_partial=True),
        )
        gate = LockingTurnGate()
        gate._dropped_utterance = True
        rig2 = _Rig(gate)
        rig2.processor._prewarm_llm()
        assert rig2.processor._prewarm_task is None
        rig.processor._prewarm_llm()
        assert rig.processor._prewarm_task is not None
        await rig.processor._prewarm_task
        assert calls == [1]

    asyncio.run(scenario())


def test_no_longer_completed_neither_emits_nor_ends_the_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        monkeypatch.setattr(
            FormConversationProcessor,
            "_write_completed_ending",
            lambda _self, text: ({"type": "session_ending"}, False, False),
        )
        monkeypatch.setattr(
            voice,
            "settings",
            dataclasses.replace(settings, voice_end_after_complete_s=0.0),
        )
        rig = _Rig()
        rig.processor._completed = True
        await rig.processor._auto_end()
        assert rig.sent == []

    asyncio.run(scenario())


def test_reconnected_completed_session_still_says_goodbye_and_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        from pipecat.frames.frames import EndFrame

        monkeypatch.setattr(
            FormConversationProcessor,
            "_write_completed_ending",
            lambda _self, text: ({"type": "session_ending"}, False, True),
        )
        monkeypatch.setattr(voice, "GOODBYE_PLAYBACK_CAP_S", 0.02)
        monkeypatch.setattr(
            voice,
            "settings",
            dataclasses.replace(settings, voice_end_after_complete_s=0.0),
        )
        rig = _Rig()
        rig.processor._completed = True
        await rig.processor._auto_end()
        assert any(isinstance(f, TTSSpeakFrame) for f in rig.sent)
        assert isinstance(rig.sent[-1], EndFrame)
        assert not any(
            getattr(f, "message", {}).get("type") == "session_ending"
            for f in rig.sent
        )

    asyncio.run(scenario())


def test_filler_stop_during_a_turn_does_not_block_rearm_after_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        monkeypatch.setattr(voice, "USER_QUIET_GRACE_S", 0.02)
        monkeypatch.setattr(voice, "get_state", lambda _id: {"revision": 0})

        def boom(*_: Any, **__: Any) -> None:
            raise RuntimeError("boom")

        monkeypatch.setattr(voice, "process_message", boom)
        rig = _Rig()
        rig.dog.on_bot_idle(None)
        rig.dog.on_user_activity()
        rig.dog.on_processing_started()
        rig.processor._agent_task = asyncio.ensure_future(asyncio.sleep(5))
        await rig.frame(BotStartedSpeakingFrame())  # Filler plays.
        await rig.frame(BotStoppedSpeakingFrame())  # No arm: processing.
        assert rig.dog.state is State.DISARMED
        rig.processor._agent_task.cancel()
        rig.processor._agent_task = None
        await rig.processor._run_agent("hello", "t1", 0, ENGLISH)
        await asyncio.sleep(0.1)
        assert rig.dog.state is State.ARMED

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "text", ["bas bas", "bas ho gaya", "ruko", "wait a second", "ek minute"]
)
def test_stop_words_always_barge_in(text: str) -> None:
    async def scenario() -> None:
        gate = LockingTurnGate()
        gate.note_awaiting("field:residence.pin")
        assert not gate.is_ambient(text)
        assert not turn_control.is_background(text, "field:residence.pin")
        strategy, started = _strategy(gate)
        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(ProposedUserStartedSpeakingFrame())
        await strategy.process_frame(
            InterimTranscriptionFrame(text, "u", "now")
        )
        if len(text.split()) >= 2:
            assert len(started) == 1

    asyncio.run(scenario())
