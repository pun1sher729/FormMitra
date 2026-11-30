"""Stream 06: input lock, backchannel, background speech, export guard."""

from __future__ import annotations

import asyncio
import dataclasses
import time
from typing import Any

import pytest
from pipecat.frames.frames import BotStartedSpeakingFrame
from pipecat.frames.frames import BotStoppedSpeakingFrame
from pipecat.frames.frames import InterimTranscriptionFrame
from pipecat.frames.frames import OutputTransportMessageUrgentFrame
from pipecat.frames.frames import ProposedUserStartedSpeakingFrame
from pipecat.frames.frames import TranscriptionFrame
from pipecat.frames.frames import TTSSpeakFrame
from pipecat.frames.frames import UserStartedSpeakingFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.processors.frame_processor import FrameDirection
from pipecat.tests.utils import SleepFrame
from pipecat.tests.utils import run_test
from pipecat.turns.user_stop import ExternalUserTurnStopStrategy
from pipecat.turns.user_turn_processor import UserTurnProcessor
from pipecat.turns.user_turn_strategies import UserTurnStrategies

from backend.app import engine
from backend.app import main
from backend.app import turn_control
from backend.app import voice
from backend.app.database import initialize_database
from backend.app.engine import FormMitraError
from backend.app.filler import SpeechState
from backend.app.turn_control import LockAwareStartStrategy
from backend.app.turn_control import LockingTurnGate
from backend.app.turn_control import detect_overlap
from backend.app.turn_control import is_explicit_export_approval
from backend.app.voice import FormConversationProcessor
from backend.app.voice import TurnLatency
from backend.app.voice_hooks import NullSilenceWatchdog


@dataclasses.dataclass
class _Rig:
    processor: FormConversationProcessor
    sent: list[Any]
    calls: list[str]


def _rig(
    monkeypatch: pytest.MonkeyPatch,
    gate: Any,
    *,
    seconds: float = 0.3,
    error: Exception | None = None,
    session_id: str = "tc",
    filler_mode: str = "legacy",
) -> _Rig:
    """A voice processor with a fake engine that takes `seconds` per turn."""
    calls: list[str] = []

    def fake_process_message(
        session_id: str, *, message: str, **_: Any
    ) -> dict[str, Any]:
        calls.append(message)
        time.sleep(seconds)
        if error is not None:
            raise error
        return {
            "reply": "Noted.",
            "revision": 0,
            "changes": [],
            "state": {"active_field": None, "awaiting": None},
            "source": None,
        }

    monkeypatch.setattr(voice, "get_state", lambda _id: {"revision": 0})
    monkeypatch.setattr(voice, "process_message", fake_process_message)
    processor = FormConversationProcessor(
        session_id,
        TurnLatency(),
        None,
        filler_mode=filler_mode,
        speech_state=SpeechState(pending_timeout_s=0.02),
        gate=gate,
    )
    rig = _Rig(processor, [], calls)

    async def record(
        frame: Any, direction: Any = None, callback: Any = None
    ) -> None:
        rig.sent.append(frame)

    processor.push_frame = record  # type: ignore[method-assign]
    processor.queue_frame = record  # type: ignore[method-assign]
    processor.create_task = (  # type: ignore[method-assign]
        lambda coroutine, name=None: asyncio.get_running_loop().create_task(
            coroutine
        )
    )
    return rig


def _events(sent: list[Any], kind: str) -> list[dict[str, Any]]:
    return [
        frame.message
        for frame in sent
        if isinstance(frame, OutputTransportMessageUrgentFrame)
        and frame.message["type"] == kind
    ]


async def _start(rig: _Rig) -> None:
    await rig.processor.process_frame(
        UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM
    )


# 1. Speech start while processing.
def test_speech_start_while_locked_changes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        rig = _rig(monkeypatch, LockingTurnGate())
        processor = rig.processor
        await processor._handle_final_transcript("Is Aadhaar mandatory?")
        generation = processor._active_generation
        task = processor._agent_task
        filler = processor._filler_task
        await _start(rig)
        assert processor._active_generation == generation
        assert task is not None and not task.cancelled()
        assert filler is not None and not filler.cancelled()
        await asyncio.sleep(0.4)
        assert rig.calls == ["Is Aadhaar mandatory?"]

    asyncio.run(scenario())


# 2. A final transcript while locked.
def test_final_while_locked_is_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        rig = _rig(monkeypatch, LockingTurnGate())
        await rig.processor._handle_final_transcript("Is Aadhaar mandatory?")
        turn = await rig.processor._handle_final_transcript("hello again")
        assert turn is None
        await asyncio.sleep(0.4)
        assert rig.calls == ["Is Aadhaar mandatory?"]
        ignored = _events(rig.sent, "utterance_ignored")
        assert [item["reason"] for item in ignored] == ["locked"]
        assert rig.processor._latency.gate_ignored == 1

    asyncio.run(scenario())


# 3. Release on answer, error and timeout; events come in pairs.
def test_lock_releases_when_answer_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        rig = _rig(monkeypatch, LockingTurnGate(), seconds=0.05)
        await rig.processor._handle_final_transcript("Is Aadhaar mandatory?")
        assert rig.processor.gate.locked
        await asyncio.sleep(0.2)
        assert not rig.processor.gate.locked
        events = _events(rig.sent, "input_locked")
        assert [e["locked"] for e in events] == [True, False]
        assert events[1]["reason"] == "answer_started"
        assert rig.processor._latency.lock_ms is not None
        assert _events(rig.sent, "turn_result")

    asyncio.run(scenario())


def test_lock_releases_on_agent_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        rig = _rig(
            monkeypatch,
            LockingTurnGate(),
            seconds=0.01,
            error=RuntimeError("boom"),
        )
        await rig.processor._handle_final_transcript("Is Aadhaar mandatory?")
        await asyncio.sleep(0.2)
        assert not rig.processor.gate.locked
        events = _events(rig.sent, "input_locked")
        assert [e["locked"] for e in events] == [True, False]
        assert events[1]["reason"] == "error"

    asyncio.run(scenario())


def test_lock_releases_on_form_error_and_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        gate = LockingTurnGate()
        gate.on_processing_started("t1")
        gate.on_turn_ended("other", "error")
        assert gate.locked
        gate.on_turn_ended("t1", "cancelled")
        assert not gate.locked

    asyncio.run(scenario())


def test_lock_releases_on_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        rig = _rig(
            monkeypatch, LockingTurnGate(lock_timeout_s=0.05), seconds=0.5
        )
        await rig.processor._handle_final_transcript("Is Aadhaar mandatory?")
        await asyncio.sleep(0.15)
        assert not rig.processor.gate.locked
        events = _events(rig.sent, "input_locked")
        assert [e["locked"] for e in events] == [True, False]
        assert events[1]["reason"] == "timeout"
        await asyncio.sleep(0.5)

    asyncio.run(scenario())


def test_timeout_without_a_running_loop() -> None:
    gate = LockingTurnGate(lock_timeout_s=0.01)
    gate.on_processing_started("t1")
    time.sleep(0.03)
    assert not gate.locked


def test_build_uses_form_agent_timeout_plus_margin() -> None:
    from backend.app.config import settings

    gate = turn_control.build(settings)
    assert gate._lock_timeout_s == (
        settings.form_agent_timeout_s + turn_control.LOCK_TIMEOUT_MARGIN_S
    )


# 4. After the lock, a multi-word correction interrupts.
def test_correction_during_answer_interrupts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        rig = _rig(monkeypatch, LockingTurnGate(), seconds=0.01)
        processor = rig.processor
        await processor._handle_final_transcript("Is Aadhaar mandatory?")
        await asyncio.sleep(0.15)
        assert not processor.gate.locked
        generation = processor._active_generation
        await _start(rig)
        assert processor._active_generation == generation + 1
        turn = await processor._handle_final_transcript("No, change the year")
        assert turn is not None
        await asyncio.sleep(0.1)

    asyncio.run(scenario())


# 5. A backchannel while the bot speaks.
def test_backchannel_while_bot_speaks_is_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        rig = _rig(monkeypatch, LockingTurnGate())
        processor = rig.processor
        await processor.process_frame(
            BotStartedSpeakingFrame(), FrameDirection.DOWNSTREAM
        )
        generation = processor._active_generation
        for text in ("hmm", "Haan ji", "okay."):
            assert await processor._handle_final_transcript(text) is None
        assert processor._active_generation == generation
        reasons = {e["reason"] for e in _events(rig.sent, "utterance_ignored")}
        assert reasons == {"backchannel"}
        assert rig.calls == []
        # Three words are no longer a backchannel.
        assert await processor._handle_final_transcript("haan ji haan")
        await asyncio.sleep(0.4)

    asyncio.run(scenario())


# 6. Bot finished, awaiting a confirmation: "haan" is an answer.
@pytest.mark.parametrize(
    "awaiting", ["confirm:dob.date", "draft_consent", "export_approval"]
)
def test_short_yes_is_accepted_after_bot_finishes(
    monkeypatch: pytest.MonkeyPatch, awaiting: str
) -> None:
    async def scenario() -> None:
        rig = _rig(monkeypatch, LockingTurnGate(), seconds=0.01)
        processor = rig.processor
        processor._awaiting = awaiting
        await processor.process_frame(
            BotStartedSpeakingFrame(), FrameDirection.DOWNSTREAM
        )
        await processor.process_frame(
            BotStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM
        )
        assert await processor._handle_final_transcript("haan") is not None
        await asyncio.sleep(0.1)
        assert rig.calls == ["haan"]

    asyncio.run(scenario())


# 7. Background speech.
def test_background_phrase_is_ignored_but_a_value_is_not() -> None:
    gate = LockingTurnGate()
    awaiting = "field:residence.pin"
    quiet = {"bot_speaking": False, "processing": False}
    tv = gate.classify_final("Haan, yehi hai!", awaiting=awaiting, **quiet)
    assert (tv.accept, tv.reason) == (False, "background")
    value = gate.classify_final(
        "five six zero zero six eight", awaiting=awaiting, **quiet
    )
    assert value.accept
    assert gate.classify_final("560068", awaiting=awaiting, **quiet).accept
    # Not awaiting a field, a question, or too long: accept (conservative).
    assert gate.classify_final("chalo", awaiting=None, **quiet).accept
    assert gate.classify_final(
        "chalo kya hai?", awaiting=awaiting, **quiet
    ).accept
    assert gate.classify_final(
        "haan yehi hai chalo", awaiting=awaiting, **quiet
    ).accept
    # A yes/no field: "haan" is a value, so it goes to the engine.
    assert gate.classify_final(
        "haan", awaiting="field:photo.availability", **quiet
    ).accept


def test_noise_is_rejected() -> None:
    gate = LockingTurnGate()
    for text in ("", " ... ", "umm", "uh, um", "[noise]", "(cough)"):
        decision = gate.classify_final(
            text, bot_speaking=False, processing=False, awaiting=None
        )
        assert (decision.accept, decision.reason) == (False, "noise"), text
    assert gate.classify_final(
        "um 560068", bot_speaking=False, processing=False, awaiting=None
    ).accept


# 8. Export approval truth table.
@pytest.mark.parametrize(
    "text",
    [
        "yes, generate the draft",
        "Yes, generate the draft",
        "haan, draft banao",
        "generate my draft",
        "draft bana do",
        "Yes please generate the draft now",
    ],
)
def test_export_approval_accepts_explicit_phrases(text: str) -> None:
    assert is_explicit_export_approval(text)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "haan",
        "yes",
        "okay",
        "theek hai",
        "haan theek hai",
        "yes, don't generate the draft",
        "do not generate the draft",
        "draft mat banao",
        "draft nahi banana",
        "no, generate the draft",
        "wait, generate the draft later",
        "should I generate the draft?",
        "can you generate the draft",
        "what happens if I generate the draft",
        "generate the draft?",
        "kya draft banao",
        "haan draft banao, kya PIN sahi hai",
        "generate the draft, how long will it take",
        "yes generate the draft but what about my address",
        "draft banao lekin pehle address check karo",
        "generate the draft if my pin is right",
        "haan " * 14 + "generate the draft",
    ],
)
def test_export_approval_rejects_everything_else(text: str) -> None:
    assert not is_explicit_export_approval(text)


# 9. Overlap detection.
def test_overlap_detection() -> None:
    awaiting = "field:residence.pin"
    assert detect_overlap("mummy PIN kya hai... 560068", awaiting)
    assert detect_overlap("560068 aur 560070", awaiting)
    assert not detect_overlap("560068", awaiting)
    assert not detect_overlap("560068, sorry, 560070", awaiting)
    assert not detect_overlap("mummy, PIN kya hai?", awaiting)
    assert not detect_overlap("my pin is 560068", None)
    assert not detect_overlap("", awaiting)


def test_overlap_reply_proposes_nothing() -> None:
    initialize_database()
    session = engine.create_session()
    session_id = session["session_id"]
    ctx = engine.TurnContext(
        session_id=session_id,
        message="mummy PIN kya hai 560068",
        turn_id="o1",
        idempotency_key="o1",
        expected_revision=0,
        overlap_suspected=True,
    )
    result = engine.single_speaker_response(ctx)
    assert result["changes"] == []
    assert "more than one voice" in result["reply"]
    assert engine.get_state(session_id)["values"] == {}


# 10. VOICE_INPUT_LOCK=off keeps today's barge-in.
def test_lock_off_keeps_barge_in(monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        rig = _rig(monkeypatch, LockingTurnGate(lock_mode="off"))
        processor = rig.processor
        await processor._handle_final_transcript("Is Aadhaar mandatory?")
        generation = processor._active_generation
        await _start(rig)
        assert processor._active_generation == generation + 1
        assert _events(rig.sent, "input_locked") == []
        # Backchannel and noise rules still apply.
        assert await processor._handle_final_transcript("umm") is None
        await asyncio.sleep(0.4)

    asyncio.run(scenario())


# 11. Silence-audio policy and backchannel on the strategy itself.
class _FakeWatchdog(NullSilenceWatchdog):

    def __init__(self, policy: str | None) -> None:
        self.policy = policy

    def interrupt_policy(self) -> Any:
        return self.policy


def _strategy(
    policy: str | None = None, gate: Any = None, min_words: int = 2
) -> tuple[LockAwareStartStrategy, list[Any]]:
    started: list[Any] = []
    strategy = LockAwareStartStrategy(
        gate=gate or LockingTurnGate(),
        watchdog=_FakeWatchdog(policy),
        min_words=min_words,
    )

    async def on_started(_strategy: Any, params: Any) -> None:
        started.append(params)

    strategy.add_event_handler("on_user_turn_started", on_started)
    return strategy, started


def test_block_policy_drops_proposal_and_final_is_accepted() -> None:
    async def scenario() -> None:
        strategy, started = _strategy("block")
        await strategy.process_frame(ProposedUserStartedSpeakingFrame())
        assert started == [] and strategy.blocked == 1
        gate = LockingTurnGate()
        decision = gate.classify_final(
            "haan bolo", bot_speaking=True, processing=False, awaiting=None
        )
        assert decision.accept

    asyncio.run(scenario())


def test_immediate_policy_interrupts_on_first_word() -> None:
    async def scenario() -> None:
        strategy, started = _strategy("immediate")
        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(ProposedUserStartedSpeakingFrame())
        assert len(started) == 1
        assert started[0].enable_interruptions is True

    asyncio.run(scenario())


def test_strategy_drops_proposal_while_locked() -> None:
    async def scenario() -> None:
        gate = LockingTurnGate()
        gate.on_processing_started("t1")
        strategy, started = _strategy(None, gate)
        await strategy.process_frame(ProposedUserStartedSpeakingFrame())
        await strategy.process_frame(
            InterimTranscriptionFrame("no change the year", "u", "now")
        )
        assert started == []
        gate.on_answer_audio_started("t1")
        await strategy.process_frame(ProposedUserStartedSpeakingFrame())
        assert len(started) == 1

    asyncio.run(scenario())


def test_strategy_holds_until_real_words_while_bot_speaks() -> None:
    async def scenario() -> None:
        strategy, started = _strategy()
        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(ProposedUserStartedSpeakingFrame())
        assert started == []
        for text in ("hmm", "haan ji"):
            await strategy.process_frame(
                InterimTranscriptionFrame(text, "u", "now")
            )
        assert started == []
        await strategy.process_frame(
            InterimTranscriptionFrame("no change", "u", "now")
        )
        assert len(started) == 1

    asyncio.run(scenario())


def test_strategy_is_instant_when_bot_is_silent() -> None:
    async def scenario() -> None:
        strategy, started = _strategy()
        await strategy.process_frame(ProposedUserStartedSpeakingFrame())
        assert len(started) == 1

    asyncio.run(scenario())


def test_strategy_late_final_marks_the_start() -> None:
    async def scenario() -> None:
        gate = LockingTurnGate()
        strategy, started = _strategy(None, gate)
        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(ProposedUserStartedSpeakingFrame())
        await strategy.process_frame(
            TranscriptionFrame("no change the year", "u", "now", finalized=True)
        )
        assert len(started) == 1
        assert gate.consume_late_start() is True
        assert gate.consume_late_start() is False

    asyncio.run(scenario())


def test_late_turn_start_does_not_cancel_its_own_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        gate = LockingTurnGate(lock_mode="off")
        rig = _rig(monkeypatch, gate)
        processor = rig.processor
        await processor._handle_final_transcript("no change the year")
        generation = processor._active_generation
        gate.mark_late_start()
        await _start(rig)
        assert processor._active_generation == generation
        await _start(rig)
        assert processor._active_generation == generation + 1
        await asyncio.sleep(0.4)

    asyncio.run(scenario())


# Section 0: Sarvam proposals must be resolved by a UserTurnProcessor.
def test_proposed_speech_start_bumps_generation_through_turn_processor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        gate = LockingTurnGate()
        rig = _rig(monkeypatch, gate)
        processor = rig.processor
        user_turn = UserTurnProcessor(
            user_turn_strategies=UserTurnStrategies(
                start=[
                    LockAwareStartStrategy(
                        gate=gate, watchdog=processor.watchdog
                    )
                ],
                stop=[ExternalUserTurnStopStrategy()],
            )
        )
        # Use the real push_frame so frames flow through the pipeline.
        del processor.push_frame
        del processor.queue_frame
        before = processor._active_generation
        await run_test(
            Pipeline([user_turn, processor]),
            frames_to_send=[
                ProposedUserStartedSpeakingFrame(),
                SleepFrame(0.2),
            ],
        )
        # One bump for the barge-in, one from cleanup() at pipeline end.
        assert processor._active_generation == before + 2

    asyncio.run(scenario())


def test_proposal_during_lock_never_reaches_the_voice_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        gate = LockingTurnGate()
        gate.on_processing_started("t1")
        rig = _rig(monkeypatch, gate)
        processor = rig.processor
        user_turn = UserTurnProcessor(
            user_turn_strategies=UserTurnStrategies(
                start=[
                    LockAwareStartStrategy(
                        gate=gate, watchdog=processor.watchdog
                    )
                ],
                stop=[ExternalUserTurnStopStrategy()],
            )
        )
        del processor.push_frame
        del processor.queue_frame
        before = processor._active_generation
        await run_test(
            Pipeline([user_turn, processor]),
            frames_to_send=[
                ProposedUserStartedSpeakingFrame(),
                SleepFrame(0.2),
            ],
        )
        # Only the bump from cleanup() at pipeline end; no barge-in bump.
        assert processor._active_generation == before + 1

    asyncio.run(scenario())


# Text mode: 409 while a voice turn is processing.
def test_text_message_is_rejected_while_voice_turn_processes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        rig = _rig(monkeypatch, LockingTurnGate(), session_id="s-409")
        await rig.processor._handle_final_transcript("Is Aadhaar mandatory?")
        assert turn_control.voice_turn_in_progress("s-409")
        with pytest.raises(FormMitraError) as raised:
            main.message(
                "s-409",
                main.MessageRequest(
                    message="hi",
                    turn_id="x",
                    idempotency_key="x",
                    expected_revision=0,
                ),
            )
        assert raised.value.code == "TURN_IN_PROGRESS"
        assert raised.value.status_code == 409
        await asyncio.sleep(0.4)
        assert not turn_control.voice_turn_in_progress("s-409")

    asyncio.run(scenario())


def test_turn_flag_is_cleared_only_by_its_own_turn() -> None:
    turn_control.set_voice_turn("s", "a")
    turn_control.clear_voice_turn("s", "b")
    assert turn_control.voice_turn_in_progress("s")
    turn_control.clear_voice_turn("s", "a")
    assert not turn_control.voice_turn_in_progress("s")


def test_latency_event_carries_gate_counters() -> None:
    async def scenario() -> list[Any]:
        sent: list[Any] = []
        latency = TurnLatency(generation_id="g", gate_ignored=2, lock_ms=120)
        processor = voice.VoiceLatencyProcessor(latency)

        async def record(frame: Any, direction: Any = None) -> None:
            sent.append(frame)

        processor.push_frame = record  # type: ignore[method-assign]
        from pipecat.frames.frames import TTSStartedFrame

        await processor.process_frame(
            TTSStartedFrame(), FrameDirection.DOWNSTREAM
        )
        return sent

    sent = asyncio.run(scenario())
    event = _events(sent, "latency")[0]
    assert event["gate_ignored"] == 2 and event["lock_ms"] == 120


# ---- Review fixes -------------------------------------------------------


def _locked_gate() -> LockingTurnGate:
    gate = LockingTurnGate()
    gate.on_processing_started("t1")
    return gate


def test_utterance_dropped_during_lock_stays_ignored_after_unlock() -> None:
    async def scenario() -> None:
        gate = _locked_gate()
        strategy, started = _strategy(None, gate)
        await strategy.process_frame(ProposedUserStartedSpeakingFrame())
        assert started == [] and gate.input_frozen
        gate.on_answer_audio_started("t1")  # Lock ends mid-utterance.
        assert gate.input_frozen
        args = {"bot_speaking": True, "processing": False, "awaiting": None}
        first = gate.classify_final("no change the year", **args)
        assert (first.accept, first.reason) == (False, "locked")
        assert not gate.input_frozen
        assert gate.classify_final("no change the year", **args).accept

    asyncio.run(scenario())


def test_next_accepted_proposal_clears_the_dropped_mark() -> None:
    async def scenario() -> None:
        gate = _locked_gate()
        strategy, started = _strategy(None, gate)
        await strategy.process_frame(ProposedUserStartedSpeakingFrame())
        gate.on_answer_audio_started("t1")
        await strategy.process_frame(ProposedUserStartedSpeakingFrame())
        assert len(started) == 1 and not gate.input_frozen
        assert gate.interrupts_blocked == 1 and gate.interrupts_allowed == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("policy", ["block", "immediate"])
def test_silence_audio_proposal_clears_a_stale_dropped_mark(
    policy: str,
) -> None:
    async def scenario() -> None:
        gate = _locked_gate()
        strategy, _ = _strategy(None, gate)
        # Dropped during the lock, and no final ever follows (a cough).
        await strategy.process_frame(ProposedUserStartedSpeakingFrame())
        gate.on_answer_audio_started("t1")
        assert gate.input_frozen
        silence_strategy, _ = _strategy(policy, gate)
        gate.attach_watchdog(_FakeWatchdog(policy))
        await silence_strategy.process_frame(ProposedUserStartedSpeakingFrame())
        assert not gate.input_frozen
        decision = gate.classify_final(
            "haan main yahin hoon",
            bot_speaking=True,
            processing=False,
            awaiting=None,
        )
        assert decision.accept

    asyncio.run(scenario())


def test_interims_are_not_emitted_while_input_is_frozen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        rig = _rig(monkeypatch, LockingTurnGate())
        processor = rig.processor
        await processor._handle_final_transcript("Is Aadhaar mandatory?")
        await processor.process_frame(
            InterimTranscriptionFrame("560068", "u", "now"),
            FrameDirection.DOWNSTREAM,
        )
        assert _events(rig.sent, "transcript_partial") == []
        assert _events(rig.sent, "value_candidate") == []
        await asyncio.sleep(0.4)

    asyncio.run(scenario())


def test_overlap_ignores_values_of_another_kind() -> None:
    pin = "field:residence.pin"
    assert not detect_overlap("560068 and my phone is 9876543210", pin)
    assert detect_overlap("560068 560070", pin)
    phone = "field:contact.phone"
    assert not detect_overlap("9876543210 and pin 560068", phone)
    assert not detect_overlap("9876543210 and 919876543210", phone)
    assert detect_overlap("9876543210 aur 9123456789", phone)


def test_nudge_playing_accepts_short_answers_on_the_same_gate() -> None:
    async def scenario() -> None:
        gate = LockingTurnGate()
        watchdog = _FakeWatchdog("block")
        gate.attach_watchdog(watchdog)
        strategy = LockAwareStartStrategy(gate=gate, watchdog=watchdog)
        await strategy.process_frame(BotStartedSpeakingFrame())
        await strategy.process_frame(ProposedUserStartedSpeakingFrame())
        assert strategy.blocked == 1
        assert not gate.input_frozen  # Not marked: the answer is accepted.
        for text, awaiting in (
            ("haan", None),
            ("haan", "field:residence.house"),
        ):
            decision = gate.classify_final(
                text, bot_speaking=True, processing=False, awaiting=awaiting
            )
            assert decision.accept, text
        watchdog.policy = None
        assert not gate.classify_final(
            "haan", bot_speaking=True, processing=False, awaiting=None
        ).accept

    asyncio.run(scenario())


def test_ignored_speech_and_dropped_proposals_reset_the_watchdog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    activity: list[str] = []

    class Spy(NullSilenceWatchdog):

        def on_user_activity(self) -> None:
            activity.append("activity")

    async def scenario() -> None:
        gate = LockingTurnGate()
        rig = _rig(monkeypatch, gate)
        rig.processor._watchdog = Spy()
        processor = rig.processor
        await processor.process_frame(
            BotStartedSpeakingFrame(), FrameDirection.DOWNSTREAM
        )
        await processor._handle_final_transcript("hmm")  # Backchannel.
        assert activity == ["activity"]
        await processor._handle_final_transcript("umm")  # Noise.
        assert activity == ["activity"]
        strategy = LockAwareStartStrategy(gate=gate, watchdog=Spy())
        gate.on_processing_started("t9")
        await strategy.process_frame(ProposedUserStartedSpeakingFrame())
        assert len(activity) == 2

    asyncio.run(scenario())


def test_cleanup_releases_lock_and_detaches_listener(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        rig = _rig(monkeypatch, LockingTurnGate(), session_id="s-clean")
        processor = rig.processor
        await processor._handle_final_transcript("Is Aadhaar mandatory?")
        gate = processor.gate
        assert gate.locked and turn_control.voice_turn_in_progress("s-clean")
        await asyncio.sleep(0.05)  # Let the lock-start event go out.
        sent_before = len(rig.sent)
        await processor.cleanup()
        assert not gate.locked and gate._timer is None
        assert not turn_control.voice_turn_in_progress("s-clean")
        await asyncio.sleep(0.4)
        assert _events(rig.sent[sent_before:], "input_locked") == []

    asyncio.run(scenario())


def test_lock_in_activity_mode_ends_only_on_answer_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        gate = LockingTurnGate()
        rig = _rig(monkeypatch, gate, seconds=0.5, filler_mode="activity")
        processor = rig.processor
        await processor._handle_final_transcript("Is Aadhaar mandatory?")
        turn_id = processor._last_turn_id
        assert gate.locked and turn_id is not None
        generation = processor._active_generation
        queue = processor._speech_queue
        filler_key = queue.queue_filler(
            generation,
            "One moment.",
            {"type": "assistant_filler", "turn_id": turn_id},
            turn_id,
        )
        frame = TTSSpeakFrame("One moment.")
        frame.metadata[voice.SPEECH_KEY] = filler_key
        await processor._release_speech(frame, FrameDirection.DOWNSTREAM)
        assert gate.locked
        answer_key = queue.queue_answer(generation, ["Done."], turn_id)[0]
        frame = TTSSpeakFrame("Done.")
        frame.metadata[voice.SPEECH_KEY] = answer_key
        await processor._release_speech(frame, FrameDirection.DOWNSTREAM)
        assert not gate.locked
        await asyncio.sleep(0.6)

    asyncio.run(scenario())


def test_stale_late_start_mark_is_ignored() -> None:
    gate = LockingTurnGate()
    gate.mark_late_start()
    gate._late_start_at -= 5
    assert gate.consume_late_start() is False
    gate.mark_late_start()
    gate.clear_late_start()
    assert gate.consume_late_start() is False


def test_ignored_preview_hides_spoken_digits() -> None:
    preview = turn_control.safe_preview("five six zero 560068 chalo")
    assert "five" not in preview and "5" not in preview
    assert turn_control.safe_preview("done please") == "done please"


def test_turn_in_progress_reply_has_hinglish() -> None:
    from backend.app.replies import reply

    assert reply("turn_in_progress", "hinglish") != reply("turn_in_progress")
