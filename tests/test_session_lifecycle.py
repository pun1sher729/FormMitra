"""Tests for stream 05: silence watchdog, completion and explicit end."""

from __future__ import annotations

import asyncio
import dataclasses
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    EndFrame,
    TTSSpeakFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.processors.frameworks.rtvi import RTVIClientMessageFrame

from backend.app import domain, engine, replies, session_lifecycle, voice
from backend.app.config import settings
from backend.app.database import connect, initialize_database
from backend.app.engine import create_session, get_state, start_application
from backend.app.filler import SpeechState
from backend.app.main import app
from backend.app.session_lifecycle import State, TimedSilenceWatchdog
from backend.app.voice import FormConversationProcessor, TurnLatency
from backend.app.voice_hooks import NullSilenceWatchdog, NullTurnGate
from backend.app.voice_hooks import TurnLanguage

ENGLISH = TurnLanguage("en-IN", "english", "hi-IN", "sticky")
HINGLISH = TurnLanguage("hi-IN", "hinglish", "hi-IN", "stt")


@pytest.fixture(autouse=True)
def _database() -> None:
    initialize_database()


class Clock:
    """A fake monotonic clock."""

    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def at(self, seconds: float) -> None:
        """Moves to `seconds` after t=0 of the test (t=0 is 100.0)."""
        self.now = 100.0 + seconds


class Rig:
    """A watchdog with recording fakes and a fake clock."""

    def __init__(
        self,
        *,
        status: str = "unfilled",
        label: str | None = "full name",
        language: TurnLanguage = ENGLISH,
        session_id: str | None = None,
    ) -> None:
        self.clock = Clock()
        self.spoken: list[tuple[str, str]] = []
        self.ended: list[str] = []
        self.events: list[dict[str, Any]] = []
        self.status = status
        self.label = label
        self.language = language

        async def speak(text: str, kind: str) -> None:
            self.spoken.append((text, kind))

        async def end(reason: str) -> None:
            self.ended.append(reason)

        async def emit(payload: dict[str, Any]) -> None:
            self.events.append(payload)

        self.dog = TimedSilenceWatchdog(
            speak,
            end,
            lambda: self.language,
            lambda: self.status,  # type: ignore[arg-type, return-value]
            self.clock,
            session_id=session_id,
            emit=emit,
            field_label=lambda: self.label,
            autorun=False,
        )

    async def run_to(self, seconds: float) -> None:
        self.clock.at(seconds)
        await self.dog.poll()

    def kinds(self) -> list[str]:
        return [kind for _, kind in self.spoken]


def _filled_session() -> tuple[str, int]:
    """A session with every required field confirmed and review prepared."""
    session_id = create_session()["session_id"]
    start_application(
        session_id,
        turn_id="start",
        idempotency_key="start",
        expected_revision=0,
        consent=True,
    )
    samples = {
        "pin": "560068",
        "date": "2001-06-08",
        "phone": "9876543210",
        "state": "Karnataka",
        "month_year": "2020-03",
    }
    updates = [
        {
            "field_id": f.field_id,
            "value": f.options[0] if f.options else samples.get(f.kind, "X"),
        }
        for f in domain.FIELDS
        if f.required and not f.manual_only
    ]
    engine.propose_updates(
        session_id,
        updates,
        turn_id="x",
        expected_revision=0,
        idempotency_key="fill",
    )
    revision = get_state(session_id)["revision"]
    engine.confirm_candidates(
        session_id,
        list(get_state(session_id)["candidates"]),
        turn_id="z",
        expected_revision=revision,
        idempotency_key="confirm-all",
    )
    engine.skip_field(
        session_id,
        "name.english_surname",
        turn_id="y",
        expected_revision=get_state(session_id)["revision"],
        idempotency_key="skip",
    )
    revision = get_state(session_id)["revision"]
    engine.prepare_review(
        session_id,
        turn_id="r",
        idempotency_key="review",
        expected_revision=revision,
    )
    return session_id, revision


def _approve(session_id: str, revision: int) -> dict[str, Any]:
    return engine.approve_export(
        session_id,
        turn_id="a",
        idempotency_key="approve",
        expected_revision=revision,
        approved=True,
    )


def _event_types(session_id: str) -> list[str]:
    return [e["type"] for e in engine.list_events(session_id)]


def _session(session_id: str) -> Any:
    with connect() as db:
        return engine.session_row(db, session_id)


# 1. Timeline.
def test_nudge_at_6s_then_disconnect_at_12s_then_end() -> None:
    async def scenario() -> None:
        rig = Rig()
        rig.clock.at(0)
        rig.dog.on_bot_idle(None)
        assert rig.dog.state is State.ARMED
        await rig.run_to(5.9)
        assert rig.spoken == []
        await rig.run_to(6)
        assert rig.kinds() == ["silence_nudge"]
        assert rig.dog.state is State.NUDGING
        # The nudge plays for 3 s; that does not move the 12 s deadline.
        rig.clock.at(9)
        rig.dog.on_speech_finished()
        assert rig.dog.state is State.NUDGED
        await rig.run_to(11.9)
        assert rig.kinds() == ["silence_nudge"]
        await rig.run_to(12)
        assert rig.kinds() == ["silence_nudge", "silence_disconnect"]
        assert rig.dog.state is State.DISCONNECTING
        assert rig.ended == []
        rig.clock.at(16)
        rig.dog.on_speech_finished()
        await rig.run_to(16)
        assert rig.ended == ["silence"]
        assert rig.dog.state is State.ENDED

    asyncio.run(scenario())


def test_nudge_emits_one_silence_prompt() -> None:
    async def scenario() -> None:
        rig = Rig()
        rig.dog.on_bot_idle(None)
        await rig.run_to(6)
        assert rig.events == [
            {
                "type": "silence_prompt",
                "count": 1,
                "text": rig.spoken[0][0],
                "form_status": "unfilled",
            }
        ]
        await rig.run_to(7)
        assert len(rig.events) == 1

    asyncio.run(scenario())


# 2. Nudge still playing at the deadline.
def test_disconnect_waits_two_seconds_after_a_late_nudge() -> None:
    async def scenario() -> None:
        rig = Rig()
        rig.dog.on_bot_idle(None)
        await rig.run_to(6)
        await rig.run_to(12.5)  # Still playing: no disconnect yet.
        assert rig.kinds() == ["silence_nudge"]
        rig.clock.at(13)
        rig.dog.on_speech_finished()
        await rig.run_to(14.9)
        assert rig.kinds() == ["silence_nudge"]
        await rig.run_to(15)
        assert rig.kinds() == ["silence_nudge", "silence_disconnect"]

    asyncio.run(scenario())


# 3. Activity after the nudge.
def test_user_activity_after_the_nudge_disarms() -> None:
    async def scenario() -> None:
        rig = Rig()
        rig.dog.on_bot_idle(None)
        await rig.run_to(6)
        rig.clock.at(9)
        rig.dog.on_speech_finished()
        rig.dog.on_user_activity()
        assert rig.dog.state is State.DISARMED
        await rig.run_to(30)
        assert rig.kinds() == ["silence_nudge"]
        assert rig.ended == []

    asyncio.run(scenario())


def test_activity_during_the_nudge_keeps_it_blocked_then_disarms() -> None:
    async def scenario() -> None:
        rig = Rig()
        rig.dog.on_bot_idle(None)
        await rig.run_to(6)
        rig.dog.on_user_activity()
        rig.dog.on_processing_started()
        assert rig.dog.interrupt_policy() == "block"
        rig.clock.at(9)
        rig.dog.on_speech_finished()
        assert rig.dog.interrupt_policy() is None
        assert rig.dog.state is State.DISARMED
        await rig.run_to(30)
        assert rig.kinds() == ["silence_nudge"]

    asyncio.run(scenario())


def test_a_new_answer_starts_a_fresh_clock() -> None:
    async def scenario() -> None:
        rig = Rig()
        rig.dog.on_bot_idle(None)
        await rig.run_to(5)
        rig.dog.on_processing_started()
        rig.clock.at(8)
        rig.dog.on_bot_idle(None)  # Next answer finished at t=8.
        await rig.run_to(13.9)
        assert rig.spoken == []
        await rig.run_to(14)
        assert rig.kinds() == ["silence_nudge"]

    asyncio.run(scenario())


# 4. Muting does not pause the timer.
def test_muted_user_is_still_nudged_and_disconnected() -> None:
    async def scenario() -> None:
        rig = Rig()
        rig.clock.at(0)
        rig.dog.on_mute(True)
        rig.dog.on_bot_idle(None)
        assert rig.dog.state is State.ARMED
        await rig.run_to(6)
        assert rig.kinds() == ["silence_nudge"]
        rig.clock.at(8)
        rig.dog.on_speech_finished()
        assert rig.dog.state is State.NUDGED
        await rig.run_to(12)
        assert rig.kinds() == ["silence_nudge", "silence_disconnect"]

    asyncio.run(scenario())


def test_unmute_while_bot_speaks_waits_for_the_next_idle() -> None:
    async def scenario() -> None:
        rig = Rig()
        rig.dog.on_bot_idle(None)
        rig.dog.on_mute(True)
        rig.dog.on_bot_speaking()
        rig.dog.on_mute(False)
        assert rig.dog.state is State.DISARMED
        rig.dog.on_bot_idle(None)
        assert rig.dog.state is State.ARMED

    asyncio.run(scenario())


def test_muting_while_armed_keeps_the_timer() -> None:
    async def scenario() -> None:
        rig = Rig()
        rig.clock.at(0)
        rig.dog.on_bot_idle(None)
        rig.dog.on_mute(True)
        await rig.run_to(6)
        assert rig.kinds() == ["silence_nudge"]

    asyncio.run(scenario())


class _Spy(NullSilenceWatchdog):

    def __init__(self) -> None:
        self.calls: list[str] = []

    def on_bot_idle(self, awaiting: str | None) -> None:
        self.calls.append("idle")

    def on_speech_finished(self) -> None:
        self.calls.append("finished")

    def on_mute(self, muted: bool) -> None:
        self.calls.append(f"mute:{muted}")

    def on_utterance_rejected(self) -> None:
        self.calls.append("rejected")


def _processor(watchdog: Any) -> tuple[FormConversationProcessor, list[Any]]:
    processor = FormConversationProcessor(
        "lifecycle",
        TurnLatency(),
        None,
        speech_state=SpeechState(pending_timeout_s=0.02),
        gate=NullTurnGate(),
        watchdog=watchdog,
    )
    sent: list[Any] = []

    async def record(
        frame: Any, direction: Any = None, callback: Any = None
    ) -> None:
        sent.append(frame)

    processor.push_frame = record  # type: ignore[method-assign]
    processor.queue_frame = record  # type: ignore[method-assign]
    return processor, sent


def test_processor_arms_only_when_queue_empty_and_not_processing() -> None:
    async def scenario() -> None:
        spy = _Spy()
        processor, _ = _processor(spy)
        stopped = BotStoppedSpeakingFrame()
        down = FrameDirection.DOWNSTREAM
        processor._speech_queue.queue_answer(0, ["Pending."])
        await processor.process_frame(stopped, down)
        assert spy.calls == []  # Speech queue not empty.
        processor._speech_queue.cancel_generation(1)
        processor._agent_task = asyncio.ensure_future(asyncio.sleep(5))
        await processor.process_frame(stopped, down)
        assert spy.calls == []  # A turn is processing.
        processor._agent_task.cancel()
        processor._agent_task = None
        await processor.process_frame(stopped, down)
        assert spy.calls == ["idle"]

    asyncio.run(scenario())


def test_silence_audio_end_reports_finish_without_rearming() -> None:
    async def scenario() -> None:
        spy = _Spy()
        processor, sent = _processor(spy)
        down = FrameDirection.DOWNSTREAM
        await processor._silence_speak("Take your time.", "silence_nudge")
        speak = sent[-1]
        assert isinstance(speak, TTSSpeakFrame)
        await processor.process_frame(speak, down)
        await processor.process_frame(BotStartedSpeakingFrame(), down)
        await processor.process_frame(BotStoppedSpeakingFrame(), down)
        assert spy.calls == ["finished"]

    asyncio.run(scenario())


def test_processor_forwards_mic_muted_and_rejected_speech() -> None:
    async def scenario() -> None:
        spy = _Spy()
        processor, _ = _processor(spy)
        down = FrameDirection.DOWNSTREAM
        await processor.process_frame(
            RTVIClientMessageFrame(
                msg_id="1", type="mic_muted", data={"muted": True}
            ),
            down,
        )
        await processor.process_frame(
            RTVIClientMessageFrame(msg_id="2", type="other", data=None), down
        )
        assert spy.calls == ["mute:True"]

    asyncio.run(scenario())


def test_processor_builds_the_timed_watchdog_by_default() -> None:
    async def scenario() -> None:
        processor = FormConversationProcessor(
            "lifecycle", TurnLatency(), None, gate=NullTurnGate()
        )
        assert isinstance(processor.watchdog, TimedSilenceWatchdog)
        await processor.cleanup()

    asyncio.run(scenario())


def test_silence_end_queues_an_end_frame() -> None:
    async def scenario() -> None:
        processor, sent = _processor(_Spy())
        await processor._silence_end("silence")
        assert isinstance(sent[-1], EndFrame)
        assert sent[-1].reason == "silence"

    asyncio.run(scenario())


# 5. Wording variants.
def test_filled_form_uses_the_filled_lines() -> None:
    async def scenario() -> None:
        rig = Rig(status="filled")
        rig.dog.on_bot_idle(None)
        await rig.run_to(6)
        rig.dog.on_speech_finished()
        await rig.run_to(12)
        nudge, disconnect = (text for text, _ in rig.spoken)
        assert nudge == replies.reply("silence.nudge.filled")
        assert "generate your draft" in nudge and "submit" not in nudge
        assert disconnect == replies.reply("silence.disconnect.filled")
        assert "not submitted" in disconnect

    asyncio.run(scenario())


def test_unfilled_form_uses_the_unfilled_lines_with_the_field_label() -> None:
    async def scenario() -> None:
        rig = Rig(status="unfilled", label="date of birth")
        rig.dog.on_bot_idle(None)
        await rig.run_to(6)
        rig.dog.on_speech_finished()
        await rig.run_to(12)
        nudge, disconnect = (text for text, _ in rig.spoken)
        assert "date of birth" in nudge
        assert disconnect == replies.reply("silence.disconnect.unfilled")

    asyncio.run(scenario())


def test_nudge_without_a_pending_field_and_in_hinglish() -> None:
    async def scenario() -> None:
        rig = Rig(label=None)
        rig.dog.on_bot_idle(None)
        await rig.run_to(6)
        assert "your next answer" in rig.spoken[0][0]
        hinglish = Rig(label="name", language=HINGLISH)
        hinglish.dog.on_bot_idle(None)
        await hinglish.run_to(6)
        assert hinglish.spoken[0][0] == replies.reply(
            "silence.nudge.unfilled", "hinglish", field_label="name"
        )

    asyncio.run(scenario())


def test_form_status_follows_the_saved_session() -> None:
    session_id = create_session()["session_id"]
    assert session_lifecycle.form_status_for(session_id) == "unfilled"
    assert session_lifecycle.pending_field_label(session_id)
    engine.set_awaiting(session_id, "export_approval")
    assert session_lifecycle.form_status_for(session_id) == "filled"
    done, _ = _filled_session()
    assert session_lifecycle.form_status_for(done) == "filled"
    assert session_lifecycle.pending_field_label(done) is None


# 6. Interrupt policy.
def test_interrupt_policy_per_state() -> None:
    async def scenario() -> None:
        rig = Rig()
        assert rig.dog.interrupt_policy() is None
        rig.dog.on_bot_idle(None)
        assert rig.dog.interrupt_policy() is None
        await rig.run_to(6)
        assert rig.dog.interrupt_policy() == "block"
        rig.dog.on_speech_finished()
        assert rig.dog.interrupt_policy() is None
        await rig.run_to(12)
        assert rig.dog.interrupt_policy() == "immediate"
        rig.dog.on_user_activity()
        assert rig.dog.interrupt_policy() is None

    asyncio.run(scenario())


# 7. Speech during the disconnect.
def test_speech_start_during_disconnect_cancels_the_end() -> None:
    async def scenario() -> None:
        session_id = create_session()["session_id"]
        rig = Rig(session_id=session_id)
        mode_before = _session(session_id)["mode"]
        rig.dog.on_bot_idle(None)
        await rig.run_to(6)
        rig.dog.on_speech_finished()
        await rig.run_to(12)
        rig.dog.on_user_activity()
        rig.dog.on_speech_finished()  # The cut audio stops.
        await rig.run_to(30)
        assert rig.dog.state is State.DISARMED
        assert rig.ended == []
        assert [e["type"] for e in rig.events] == ["silence_prompt"]
        row = _session(session_id)
        assert row["mode"] == mode_before != "PAUSED"
        assert row["ended_reason"] is None
        assert "session_ending" not in _event_types(session_id)

    asyncio.run(scenario())


# 8. Disconnect completes.
def test_completed_disconnect_pauses_and_keeps_every_value() -> None:
    async def scenario() -> None:
        session_id, _ = _filled_session()
        # Reopen the form so the session can be paused from FILL.
        engine.set_mode(session_id, "FILL", turn_id="t", reason="test")
        values_before = get_state(session_id)["values"]
        rig = Rig(session_id=session_id, status="filled")
        rig.dog.on_bot_idle(None)
        await rig.run_to(6)
        rig.dog.on_speech_finished()
        await rig.run_to(12)
        rig.dog.on_speech_finished()
        await rig.run_to(12.5)
        row = _session(session_id)
        assert row["mode"] == "PAUSED"
        assert row["paused_from_mode"] == "FILL"
        assert row["ended_reason"] == "silence"
        assert get_state(session_id)["values"] == values_before
        ending = [e for e in rig.events if e["type"] == "session_ending"]
        assert ending[0]["reason"] == "silence"
        assert ending[0]["text"] == replies.reply("silence.disconnect.filled")
        assert "session_ending" in _event_types(session_id)
        assert rig.ended == ["silence"]

    asyncio.run(scenario())


def test_disconnect_does_not_pause_a_completed_session() -> None:
    session_id, revision = _filled_session()
    _approve(session_id, revision)
    session_lifecycle.end_session(session_id, "silence", "bye")
    row = _session(session_id)
    assert row["mode"] == "DRAFT_READY"
    assert row["ended_reason"] == "completed"
    assert "session_ending" in _event_types(session_id)


def test_disconnect_audio_that_never_finishes_ends_after_the_cap() -> None:
    async def scenario() -> None:
        rig = Rig()
        rig.dog.on_bot_idle(None)
        await rig.run_to(6)
        rig.dog.on_speech_finished()
        await rig.run_to(12)
        await rig.run_to(12 + session_lifecycle.PLAYBACK_CAP_S)
        assert rig.ended == ["silence"]

    asyncio.run(scenario())


# 9. Noise after an interrupted disconnect.
def test_rejected_noise_after_an_interrupted_disconnect_rearms() -> None:
    async def scenario() -> None:
        rig = Rig()
        rig.dog.on_bot_idle(None)
        await rig.run_to(6)
        rig.dog.on_speech_finished()
        await rig.run_to(12)
        rig.dog.on_user_activity()
        rig.dog.on_speech_finished()
        rig.dog.on_bot_idle(None)  # Blocked while the speech is unresolved.
        assert rig.dog.state is State.DISARMED
        rig.clock.at(20)
        rig.dog.on_utterance_rejected()
        assert rig.dog.state is State.ARMED
        await rig.run_to(25.9)
        assert rig.kinds() == ["silence_nudge", "silence_disconnect"]
        await rig.run_to(26)
        assert rig.kinds()[-1] == "silence_nudge"

    asyncio.run(scenario())


def test_accepted_turn_after_an_interrupted_disconnect_stays_disarmed() -> None:
    async def scenario() -> None:
        rig = Rig()
        rig.dog.on_bot_idle(None)
        await rig.run_to(6)
        rig.dog.on_speech_finished()
        await rig.run_to(12)
        rig.dog.on_user_activity()
        rig.dog.on_processing_started()
        rig.dog.on_utterance_rejected()
        assert rig.dog.state is State.DISARMED

    asyncio.run(scenario())


# Background task, builder and settings.
def test_background_task_runs_the_timeline_on_a_fake_clock() -> None:
    async def scenario() -> None:
        clock = Clock()
        limit = [106.0]
        spoken: list[tuple[str, str]] = []
        ended: list[str] = []

        async def speak(text: str, kind: str) -> None:
            spoken.append((text, kind))

        async def end(reason: str) -> None:
            ended.append(reason)

        async def sleep(delay: float) -> None:
            # Fake time only moves up to `limit`; later sleeps stay pending.
            if clock.now + delay > limit[0] + 1e-9:
                await asyncio.sleep(3600)
            clock.now += delay
            await asyncio.sleep(0)

        async def settle() -> None:
            for _ in range(30):
                await asyncio.sleep(0)

        dog = TimedSilenceWatchdog(
            speak,
            end,
            lambda: ENGLISH,
            lambda: "unfilled",
            clock,
            sleep=sleep,
        )
        dog.on_bot_idle(None)
        await settle()
        assert [kind for _, kind in spoken] == ["silence_nudge"]
        limit[0] = 112.0
        dog.on_speech_finished()
        await settle()
        assert [kind for _, kind in spoken][-1] == "silence_disconnect"
        assert ended == []
        dog.on_speech_finished()
        await settle()
        assert ended == ["silence"]
        dog.stop()

    asyncio.run(scenario())


def test_build_returns_the_timed_watchdog_with_settings_times() -> None:
    async def noop(*_: Any) -> None:
        return None

    dog = session_lifecycle.build(
        settings, speak=noop, end=noop, session_id="s"
    )
    assert isinstance(dog, TimedSilenceWatchdog)
    assert isinstance(session_lifecycle.build(settings), NullSilenceWatchdog)


def test_silence_settings_defaults_and_validation() -> None:
    assert settings.voice_silence_nudge_s == 6
    assert settings.voice_silence_disconnect_s == 12
    assert not hasattr(settings, "voice_silence_prompt_s")
    assert not hasattr(settings, "voice_silence_max_prompts")
    for nudge, disconnect in ((0, 12), (12, 12), (15, 12), (-1, 5)):
        bad = dataclasses.replace(
            settings,
            voice_silence_nudge_s=nudge,
            voice_silence_disconnect_s=disconnect,
        )
        with pytest.raises(ValueError, match="VOICE_SILENCE_NUDGE_S"):
            session_lifecycle.build(bad)


def test_silence_lines_exist_in_both_languages_and_never_say_submit() -> None:
    for key in (
        "silence.nudge.filled",
        "silence.nudge.unfilled",
        "silence.disconnect.filled",
        "silence.disconnect.unfilled",
        "complete.ready",
        "complete.goodbye",
    ):
        for lang in ("en", "hinglish"):
            assert replies.REPLIES[key][lang]
    assert "submit" not in replies.reply("silence.nudge.filled").casefold()
    assert "submit" not in replies.reply(
        "silence.nudge.filled", "hinglish"
    ).casefold()


# 10. Completion.
def test_complete_session_requires_an_approval() -> None:
    session_id, revision = _filled_session()
    with pytest.raises(engine.FormMitraError) as error:
        session_lifecycle.complete_session(session_id, revision)
    assert error.value.code == "COMPLETION_NOT_READY"
    assert _session(session_id)["completed_at"] is None


def test_approving_the_export_completes_the_draft() -> None:
    session_id, revision = _filled_session()
    response = _approve(session_id, revision)
    row = _session(session_id)
    assert row["mode"] == "DRAFT_READY"
    assert row["completed_at"] and row["ended_reason"] == "completed"
    assert "session_completed" in _event_types(session_id)
    event = next(
        e
        for e in engine.list_events(session_id)
        if e["type"] == "session_completed"
    )
    assert event["payload"]["revision"] == revision
    assert event["payload"]["pdf_url"].endswith("/draft.pdf")
    assert event["payload"]["json_url"].endswith("/draft.json")
    assert response["reply"] == response["assistant_message"]
    assert "not been submitted" in response["reply"]
    assert "submit the application there" in response["reply"]
    assert response["ui_events"][0]["type"] == "session_completed"
    state = get_state(session_id)
    assert state["completed_at"] == row["completed_at"]
    assert state["ended_reason"] == "completed"


def test_complete_ready_reply_is_localized() -> None:
    session_id, revision = _filled_session()
    with connect() as db:
        db.execute(
            "UPDATE sessions SET response_language='hi-IN' WHERE id=?",
            (session_id,),
        )
    response = _approve(session_id, revision)
    assert response["reply"] == replies.reply("complete.ready", "hinglish")


# 11. Edit after completion.
def test_edit_after_completion_clears_completion_and_stales_documents() -> None:
    session_id, revision = _filled_session()
    _approve(session_id, revision)
    result = engine.propose_updates(
        session_id,
        [{"field_id": "residence.pin", "value": "560001"}],
        turn_id="edit",
        expected_revision=revision,
        idempotency_key="edit",
    )
    assert result["ok"]
    engine.confirm_candidates(
        session_id,
        ["residence.pin"],
        turn_id="edit-confirm",
        expected_revision=get_state(session_id)["revision"],
        idempotency_key="edit-confirm",
    )
    row = _session(session_id)
    assert row["completed_at"] is None
    assert row["ended_reason"] is None
    assert row["mode"] == "FILL"
    state = get_state(session_id)
    assert state["completed_at"] is None
    assert all(doc["stale"] for doc in state["documents"])


# Voice: completion announcement and auto end.
def test_voice_swaps_in_the_completion_reply_once() -> None:
    processor, _ = _processor(_Spy())
    result = {
        "reply": "LLM text that might say submit.",
        "revision": 4,
        "state": {"completed_at": "2026-11-29 10:00:00"},
        "ui_events": [],
    }
    updated, event = processor._apply_completion(result)
    assert updated["reply"] == replies.reply("complete.ready")
    assert event is not None and event["type"] == "session_completed"
    assert event["pdf_url"] == "/api/sessions/lifecycle/draft.pdf"
    again, no_event = processor._apply_completion(result)
    assert again is result and no_event is None
    reopened = {**result, "state": {"completed_at": None}}
    assert processor._apply_completion(reopened) == (reopened, None)
    assert processor._completed is False


def test_voice_completion_keeps_an_existing_completed_event() -> None:
    processor, _ = _processor(_Spy())
    result = {
        "reply": "x",
        "state": {"completed_at": "now"},
        "ui_events": [{"type": "session_completed"}],
    }
    updated, event = processor._apply_completion(result)
    assert event is None
    assert updated["reply"] == replies.reply("complete.ready")


def test_goodbye_ends_the_call_only_after_it_has_played(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        session_id, revision = _filled_session()
        _approve(session_id, revision)
        monkeypatch.setattr(
            voice,
            "settings",
            dataclasses.replace(settings, voice_end_after_complete_s=0.01),
        )
        processor, sent = _processor(_Spy())
        processor._session_id = session_id
        processor._completed = True
        down = FrameDirection.DOWNSTREAM
        await processor.process_frame(BotStoppedSpeakingFrame(), down)
        task = processor._auto_end_task
        assert task is not None
        await asyncio.sleep(0.2)
        spoken = " ".join(
            f.text for f in sent if isinstance(f, TTSSpeakFrame)
        )
        assert spoken == replies.reply("complete.goodbye")
        assert not any(isinstance(f, EndFrame) for f in sent)
        assert not task.done()  # Still waiting for the goodbye to play.
        sentences = [f for f in sent if isinstance(f, TTSSpeakFrame)]
        assert len(sentences) == 2
        # A stop after the first sentence must not end the call.
        await processor.process_frame(sentences[0], down)
        await processor.process_frame(BotStoppedSpeakingFrame(), down)
        await asyncio.sleep(0.05)
        assert not task.done()
        assert not any(isinstance(f, EndFrame) for f in sent)
        await processor.process_frame(sentences[1], down)
        await processor.process_frame(BotStoppedSpeakingFrame(), down)
        await asyncio.wait_for(task, 2)
        assert isinstance(sent[-1], EndFrame) and sent[-1].reason == "completed"
        row = _session(session_id)
        assert row["ended_reason"] == "completed"
        assert row["mode"] == "DRAFT_READY"

    asyncio.run(scenario())


def test_goodbye_ends_after_the_playback_cap_if_audio_never_stops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        session_id, revision = _filled_session()
        _approve(session_id, revision)
        monkeypatch.setattr(voice, "GOODBYE_PLAYBACK_CAP_S", 0.05)
        monkeypatch.setattr(
            voice,
            "settings",
            dataclasses.replace(settings, voice_end_after_complete_s=0.01),
        )
        processor, sent = _processor(_Spy())
        processor._session_id = session_id
        processor._completed = True
        await processor.process_frame(
            BotStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM
        )
        assert processor._auto_end_task is not None
        await asyncio.wait_for(processor._auto_end_task, 2)
        assert isinstance(sent[-1], EndFrame)

    asyncio.run(scenario())


def test_user_speech_cancels_the_goodbye(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        from pipecat.frames.frames import UserStartedSpeakingFrame

        monkeypatch.setattr(
            voice,
            "settings",
            dataclasses.replace(settings, voice_end_after_complete_s=0.05),
        )
        processor, sent = _processor(_Spy())
        processor._completed = True
        down = FrameDirection.DOWNSTREAM
        await processor.process_frame(BotStoppedSpeakingFrame(), down)
        task = processor._auto_end_task
        await processor.process_frame(UserStartedSpeakingFrame(), down)
        await asyncio.sleep(0.1)
        assert task is not None and task.cancelled()
        assert not any(isinstance(f, EndFrame) for f in sent)

    asyncio.run(scenario())


# 3 (API). Explicit end.
def test_end_endpoint_pauses_and_emits_session_ending() -> None:
    session_id = create_session()["session_id"]
    start_application(
        session_id,
        turn_id="start",
        idempotency_key="start",
        expected_revision=0,
        consent=True,
    )
    with TestClient(app) as client:
        response = client.post(
            f"/api/sessions/{session_id}/end", json={"reason": "user_ended"}
        )
        assert response.status_code == 200
        body = response.json()
        assert body["mode"] == "PAUSED"
        assert body["ended_reason"] == "user_ended"
        assert body["ui_events"][0]["reason"] == "user_ended"
        assert body["ui_events"][0]["type"] == "session_ending"
        bad = client.post(
            f"/api/sessions/{session_id}/end", json={"reason": "x"}
        )
        assert bad.status_code == 422
        missing = client.post("/api/sessions/nope/end", json={})
        assert missing.status_code == 404
    assert _session(session_id)["paused_from_mode"] == "FILL"
    assert "session_ending" in _event_types(session_id)


def test_end_endpoint_keeps_a_completed_session_ready() -> None:
    session_id, revision = _filled_session()
    _approve(session_id, revision)
    with TestClient(app) as client:
        response = client.post(
            f"/api/sessions/{session_id}/end", json={"reason": "user_ended"}
        )
    assert response.status_code == 200
    assert response.json()["mode"] == "DRAFT_READY"
    assert response.json()["ended_reason"] == "completed"
    assert response.json()["ui_events"] == []


# Review fixes.
def test_speech_during_the_teardown_write_takes_the_ending_back() -> None:
    async def scenario() -> None:
        session_id, _ = _filled_session()
        engine.set_mode(session_id, "FILL", turn_id="t", reason="test")
        rig = Rig(session_id=session_id)
        rig.dog.on_bot_idle(None)
        await rig.run_to(6)
        rig.dog.on_speech_finished()
        await rig.run_to(12)
        rig.dog.on_speech_finished()
        real = session_lifecycle.end_session

        def interrupted_write(*args: Any) -> Any:
            result = real(*args)
            rig.dog.on_user_activity()  # The user speaks during the write.
            return result

        session_lifecycle.end_session = interrupted_write  # type: ignore
        try:
            await rig.run_to(12.5)
        finally:
            session_lifecycle.end_session = real  # type: ignore
        assert rig.ended == []
        assert rig.dog.state is State.DISARMED
        assert [e["type"] for e in rig.events] == ["silence_prompt"]
        row = _session(session_id)
        assert row["mode"] == "FILL"
        assert row["ended_reason"] is None
        assert "session_ending" not in _event_types(session_id)

    asyncio.run(scenario())


def test_only_one_nudge_per_quiet_period() -> None:
    async def scenario() -> None:
        rig = Rig()
        rig.dog.on_bot_idle(None)
        await rig.run_to(6)
        rig.clock.at(9)
        rig.dog.on_speech_finished()
        rig.clock.at(10)
        rig.dog.on_bot_idle(None)  # Must not restart the clock.
        await rig.run_to(12)
        assert rig.kinds() == ["silence_nudge", "silence_disconnect"]
        # A fresh quiet period after the user spoke gets a new nudge.
        rig2 = Rig()
        rig2.dog.on_bot_idle(None)
        await rig2.run_to(6)
        rig2.dog.on_speech_finished()
        rig2.dog.on_user_activity()
        rig2.dog.on_processing_started()
        rig2.clock.at(10)
        rig2.dog.on_bot_idle(None)
        await rig2.run_to(16)
        assert rig2.kinds() == ["silence_nudge", "silence_nudge"]

    asyncio.run(scenario())


def test_stop_during_the_teardown_write_keeps_the_ending() -> None:
    async def scenario() -> None:
        session_id, _ = _filled_session()
        engine.set_mode(session_id, "FILL", turn_id="t", reason="test")
        rig = Rig(session_id=session_id)
        rig.dog.on_bot_idle(None)
        await rig.run_to(6)
        rig.dog.on_speech_finished()
        await rig.run_to(12)
        rig.dog.on_speech_finished()
        real = session_lifecycle.end_session

        def stopped_write(*args: Any) -> Any:
            result = real(*args)
            rig.dog.stop()  # The client disconnects during the write.
            return result

        session_lifecycle.end_session = stopped_write  # type: ignore
        try:
            await rig.run_to(12.5)
        finally:
            session_lifecycle.end_session = real  # type: ignore
        row = _session(session_id)
        assert row["mode"] == "PAUSED"
        assert row["ended_reason"] == "silence"
        assert "session_ending" in _event_types(session_id)
        assert rig.ended == []
        assert [e["type"] for e in rig.events] == ["silence_prompt"]

    asyncio.run(scenario())
