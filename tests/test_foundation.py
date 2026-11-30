"""Tests for the stream 00 foundation seams."""

from __future__ import annotations

import asyncio
import dataclasses
from typing import Any

import pytest
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    InterimTranscriptionFrame,
    OutputTransportMessageUrgentFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
)
from pipecat.processors.frame_processor import FrameDirection

from backend.app import agent, domain, engine, language, replies
from backend.app import session_lifecycle, turn_control, validators, voice
from backend.app.activity import Op
from backend.app.config import settings
from backend.app.database import connect, initialize_database
from backend.app.engine import create_session, get_state, start_application
from backend.app.filler import SpeechState
from backend.app.filler_clips import subject_for_op
from backend.app.voice import FormConversationProcessor, TurnLatency
from backend.app.voice_hooks import (
    GateDecision,
    NullLanguagePolicy,
    NullSilenceWatchdog,
    NullTurnGate,
    TurnLanguage,
)


@pytest.fixture(autouse=True)
def _database() -> None:
    initialize_database()


def _configured(**overrides: Any) -> Any:
    """Settings with a Sarvam LLM configured, independent of the env."""
    values = {"llm_provider": "sarvam", "sarvam_api_key": "key"}
    return dataclasses.replace(settings, **{**values, **overrides})


def _unconfigured() -> Any:
    return dataclasses.replace(
        settings,
        llm_provider="sarvam",
        sarvam_api_key="",
        llm_api_key="",
        openai_api_key="",
    )


def _filling_session() -> str:
    session_id = create_session()["session_id"]
    start_application(
        session_id,
        turn_id="start",
        idempotency_key="start",
        expected_revision=0,
        consent=True,
    )
    return session_id


def _send(session_id: str, key: str, message: str) -> dict[str, Any]:
    return engine.process_message(
        session_id,
        message=message,
        turn_id=key,
        idempotency_key=key,
        expected_revision=get_state(session_id)["revision"],
    )


def test_process_message_falls_back_when_agent_handle_turn_is_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(agent, "handle_turn", None)
    monkeypatch.setattr(engine, "settings", _configured())
    session_id = _filling_session()
    result = _send(session_id, "fallback", "residence.tehsil=Karnataka")
    assert result["agent_mode"] == "deterministic_form_engine"
    assert result["changes"][0]["field_id"] == "residence.tehsil"


def test_process_message_dispatches_to_agent_when_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[Any] = []

    def fake_handle_turn(ctx: Any) -> dict[str, Any]:
        seen.append(ctx)
        return {"ok": True, "reply": "from agent"}

    monkeypatch.setattr(engine, "settings", _configured())
    monkeypatch.setattr(agent, "handle_turn", fake_handle_turn)
    result = _send(_filling_session(), "agent-turn", "hello")
    assert result["reply"] == "from agent"
    assert result["ui_events"] == []
    assert seen[0].turn_id == "agent-turn"
    assert seen[0].overlap_suspected is False


def test_agent_not_used_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(ctx: Any) -> dict[str, Any]:
        raise AssertionError("agent must not run")

    disabled = _configured(form_agent_enabled=False)
    monkeypatch.setattr(engine, "settings", disabled)
    monkeypatch.setattr(agent, "handle_turn", fail)
    result = _send(_filling_session(), "disabled", "residence.tehsil=Goa")
    assert result["changes"]


def test_responses_include_ui_events() -> None:
    session_id = _filling_session()
    first = _send(session_id, "ui-1", "residence.tehsil=Karnataka")
    assert first["ui_events"] == []
    cached = engine.process_message(
        session_id,
        message="residence.tehsil=Karnataka",
        turn_id="ui-1",
        idempotency_key="ui-1",
        expected_revision=0,
    )
    assert cached["ui_events"] == []


def test_database_migration_is_idempotent() -> None:
    initialize_database()
    initialize_database()
    with connect() as db:
        columns = {
            row["name"] for row in db.execute("PRAGMA table_info(sessions)")
        }
        candidate_columns = {
            row["name"]
            for row in db.execute("PRAGMA table_info(field_candidates)")
        }
    assert {
        "response_language",
        "language_locked",
        "awaiting",
        "pending_clarification_json",
        "suspended_json",
        "paused_from_mode",
        "completed_at",
        "ended_reason",
    } <= columns
    assert {
        "session_id",
        "field_id",
        "value_json",
        "status",
        "source_turn_id",
        "created_revision",
        "ambiguity_json",
        "created_at",
    } == candidate_columns


def test_ensure_columns_adds_only_missing() -> None:
    from backend.app.database import _ensure_columns

    with connect() as db:
        db.execute("CREATE TEMP TABLE t (a TEXT)")
        _ensure_columns(db, "t", {"a": "TEXT", "b": "INTEGER DEFAULT 0"})
        _ensure_columns(db, "t", {"a": "TEXT", "b": "INTEGER DEFAULT 0"})
        names = [row["name"] for row in db.execute("PRAGMA table_info(t)")]
    assert names == ["a", "b"]


def test_reply_falls_back_to_english(monkeypatch: pytest.MonkeyPatch) -> None:
    assert replies.reply("ask_for_review", "hi") == "Please ask for a review."
    assert replies.reply("saved", "hi-IN", labels="Name") == "Saved Name."
    monkeypatch.setitem(
        replies.REPLIES["ask_for_review"], "hi", "Kripya review maangiye."
    )
    assert replies.reply("ask_for_review", "hi-IN") == "Kripya review maangiye."
    assert replies.reply("ask_for_review", "ta") == "Please ask for a review."
    assert voice.WELCOME_MESSAGE == replies.reply("welcome")


def test_moved_symbols_are_reexported() -> None:
    assert domain.normalize_value("residence.pin", "560 068") == "560068"
    assert domain.validate_values is validators.validate_values
    assert engine._next_field({}) == "constituency.state_ut"
    assert validators.next_field({}) == "constituency.state_ut"
    assert engine._extract_updates("pin 560068", None)[0]["value"] == "560068"
    assert engine._parse_iso_date("born 2001-06-08") == "2001-06-08"


def test_field_attributes() -> None:
    fields = domain.FIELD_MAP
    assert fields["dob.date"].kind == "date"
    assert fields["residence.pin"].kind == "pin"
    assert fields["contact.phone"].kind == "phone"
    assert fields["contact.email"].kind == "email"
    assert fields["gender.official_choice"].kind == "enum"
    assert fields["aadhaar.choice"].kind == "manual"
    assert fields["name.english_surname"].kind == "name"
    assert fields["residence.house"].kind == "text"
    low = {f.field_id for f in domain.FIELDS if f.risk == "low"}
    assert {
        "contact.email",
        "photo.availability",
        "residence.post_office",
        "residence.tehsil",
    } <= low
    assert all(f.group for f in domain.FIELDS)


def test_propose_updates_holds_high_risk_values() -> None:
    session_id = _filling_session()
    result = engine.propose_updates(
        session_id,
        [
            {"field_id": "constituency.state_ut", "value": "Karnataka"},
            {"field_id": "residence.tehsil", "value": "Anekal"},
            {"field_id": "residence.pin", "value": "12"},
        ],
        turn_id="p1",
        expected_revision=0,
        idempotency_key="p1",
    )
    assert result["ok"] and result["code"] == "FIELD_REQUIRES_CONFIRMATION"
    assert result["revision"] == 1
    assert [c["field_id"] for c in result["committed"]] == ["residence.tehsil"]
    assert result["needs_confirmation"][0]["field_id"] == (
        "constituency.state_ut"
    )
    assert result["invalid"][0]["field_id"] == "residence.pin"
    assert result["next_action"] == "confirm"
    # Only the low-risk value was saved; the high-risk one is a candidate.
    assert get_state(session_id)["values"] == {"residence.tehsil": "Anekal"}
    assert get_state(session_id)["awaiting"] == "confirm:constituency.state_ut"
    stale = engine.propose_updates(
        session_id,
        [],
        turn_id="p2",
        expected_revision=7,
        idempotency_key="p2",
    )
    assert not stale["ok"] and stale["code"] == "STALE_REVISION"


def test_skip_field_only_for_optional_fields() -> None:
    session_id = _filling_session()
    refused = engine.skip_field(
        session_id,
        "residence.house",
        turn_id="s1",
        expected_revision=0,
        idempotency_key="s1",
    )
    assert not refused["ok"] and refused["code"] == "FIELD_REQUIRED"
    done = engine.skip_field(
        session_id,
        "name.english_surname",
        turn_id="s2",
        expected_revision=0,
        idempotency_key="s2",
    )
    assert done["ok"]
    assert done["committed"][0]["status"] == "not_applicable"
    fields = get_state(session_id)["fields"]
    assert fields["name.english_surname"]["status"] == "not_applicable"


def test_candidate_stubs_return_valid_results() -> None:
    session_id = _filling_session()
    keys = {
        "turn_id": "c1",
        "expected_revision": 0,
        "idempotency_key": "c1",
    }
    confirmed = engine.confirm_candidates(session_id, ["dob.date"], **keys)
    assert confirmed["ok"] and confirmed["code"] == "NO_CANDIDATES"
    rejected = engine.reject_candidates(session_id, ["dob.date"], turn_id="c2")
    assert rejected["ok"]
    ambiguity = {
        "field_id": "dob.date",
        "kind": "missing_part",
        "heard": {"day": 8, "month": 6},
        "options": [],
    }
    clarified = engine.clarify_pending(session_id, ambiguity, turn_id="c3")
    assert clarified["next_action"] == "clarify"
    assert clarified["clarifications"] == [ambiguity]
    assert "dob.date" not in get_state(session_id)["values"]


def test_candidates_are_confirmed_from_table() -> None:
    session_id = _filling_session()
    with connect() as db:
        db.execute(
            "INSERT INTO field_candidates(session_id,field_id,value_json,"
            "status,source_turn_id,created_revision) VALUES(?,?,?,?,?,?)",
            (session_id, "residence.pin", '"560068"', "requires_confirmation", "t", 0),
        )
    assert "residence.pin" in get_state(session_id)["candidates"]
    result = engine.confirm_candidates(
        session_id,
        ["residence.pin"],
        turn_id="c4",
        expected_revision=0,
        idempotency_key="c4",
    )
    assert result["code"] == "COMMITTED"
    assert result["ui_events"][0]["type"] == "candidate_cleared"
    state = get_state(session_id)
    assert state["values"]["residence.pin"] == "560068"
    assert state["candidates"] == {}


def test_missing_requirements_awaiting_and_mode() -> None:
    session_id = _filling_session()
    missing = engine.get_missing_requirements(session_id)
    assert "residence.house" in missing["required_missing"]
    assert "name.english_surname" in missing["optional_missing"]
    assert "aadhaar.choice" in missing["manual_actions"]
    engine.set_awaiting(session_id, "field:residence.house")
    assert get_state(session_id)["awaiting"] == "field:residence.house"
    paused = engine.set_mode(session_id, "PAUSED", turn_id="m1", reason="user")
    assert paused["ui_events"][0]["previous_mode"] == "FILL"
    assert get_state(session_id)["mode"] == "PAUSED"
    bad = engine.set_mode(session_id, "REVIEW", turn_id="m2", reason="x")
    assert not bad["ok"]
    resumed = engine.set_mode(session_id, "FILL", turn_id="m3", reason="user")
    assert resumed["ok"] and get_state(session_id)["mode"] == "FILL"
    unknown = engine.set_mode(session_id, "NOPE", turn_id="m4", reason="")
    assert not unknown["ok"]


def test_settings_defaults_and_form_tool_op() -> None:
    assert settings.form_agent_enabled is True
    assert settings.form_agent_max_tool_steps == 6
    assert settings.voice_input_lock == "processing"
    assert settings.voice_reconnect_base_ms == 500
    assert settings.llm_prewarm_on_partial is True
    assert subject_for_op(Op.FORM_TOOL) == "form_record"
    assert subject_for_op(Op.RAG) == "policy_docs"
    assert subject_for_op(Op.GENERIC) is None


def test_null_hooks_and_stubs() -> None:
    assert isinstance(language.build(settings), language.TurnLanguagePolicy)
    gate = turn_control.build(settings)
    assert isinstance(gate, turn_control.LockingTurnGate)
    assert isinstance(session_lifecycle.build(settings), NullSilenceWatchdog)
    policy = NullLanguagePolicy()
    assert policy.on_final("mujhe batao", None).tts == "hi-IN"
    assert policy.on_final("hello", None).response == "en-IN"
    assert policy.current().response == "en-IN"
    gate = NullTurnGate()
    assert gate.allow_interrupt(bot_speaking=True, processing=True)
    assert gate.classify_final(
        "x", bot_speaking=True, processing=True, awaiting=None
    ) == GateDecision(True, "ok")
    assert turn_control.is_explicit_export_approval("Yes, generate the draft")
    assert not turn_control.is_explicit_export_approval("yes")
    assert turn_control.detect_overlap("text", "field:x") is False


class _Recorder:
    """Records every hook call; implements all three collaborators."""

    def __init__(self, accept: bool = True) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.accept = accept

    def on_final(self, text: str, stt_language: Any) -> TurnLanguage:
        self.calls.append(("on_final", text))
        return TurnLanguage("en-IN", "english", "hi-IN", "stt")

    def current(self) -> TurnLanguage:
        return TurnLanguage("en-IN", "english", "hi-IN", "sticky")

    def allow_interrupt(self, *, bot_speaking: bool, processing: bool) -> bool:
        self.calls.append(("allow_interrupt", (bot_speaking, processing)))
        return self.accept

    def classify_final(
        self,
        text: str,
        *,
        bot_speaking: bool,
        processing: bool,
        awaiting: str | None,
    ) -> GateDecision:
        self.calls.append(("classify_final", text))
        return GateDecision(self.accept, "ok" if self.accept else "noise")

    def on_processing_started(self, *args: Any) -> None:
        self.calls.append(("on_processing_started", args))

    def on_answer_audio_started(self, turn_id: str) -> None:
        self.calls.append(("on_answer_audio_started", turn_id))

    def on_user_activity(self) -> None:
        self.calls.append(("on_user_activity", None))

    def on_bot_idle(self, awaiting: str | None) -> None:
        self.calls.append(("on_bot_idle", awaiting))

    def on_mute(self, muted: bool) -> None:
        self.calls.append(("on_mute", muted))

    def on_speech_finished(self) -> None:
        self.calls.append(("on_speech_finished", None))

    def on_utterance_rejected(self) -> None:
        self.calls.append(("on_utterance_rejected", None))

    def stop(self) -> None:
        self.calls.append(("stop", None))

    def names(self) -> list[str]:
        return [name for name, _ in self.calls]


def _processor(
    recorder: _Recorder, session_id: str
) -> tuple[FormConversationProcessor, list[Any]]:
    processor = FormConversationProcessor(
        session_id,
        TurnLatency(),
        None,
        filler_mode="legacy",
        speech_state=SpeechState(pending_timeout_s=0.02),
        language=recorder,
        gate=recorder,
        watchdog=recorder,
    )
    sent: list[Any] = []

    async def record(frame: Any, direction: Any = None) -> None:
        sent.append(frame)

    async def enqueue(
        frame: Any, direction: Any = FrameDirection.DOWNSTREAM
    ) -> None:
        await processor.process_frame(frame, direction)

    processor.push_frame = record  # type: ignore[method-assign]
    processor.queue_frame = enqueue  # type: ignore[method-assign]
    processor.create_task = (  # type: ignore[method-assign]
        lambda coroutine, name=None: asyncio.get_running_loop().create_task(
            coroutine
        )
    )
    return processor, sent


def _final(text: str) -> TranscriptionFrame:
    return TranscriptionFrame(text, "user", "now", finalized=True)


def test_null_hooks_invoked_at_each_frame_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prewarmed: list[bool] = []
    monkeypatch.setattr(voice.llm, "prewarm", lambda: prewarmed.append(True))
    session_id = _filling_session()
    recorder = _Recorder()

    async def scenario() -> list[Any]:
        processor, sent = _processor(recorder, session_id)
        await processor.process_frame(
            InterimTranscriptionFrame("hel", "user", "now"),
            FrameDirection.DOWNSTREAM,
        )
        await asyncio.sleep(0.05)
        await processor.process_frame(
            UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM
        )
        await processor.process_frame(
            _final("constituency.state_ut=Karnataka"), FrameDirection.DOWNSTREAM
        )
        await processor._agent_task
        await processor.process_frame(
            BotStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM
        )
        await processor.cleanup()
        return sent

    asyncio.run(scenario())
    assert prewarmed == [True]
    names = recorder.names()
    assert names.index("on_user_activity") < names.index("allow_interrupt")
    assert names.index("on_final") < names.index("classify_final")
    assert names.index("classify_final") < names.index("on_processing_started")
    assert names.count("on_processing_started") == 2  # gate and watchdog
    assert "on_answer_audio_started" in names
    assert names.index("on_bot_idle") > names.index("on_answer_audio_started")
    assert names[-1] == "stop"


def test_gate_can_veto_interrupt_and_reject_final() -> None:
    session_id = _filling_session()
    recorder = _Recorder(accept=False)

    async def scenario() -> tuple[FormConversationProcessor, list[Any]]:
        processor, sent = _processor(recorder, session_id)
        generation = processor._active_generation
        await processor.process_frame(
            UserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM
        )
        assert processor._active_generation == generation
        await processor.process_frame(
            _final("call 9876543210 now"), FrameDirection.DOWNSTREAM
        )
        return processor, sent

    processor, sent = asyncio.run(scenario())
    ignored = [
        frame.message
        for frame in sent
        if isinstance(frame, OutputTransportMessageUrgentFrame)
        and frame.message["type"] == "utterance_ignored"
    ]
    assert ignored == [
        {
            "type": "utterance_ignored",
            "reason": "noise",
            "text_preview": "call  now",
        }
    ]
    assert processor._agent_task is None
    assert "on_processing_started" not in recorder.names()
    assert get_state(session_id)["values"] == {}


def test_agent_skipped_when_llm_not_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(ctx: Any) -> dict[str, Any]:
        raise AssertionError("agent must not run")

    monkeypatch.setattr(engine, "settings", _unconfigured())
    monkeypatch.setattr(agent, "handle_turn", fail)
    result = _send(_filling_session(), "unconfigured", "constituency.state_ut=Goa")
    assert result["agent_mode"] == "deterministic_form_engine"


def test_overlap_is_computed_from_awaiting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, Any]] = []
    seen: list[Any] = []

    def fake_detect(text: str, awaiting: str | None) -> bool:
        calls.append((text, awaiting))
        return True

    def fake_handle_turn(ctx: Any) -> dict[str, Any]:
        seen.append(ctx)
        return {"ok": True}

    session_id = _filling_session()
    engine.set_awaiting(session_id, "field:residence.house")
    monkeypatch.setattr(engine, "settings", _configured())
    monkeypatch.setattr(engine, "detect_overlap", fake_detect)
    monkeypatch.setattr(agent, "handle_turn", fake_handle_turn)
    _send(session_id, "overlap", "hello")
    assert calls == [("hello", "field:residence.house")]
    assert seen[0].overlap_suspected is True


def test_language_reaches_process_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_process_message(session_id: str, **kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {
            "reply": "ok",
            "revision": 0,
            "changes": [],
            "state": {"active_field": None},
            "source": None,
        }

    monkeypatch.setattr(voice, "process_message", fake_process_message)
    monkeypatch.setattr(voice, "get_state", lambda _id: {"revision": 0})
    recorder = _Recorder()

    async def scenario() -> None:
        processor, _ = _processor(recorder, "any")
        await processor._handle_final_transcript("hello")
        await processor._agent_task

    asyncio.run(scenario())
    assert captured["language"] == TurnLanguage(
        "en-IN", "english", "hi-IN", "stt"
    )


def test_gate_notified_when_error_speech_is_queued(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing(session_id: str, **kwargs: Any) -> dict[str, Any]:
        raise engine.FormMitraError("BOOM", "Something failed.")

    monkeypatch.setattr(voice, "process_message", failing)
    monkeypatch.setattr(voice, "get_state", lambda _id: {"revision": 0})
    recorder = _Recorder()

    async def scenario() -> None:
        processor, _ = _processor(recorder, "any")
        await processor._handle_final_transcript("hello")
        await processor._agent_task

    asyncio.run(scenario())
    assert "on_answer_audio_started" in recorder.names()


def test_turn_and_tool_with_same_key_do_not_collide() -> None:
    session_id = _filling_session()
    turn = _send(session_id, "shared", "constituency.state_ut=Karnataka")
    assert turn["code"] == "TURN_PROCESSED"
    tool = engine.propose_updates(
        session_id,
        [{"field_id": "residence.post_office", "value": "12"}],
        turn_id="shared",
        expected_revision=get_state(session_id)["revision"],
        idempotency_key="shared",
    )
    assert tool["code"] == "COMMITTED"
    replay = engine.propose_updates(
        session_id,
        [],
        turn_id="shared",
        expected_revision=0,
        idempotency_key="shared",
    )
    assert replay["code"] == "COMMITTED"


def test_not_applicable_exports_sanely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    from pathlib import Path

    session_id = _filling_session()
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
    pending = list(get_state(session_id)["candidates"])
    confirmed = engine.confirm_candidates(
        session_id,
        pending,
        turn_id="z",
        expected_revision=revision,
        idempotency_key="confirm-all",
    )
    assert confirmed["code"] == "COMMITTED"
    skipped = engine.skip_field(
        session_id,
        "name.english_surname",
        turn_id="y",
        expected_revision=get_state(session_id)["revision"],
        idempotency_key="skip",
    )
    assert skipped["ok"]
    revision = get_state(session_id)["revision"]
    engine.prepare_review(
        session_id,
        turn_id="r",
        idempotency_key="review",
        expected_revision=revision,
    )
    approved = engine.approve_export(
        session_id,
        turn_id="a",
        idempotency_key="approve",
        expected_revision=revision,
        approved=True,
    )
    assert [e["type"] for e in approved["ui_events"]] == ["session_completed"]
    from pypdf import PdfReader

    pdf = PdfReader(engine.document_path(session_id, "pdf"))
    assert all("None" not in (page.extract_text() or "") for page in pdf.pages)
    exported = json.loads(
        Path(engine.document_path(session_id, "json")).read_text("utf-8")
    )
    assert exported["values"]["name.english_surname"] is None
    engine.delete_session(session_id)


def test_resume_from_pause_without_stored_mode() -> None:
    session_id = _filling_session()
    with connect() as db:
        db.execute(
            "UPDATE sessions SET mode='PAUSED',paused_from_mode=NULL "
            "WHERE id=?",
            (session_id,),
        )
    assert engine.set_mode(session_id, "REVIEW", turn_id="m", reason="r")["ok"]


def test_skip_unknown_field_code() -> None:
    session_id = _filling_session()
    result = engine.skip_field(
        session_id,
        "nope.field",
        turn_id="u",
        expected_revision=0,
        idempotency_key="u",
    )
    assert result["code"] == "UNKNOWN_FIELD"
    assert "Unknown field: nope.field" in result["message"]
