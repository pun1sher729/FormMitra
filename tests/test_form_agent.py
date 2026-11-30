"""Tests for the tool-calling form-filling agent (stream 01)."""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk

from backend.app import agent
from backend.app import config
from backend.app import domain
from backend.app import engine
from backend.app import rag_agent
from backend.app.agent import controller
from backend.app.agent import prompt
from backend.app.agent import tools
from backend.app.contracts import TurnContext
from backend.app.database import connect
from backend.app.database import initialize_database
from backend.app.engine import FormMitraError
from backend.app.voice_hooks import TurnLanguage


class _ScriptedModel(GenericFakeChatModel):
    """A fake chat model that replays scripted messages and accepts tools."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> _ScriptedModel:
        return self


class _StreamingModel(_ScriptedModel):
    """Streams each scripted message word by word, tool calls last."""

    def _stream(
        self, messages: Any, stop: Any = None, run_manager: Any = None, **_: Any
    ) -> Iterator[ChatGenerationChunk]:
        message = next(self.messages)
        words = message.content.split(" ") if message.content else []
        chunks = [
            AIMessageChunk(content=word if i == 0 else f" {word}")
            for i, word in enumerate(words)
        ]
        if message.tool_calls:
            chunks.append(
                AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {
                            "name": call["name"],
                            "args": json.dumps(call["args"]),
                            "id": call["id"],
                            "index": index,
                        }
                        for index, call in enumerate(message.tool_calls)
                    ],
                )
            )
        for chunk in chunks:
            generation = ChatGenerationChunk(message=chunk)
            if run_manager:
                run_manager.on_llm_new_token(chunk.content, chunk=generation)
            yield generation


def _call(name: str, args: dict[str, Any], call_id: str = "c") -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id}],
    )


@pytest.fixture(autouse=True)
def _database() -> None:
    initialize_database()


@pytest.fixture
def enabled(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Enables the form agent with credentials, no network."""
    configured = dataclasses.replace(
        config.settings,
        llm_provider="sarvam",
        sarvam_api_key="key",
        form_agent_enabled=True,
    )
    monkeypatch.setattr(engine, "settings", configured)
    monkeypatch.setattr(controller, "settings", configured)
    monkeypatch.setattr(config, "settings", configured)
    monkeypatch.setattr(rag_agent, "settings", configured)
    return configured


def _script(monkeypatch: pytest.MonkeyPatch, *messages: AIMessage) -> None:
    model = _ScriptedModel(messages=iter(messages))
    monkeypatch.setattr(controller, "build_model", lambda: model)


def _filling_session() -> str:
    session_id = engine.create_session()["session_id"]
    engine.start_application(
        session_id,
        turn_id="start",
        idempotency_key="start",
        expected_revision=0,
        consent=True,
    )
    return session_id


def _ctx(
    session_id: str, message: str, key: str, **overrides: Any
) -> TurnContext:
    return TurnContext(
        session_id=session_id,
        message=message,
        turn_id=key,
        idempotency_key=key,
        expected_revision=engine.get_state(session_id)["revision"],
        **overrides,
    )


def _tool(ctx: TurnContext, name: str, **args: Any) -> dict[str, Any]:
    by_name = {t.name: t for t in tools.make_tools(ctx)}
    return json.loads(by_name[name].invoke(args))


def _state(session_id: str) -> dict[str, Any]:
    return engine.get_state(session_id)


def test_natural_speech_is_saved_through_propose_field_values(
    enabled: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _filling_session()
    _script(
        monkeypatch,
        _call(
            "propose_field_values",
            {
                "updates": [
                    {
                        "field_id": "name.english_first_middle",
                        "value": "Ravi",
                    },
                    {"field_id": "name.english_surname", "value": "Kiran"},
                    {"field_id": "dob.date", "value": "2007-06-08"},
                ]
            },
        ),
        AIMessage(content="Thanks. Which state do you live in?"),
    )
    result = engine.process_message(
        session_id,
        message="Name Ravi Kiran, born eighth June two thousand seven",
        turn_id="t1",
        idempotency_key="t1",
        expected_revision=0,
    )
    assert result["agent_mode"] == "form_agent"
    # Names and the date of birth are high risk: held for confirmation.
    assert result["changes"] == []
    assert _state(session_id)["values"] == {}
    assert set(_state(session_id)["candidates"]) == {
        "name.english_first_middle",
        "name.english_surname",
        "dob.date",
    }
    assert {
        e["field_id"]
        for e in result["ui_events"]
        if e["type"] == "field_confirmation_needed"
    } == set(_state(session_id)["candidates"])
    # The model forgot the readback, so the controller appends it.
    assert result["reply"].startswith("Thanks. Which state do you live in?")
    assert "R-A-V-I" in result["reply"] and "K-I-R-A-N" in result["reply"]
    assert "8 June 2007" in result["reply"]
    assert [
        (e["tool"], e["status"])
        for e in result["ui_events"]
        if e["type"] == "agent_action"
    ] == [("propose_field_values", "started"), ("propose_field_values", "ok")]
    assert result["awaiting"].startswith("confirm:")
    # The user says yes on the next turn, and only then are they saved.
    _script(
        monkeypatch,
        _call(
            "confirm_field_values",
            {
                "field_ids": [
                    "name.english_first_middle",
                    "name.english_surname",
                    "dob.date",
                ]
            },
        ),
        AIMessage(content="Thanks. Which state do you live in?"),
    )
    confirmed = engine.process_message(
        session_id,
        message="yes",
        turn_id="t2",
        idempotency_key="t2",
        expected_revision=0,
    )
    assert {c["field_id"] for c in confirmed["changes"]} == {
        "name.english_first_middle",
        "name.english_surname",
        "dob.date",
    }
    assert _state(session_id)["values"]["dob.date"] == "2007-06-08"


def test_saved_claim_without_commit_is_replaced(
    enabled: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _filling_session()

    def needs_confirmation(*_args: Any, **_kwargs: Any) -> Any:
        with connect() as db:
            return engine._tool_result(
                db,
                session_id,
                ok=True,
                code="FIELD_REQUIRES_CONFIRMATION",
                message="Confirm",
                needs_confirmation=[
                    {
                        "field_id": "name.english_first_middle",
                        "value": "Ravi Dev",
                        "spellback": "R-A-V-I D-E-V",
                    }
                ],
            )

    monkeypatch.setattr(engine, "propose_updates", needs_confirmation)
    _script(
        monkeypatch,
        _call(
            "propose_field_values",
            {
                "updates": [
                    {
                        "field_id": "name.english_first_middle",
                        "value": "Ravi Dev",
                    }
                ]
            },
        ),
        AIMessage(content="Saved your name."),
    )
    result = controller.handle_turn(_ctx(session_id, "Ravi Dev", "t1"))
    assert result["changes"] == []
    assert "Saved" not in result["reply"]
    assert "R-A-V-I D-E-V" in result["reply"]
    assert _state(session_id)["values"] == {}


def test_value_and_question_in_one_turn(
    enabled: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _filling_session()
    _script(
        monkeypatch,
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "propose_field_values",
                    "args": {
                        "updates": [
                            {
                                "field_id": "residence.tehsil",
                                "value": "Karnataka",
                            }
                        ]
                    },
                    "id": "a",
                },
                {
                    "name": "retrieve_form6_faq",
                    "args": {"query": "Is Aadhaar mandatory?"},
                    "id": "b",
                },
            ],
        ),
        AIMessage(
            content=(
                "Aadhaar is optional. What is your Assembly constituency "
                "name?"
            )
        ),
    )
    result = controller.handle_turn(
        _ctx(session_id, "Karnataka. Is Aadhaar mandatory?", "t1")
    )
    names = {
        e["tool"] for e in result["ui_events"] if e["type"] == "agent_action"
    }
    assert names == {"propose_field_values", "retrieve_form6_faq"}
    assert result["changes"][0]["field_id"] == "residence.tehsil"
    assert "aadhaar-optionality" in result["retrieved_chunk_ids"]
    assert result["source"] is not None
    assert result["reply"].endswith("Assembly constituency name?")


def test_approve_export_needs_awaiting_and_a_clear_yes(
    enabled: Any,
) -> None:
    session_id = _filling_session()
    phrase = "yes, generate the draft"
    first = _tool(
        _ctx(session_id, phrase, "a1"),
        "approve_draft_export",
        user_quote=phrase,
    )
    assert first["code"] == "APPROVAL_NOT_REQUESTED"
    engine.set_awaiting(session_id, "export_approval")
    for vague in ("okay", "yes but wait"):
        second = _tool(
            _ctx(session_id, vague, f"a-{vague}"),
            "approve_draft_export",
            user_quote=vague,
        )
        assert second["code"] == "APPROVAL_NOT_EXPLICIT"
    # A plain yes passes the phrase check (the engine then needs a review).
    plain = _tool(
        _ctx(session_id, "haan", "a2"),
        "approve_draft_export",
        user_quote="haan",
    )
    assert plain["code"] == "REVIEW_REQUIRED"
    assert _state(session_id)["export_approved"] is False


def test_start_application_requires_draft_consent(enabled: Any) -> None:
    session_id = engine.create_session()["session_id"]
    rejected = _tool(
        _ctx(session_id, "start my draft", "s1"),
        "start_application",
        user_consent_quote="start my draft",
    )
    assert rejected["code"] == "CONSENT_NOT_REQUESTED"
    assert _state(session_id)["mode"] == "EXPLORE"

    engine.set_awaiting(session_id, "draft_consent")
    vague = _tool(
        _ctx(session_id, "yes I have a question first", "s2"),
        "start_application",
        user_consent_quote="yes",
    )
    assert vague["code"] == "CONSENT_NOT_EXPLICIT"

    started = _tool(
        _ctx(session_id, "Yes.", "s3"),
        "start_application",
        user_consent_quote="Yes",
    )
    assert started["code"] == "DRAFT_STARTED"
    assert _state(session_id)["mode"] == "FILL"


def test_start_application_accepts_explicit_phrase(enabled: Any) -> None:
    session_id = engine.create_session()["session_id"]
    engine.set_awaiting(session_id, "draft_consent")
    started = _tool(
        _ctx(session_id, "yes, start my draft please", "s1"),
        "start_application",
        user_consent_quote="yes, start my draft",
    )
    assert started["ok"] is True


def test_full_triage_to_fill_emits_mode_changes(
    enabled: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = engine.create_session()["session_id"]
    _script(
        monkeypatch,
        _call(
            "triage_route",
            {"previously_enrolled": False, "reason": "first time"},
        ),
        AIMessage(content="Which state do you live in?"),
    )
    first = controller.handle_turn(
        _ctx(session_id, "I am a first time voter", "t1")
    )
    # Triage starts the draft at once: no consent turn.
    assert first["mode"] == "FILL"
    assert first["awaiting"] == "field:constituency.state_ut"
    assert any(
        e["type"] == "mode_changed" and e["mode"] == "FILL"
        for e in first["ui_events"]
    )


def test_stale_generation_cancels_without_writing(
    enabled: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _filling_session()
    before = _state(session_id)
    ctx = _ctx(session_id, "Karnataka", "t1", is_current=lambda: False)
    result = _tool(
        ctx,
        "propose_field_values",
        updates=[{"field_id": "constituency.state_ut", "value": "Goa"}],
    )
    assert result["code"] == "GENERATION_CANCELLED"

    _script(
        monkeypatch,
        _call(
            "propose_field_values",
            {
                "updates": [
                    {"field_id": "constituency.state_ut", "value": "Goa"}
                ]
            },
        ),
        AIMessage(content="ok"),
    )
    with pytest.raises(FormMitraError) as error:
        controller.handle_turn(ctx)
    assert error.value.code == "GENERATION_CANCELLED"
    after = _state(session_id)
    assert after["values"] == before["values"]
    assert after["revision"] == before["revision"]


def test_model_exception_falls_back_to_deterministic(
    enabled: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _filling_session()

    class _Boom:

        def invoke(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("provider down")

    monkeypatch.setattr(controller, "create_agent", lambda **_kw: _Boom())
    result = engine.process_message(
        session_id,
        message="residence.tehsil=Karnataka",
        turn_id="t1",
        idempotency_key="t1",
        expected_revision=0,
    )
    assert result["agent_mode"] == "deterministic_fallback"
    assert result["changes"][0]["field_id"] == "residence.tehsil"


def test_fallback_after_partial_commit_keeps_changes(
    enabled: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _filling_session()
    # One tool call commits, then the model raises on the next step.
    _script(
        monkeypatch,
        _call(
            "propose_field_values",
            {
                "updates": [
                    {"field_id": "residence.tehsil", "value": "Goa"}
                ]
            },
        ),
    )
    before = _state(session_id)["revision"]
    result = controller.handle_turn(_ctx(session_id, "Goa", "t1"))
    assert result["agent_mode"] == "deterministic_fallback"
    assert [c["field_id"] for c in result["changes"]] == [
        "residence.tehsil"
    ]
    after = _state(session_id)
    # The deterministic engine must not re-run and double-commit.
    assert after["values"] == {"residence.tehsil": "Goa"}
    assert after["revision"] == before + 1
    assert "union territory" in result["reply"].casefold()


def test_unknown_field_id_is_rejected_and_db_unchanged(enabled: Any) -> None:
    session_id = _filling_session()
    before = _state(session_id)
    result = _tool(
        _ctx(session_id, "x", "u1"),
        "propose_field_values",
        updates=[{"field_id": "nope.nothing", "value": "x"}],
    )
    assert result["code"] == "INVALID_FIELD_ID"
    assert result["ok"] is False
    after = _state(session_id)
    assert after["values"] == before["values"]
    assert after["revision"] == before["revision"]


def test_fields_cannot_be_written_before_the_draft_starts(
    enabled: Any,
) -> None:
    session_id = engine.create_session()["session_id"]
    result = _tool(
        _ctx(session_id, "Goa", "u1"),
        "propose_field_values",
        updates=[{"field_id": "constituency.state_ut", "value": "Goa"}],
    )
    assert result["code"] == "NOT_IN_FILL"
    assert _state(session_id)["values"] == {}


def test_skip_optional_field_rejects_required_fields(enabled: Any) -> None:
    session_id = _filling_session()
    required = _tool(
        _ctx(session_id, "skip", "k1"),
        "skip_optional_field",
        field_id="constituency.state_ut",
    )
    assert required["ok"] is False
    assert required["code"] == "FIELD_REQUIRED"
    optional = _tool(
        _ctx(session_id, "skip", "k2"),
        "skip_optional_field",
        field_id="contact.email",
    )
    assert optional["ok"] is True
    assert _state(session_id)["fields"]["contact.email"]["status"] == (
        "not_applicable"
    )


def test_replaying_a_turn_returns_the_cached_result(
    enabled: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _filling_session()
    _script(
        monkeypatch,
        _call(
            "propose_field_values",
            {
                "updates": [
                    {"field_id": "constituency.state_ut", "value": "Goa"}
                ]
            },
        ),
        AIMessage(content="Which constituency?"),
    )
    ctx = _ctx(session_id, "Goa", "t1")
    first = controller.handle_turn(ctx)
    revision = _state(session_id)["revision"]
    replay = controller.handle_turn(ctx)
    assert replay["reply"] == first["reply"]
    assert replay["changes"] == first["changes"]
    assert _state(session_id)["revision"] == revision


def test_tool_idempotency_keys_follow_the_contract(enabled: Any) -> None:
    session_id = _filling_session()
    ctx = _ctx(session_id, "Goa", "t9")
    _tool(
        ctx,
        "propose_field_values",
        updates=[{"field_id": "constituency.state_ut", "value": "Goa"}],
    )
    with connect() as db:
        keys = [
            row["idempotency_key"]
            for row in db.execute(
                "SELECT idempotency_key FROM operations WHERE session_id=?",
                (session_id,),
            )
        ]
    assert "tool:propose_updates:t9:propose_field_values:1" in keys


def test_step_budget_exhaustion_appends_pending_question(
    enabled: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _filling_session()
    limited = dataclasses.replace(enabled, form_agent_max_tool_steps=1)
    monkeypatch.setattr(config, "settings", limited)
    monkeypatch.setattr(controller, "settings", limited)
    _script(
        monkeypatch,
        _call("get_form_state", {}, "1"),
        _call("get_missing_requirements", {}, "2"),
        AIMessage(content="Let me check."),
    )
    result = controller.handle_turn(_ctx(session_id, "what is left", "t1"))
    assert "Which state" in result["reply"]
    rejected = [
        e
        for e in result["ui_events"]
        if e["type"] == "agent_action" and e["status"] == "rejected"
    ]
    assert rejected and rejected[0]["code"] == "STEP_BUDGET_EXHAUSTED"


def test_session_control_pause_resume_and_reset(enabled: Any) -> None:
    session_id = _filling_session()
    paused = _tool(
        _ctx(session_id, "pause", "p1"), "session_control", action="pause"
    )
    assert paused["ok"] is True
    assert _state(session_id)["mode"] == "PAUSED"
    resumed = _tool(
        _ctx(session_id, "resume", "p2"), "session_control", action="resume"
    )
    assert resumed["ok"] is True
    assert _state(session_id)["mode"] == "FILL"
    early = _tool(
        _ctx(session_id, "yes reset", "p3"),
        "session_control",
        action="reset_confirm",
    )
    assert early["code"] == "RESET_NOT_REQUESTED"
    engine.set_awaiting(session_id, "reset_confirmation")
    done = _tool(
        _ctx(session_id, "yes reset", "p4"),
        "session_control",
        action="reset_confirm",
    )
    assert done["code"] == "SESSION_RESET"
    with pytest.raises(FormMitraError):
        engine.get_state(session_id)


def test_prepare_review_sets_export_approval_awaiting(
    enabled: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _filling_session()
    monkeypatch.setattr(
        engine,
        "validate_values",
        lambda _values, _triage=None: [],
    )
    _script(
        monkeypatch,
        _call("prepare_review", {}),
        AIMessage(content="Please review. Say yes, generate the draft."),
    )
    result = controller.handle_turn(_ctx(session_id, "review it", "r1"))
    assert result["mode"] == "REVIEW"
    assert result["awaiting"] == "export_approval"


def test_export_approval_stays_requested_across_an_unclear_turn(
    enabled: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _filling_session()
    monkeypatch.setattr(
        engine,
        "validate_values",
        lambda _values, _triage=None: [],
    )
    _script(
        monkeypatch,
        _call("prepare_review", {}),
        AIMessage(content="Please review. Say yes, generate the draft."),
    )
    controller.handle_turn(_ctx(session_id, "review it", "r1"))
    # "Okay" is not an approval, and asking again must not drop the request.
    _script(
        monkeypatch,
        _call("approve_draft_export", {"user_quote": "Okay"}),
        AIMessage(content="Please say exactly: yes, generate the draft."),
    )
    unclear = controller.handle_turn(_ctx(session_id, "Okay", "r2"))
    assert unclear["awaiting"] == "export_approval"
    _script(
        monkeypatch,
        _call(
            "approve_draft_export",
            {"user_quote": "Yes, generate the draft."},
        ),
        AIMessage(content="Approved."),
    )
    approved = controller.handle_turn(
        _ctx(session_id, "Yes, generate the draft.", "r3")
    )
    assert [
        (e["tool"], e["status"])
        for e in approved["ui_events"]
        if e["type"] == "agent_action"
    ][-1] == ("approve_draft_export", "ok")


def test_turn_context_and_prompt_requirements() -> None:
    session_id = _filling_session()
    state = _state(session_id)
    lang = TurnLanguage("en-IN", "hinglish", "en-IN", "stt")
    text = prompt.build_turn_context(state, lang)
    assert "MODE: FILL" in text
    assert "hinglish (romanized" in text
    assert "constituency.state_ut" in text
    assert "MISSING REQUIRED:" in text
    assert "retrieve_form6_faq" in prompt.SYSTEM_PROMPT
    assert "SAFETY" not in prompt.SYSTEM_PROMPT
    assert rag_agent.SYSTEM_PROMPT == prompt.SYSTEM_PROMPT
    assert "tools you were given" in rag_agent.effective_system_prompt("x")


def test_architecture_lists_form_agent_tools(
    enabled: Any,
) -> None:
    architecture = rag_agent.agent_architecture()
    assert architecture["form_agent"]["active"] is True
    assert architecture["tools"] == list(tools.TOOL_NAMES)
    assert len(tools.TOOL_NAMES) == 13
    node_ids = {node["id"] for node in architecture["nodes"]}
    assert {"supervisor", "form_engine", "field_tools"} <= node_ids


def test_form_agent_dispatch_is_the_default_handler() -> None:
    assert agent.handle_turn is controller.handle_turn



class _SlowSecondCallModel(_ScriptedModel):
    """Answers the first call, then blocks longer than the timeout."""

    def _generate(self, *args: Any, **kwargs: Any) -> Any:
        _SLOW_CALLS.append(1)
        if len(_SLOW_CALLS) > 1:
            time.sleep(1.0)
        return super()._generate(*args, **kwargs)


_SLOW_CALLS: list[int] = []


def test_timeout_after_commit_does_not_double_commit(
    enabled: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _filling_session()
    _SLOW_CALLS.clear()
    fast = dataclasses.replace(enabled, form_agent_timeout_s=0.3)
    monkeypatch.setattr(controller, "settings", fast)
    model = _SlowSecondCallModel(
        messages=iter(
            [
                _call(
                    "propose_field_values",
                    {
                        "updates": [
                            {
                                "field_id": "residence.tehsil",
                                "value": "Goa",
                            }
                        ]
                    },
                ),
                AIMessage(content="late"),
            ]
        )
    )
    monkeypatch.setattr(controller, "build_model", lambda: model)
    before = _state(session_id)["revision"]
    result = controller.handle_turn(_ctx(session_id, "Goa", "t1"))
    assert result["agent_mode"] == "deterministic_fallback"
    after = _state(session_id)
    assert after["values"] == {"residence.tehsil": "Goa"}
    assert after["revision"] == before + 1


def test_timeout_without_mutation_uses_deterministic_engine(
    enabled: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _filling_session()
    _SLOW_CALLS.clear()
    _SLOW_CALLS.append(1)  # The very first model call blocks.
    fast = dataclasses.replace(enabled, form_agent_timeout_s=0.2)
    monkeypatch.setattr(controller, "settings", fast)
    model = _SlowSecondCallModel(messages=iter([AIMessage(content="late")]))
    monkeypatch.setattr(controller, "build_model", lambda: model)
    result = controller.handle_turn(
        _ctx(session_id, "residence.tehsil=Goa", "t1")
    )
    assert result["agent_mode"] == "deterministic_fallback"
    assert _state(session_id)["values"] == {"residence.tehsil": "Goa"}


def test_saved_claim_is_removed_even_after_a_faq_lookup(
    enabled: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _filling_session()
    _script(
        monkeypatch,
        _call("retrieve_form6_faq", {"query": "Is Aadhaar mandatory?"}),
        AIMessage(content="Aadhaar is optional. Saved your state."),
    )
    result = controller.handle_turn(_ctx(session_id, "Goa. Aadhaar?", "t1"))
    assert result["changes"] == []
    assert "Saved" not in result["reply"]
    assert result["reply"].startswith("Aadhaar is optional.")


@pytest.mark.parametrize(
    "claim", ["Done.", "Noted.", "Save kar diya.", "Darj ho gaya."]
)
def test_other_claim_words_are_removed(claim: str) -> None:
    final = {"mode": "FILL", "active_field": "constituency.state_ut"}
    state = tools.TurnState()
    text = controller._drop_claims(f"{claim} Next.", final, state)
    assert text == "Next."


def test_ok_event_lists_only_committed_field_ids(
    enabled: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _filling_session()
    ctx = _ctx(session_id, "Ravi", "e1")
    state = tools.new_turn_state(ctx)
    by_name = {t.name: t for t in tools.make_tools(ctx, state)}
    by_name["propose_field_values"].invoke(
        {
            "updates": [
                {"field_id": "residence.tehsil", "value": "Goa"},
                {"field_id": "nope.nothing", "value": "x"},
            ]
        }
    )
    ok_event = [
        e
        for e in state.ui_events
        if e["type"] == "agent_action" and e["status"] == "ok"
    ][0]
    assert ok_event["field_ids"] == ["residence.tehsil"]
    assert ok_event["code"] == "COMMITTED"
    rejected = _tool(
        _ctx(session_id, "x", "e2"),
        "propose_field_values",
        updates=[{"field_id": "residence.pin"}],
    )
    assert rejected["code"] == "MISSING_VALUE"


def test_reset_confirm_needs_an_explicit_yes_this_turn(enabled: Any) -> None:
    session_id = _filling_session()
    engine.set_awaiting(session_id, "reset_confirmation")
    vague = _tool(
        _ctx(session_id, "hmm maybe later", "r1"),
        "session_control",
        action="reset_confirm",
    )
    assert vague["code"] == "RESET_NOT_EXPLICIT"
    assert _state(session_id)["mode"] == "FILL"


def test_model_asking_for_consent_is_replaced_by_the_first_question(
    enabled: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = engine.create_session()["session_id"]
    _script(
        monkeypatch,
        _call("triage_route", {"previously_enrolled": False}),
        AIMessage(content="Great. Should I start your Form 6 draft now?"),
    )
    result = controller.handle_turn(_ctx(session_id, "first time", "t1"))
    assert result["mode"] == "FILL"
    assert "Should I start" not in result["reply"]
    assert result["reply"].startswith("Great, I have started your Form 6")


def test_session_left_in_triage_starts_on_the_next_turn(
    enabled: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = engine.create_session()["session_id"]
    engine.set_triage(
        session_id, {"previously_enrolled": False, "route": "form6_likely"}
    )
    engine.set_mode(session_id, "TRIAGE", turn_id="x", reason="test")
    _script(monkeypatch, AIMessage(content="Okay."))
    result = controller.handle_turn(_ctx(session_id, "hello", "t1"))
    assert result["mode"] == "FILL"
    assert result["awaiting"] == "field:constituency.state_ut"
    assert result["reply"].startswith("Okay. Great, I have started")


def test_readback_is_not_repeated_when_model_quotes_the_value(
    enabled: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _filling_session()
    _script(
        monkeypatch,
        _call(
            "propose_field_values",
            {
                "updates": [
                    {
                        "field_id": "name.english_first_middle",
                        "value": "Priya Renjan",
                    }
                ]
            },
        ),
        AIMessage(
            content="I heard \u201cPriya Renjan,\u201d spelled "
            "P-R-I-Y-A R-E-N-J-A-N. Is that correct?"
        ),
    )
    result = controller.handle_turn(_ctx(session_id, "Priya Renjan", "t1"))
    assert result["awaiting"].startswith("confirm:")
    assert result["reply"].count("P-R-I-Y-A") == 1


def _stream_script(monkeypatch: pytest.MonkeyPatch, *messages: AIMessage) -> None:
    model = _StreamingModel(messages=iter(messages))
    monkeypatch.setattr(controller, "build_model", lambda: model)


def test_streaming_releases_reply_sentences_and_holds_the_last(
    enabled: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _filling_session()
    _stream_script(
        monkeypatch,
        AIMessage(
            content="Let me check.",
            tool_calls=[
                {"name": "get_form_state", "args": {}, "id": "c1"}
            ],
        ),
        AIMessage(
            content="Your name is saved. Form 6 is for new voters. "
            "Which state do you live in?"
        ),
    )
    spoken: list[str] = []
    result = controller.handle_turn(
        _ctx(session_id, "what next", "t1", on_reply_sentence=spoken.append)
    )
    # The tool-call preamble and the false save claim are never spoken.
    assert spoken == ["Form 6 is for new voters."]
    assert result["streamed_reply"] == spoken
    assert controller.unspoken_tail(result["reply"], spoken) == (
        "Which state do you live in?"
    )


def test_streaming_stops_releasing_once_the_turn_is_superseded(
    enabled: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _filling_session()
    _stream_script(
        monkeypatch,
        AIMessage(content="One. Two. Three?"),
    )
    spoken: list[str] = []
    current = {"value": True}

    def emit(text: str) -> None:
        spoken.append(text)
        current["value"] = False

    with pytest.raises(FormMitraError) as error:
        controller.handle_turn(
            _ctx(
                session_id,
                "hello",
                "t1",
                on_reply_sentence=emit,
                is_current=lambda: current["value"],
            )
        )
    assert error.value.code == "GENERATION_CANCELLED"
    assert spoken == ["One."]


def test_unspoken_tail_keeps_appended_and_replaced_text() -> None:
    spoken = ["I heard Priya.", "Is that correct?"]
    assert controller.unspoken_tail(
        "I heard Priya. Is that correct? Say yes, or tell me the right value.",
        spoken,
    ) == "Say yes, or tell me the right value."
    assert controller.unspoken_tail("Your draft is ready.", spoken) == (
        "Your draft is ready."
    )


def test_ask_clarification_is_a_guarded_write_and_shows_in_context(
    enabled: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _filling_session()
    result = _tool(
        _ctx(session_id, "eighth June", "c1"),
        "ask_clarification",
        field_id="dob.date",
        kind="missing_part",
        heard={"day": 8, "month": 6},
        options=[],
    )
    assert result["ok"] is True
    with connect() as db:
        row = db.execute(
            "SELECT pending_clarification_json FROM sessions WHERE id=?",
            (session_id,),
        ).fetchone()
    clarification = json.loads(row["pending_clarification_json"])
    text = prompt.build_turn_context(
        _state(session_id), None, None, clarification
    )
    assert "CLARIFYING: dob.date" in text
    assert "'day': 8" in text
    assert "CLARIFYING: none" in prompt.build_turn_context(
        _state(session_id), None
    )


def test_confirm_guard_rejections(enabled: Any) -> None:
    session_id = _filling_session()
    none_awaited = _tool(
        _ctx(session_id, "yes", "f1"),
        "confirm_field_values",
        field_ids=["dob.date"],
    )
    assert none_awaited["code"] == "NOTHING_TO_CONFIRM"
    engine.set_awaiting(session_id, "confirm:name.english_first_middle")
    other = _tool(
        _ctx(session_id, "yes", "f2"),
        "confirm_field_values",
        field_ids=["dob.date"],
    )
    assert other["code"] == "NOT_AWAITED"
    assert other["ok"] is False


def test_reject_guard_rejections(enabled: Any) -> None:
    session_id = _filling_session()
    none_awaited = _tool(
        _ctx(session_id, "no", "r1"),
        "reject_field_values",
        field_ids=["dob.date"],
    )
    assert none_awaited["code"] == "NOTHING_TO_CONFIRM"
    engine.set_awaiting(session_id, "confirm:name.english_first_middle")
    other = _tool(
        _ctx(session_id, "no", "r2"),
        "reject_field_values",
        field_ids=["dob.date"],
    )
    assert other["code"] == "NOT_AWAITED"
    assert other["ok"] is False


def test_quote_matching_ignores_punctuation() -> None:
    assert tools._quote_in_message(
        "yes, generate the draft", "Yes generate the draft!"
    )


class _RecordingModel(_ScriptedModel):
    """Records the messages of each model call."""

    def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        _SEEN_INPUT.append([str(m.content) for m in messages])
        return super()._generate(messages, *args, **kwargs)


_SEEN_INPUT: list[list[str]] = []


def test_history_reaches_the_model_but_cannot_satisfy_a_guard(
    enabled: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = engine.create_session()["session_id"]
    _script(
        monkeypatch,
        _call("triage_route", {"previously_enrolled": False}),
        AIMessage(content="Say yes, start my draft to begin."),
    )
    controller.handle_turn(_ctx(session_id, "yes, start my draft", "h1"))
    # The draft started at triage; nothing waits for consent.
    assert _state(session_id)["awaiting"] == "field:constituency.state_ut"

    _SEEN_INPUT.clear()
    model = _RecordingModel(
        messages=iter(
            [
                _call(
                    "start_application",
                    {"user_consent_quote": "yes, start my draft"},
                ),
                AIMessage(content="Please confirm you want to start."),
            ]
        )
    )
    monkeypatch.setattr(controller, "build_model", lambda: model)
    result = controller.handle_turn(_ctx(session_id, "hmm", "h2"))
    first_input = " | ".join(_SEEN_INPUT[0])
    assert "yes, start my draft" in first_input
    assert result["mode"] == "FILL"
    assert any(
        e.get("code") == "CONSENT_NOT_REQUESTED" for e in result["ui_events"]
    )


def test_agent_config_describes_form_agent_boundaries(enabled: Any) -> None:
    session_id = engine.create_session()["session_id"]
    boundaries = engine.get_agent_config(session_id)["fixed_boundaries"]
    assert "Guarded tools" in boundaries


@pytest.mark.parametrize(
    "message", ["no, don't delete it", "don't reset my draft", "nahi mat karo"]
)
def test_negated_reset_is_rejected(enabled: Any, message: str) -> None:
    session_id = _filling_session()
    engine.set_awaiting(session_id, "reset_confirmation")
    result = _tool(
        _ctx(session_id, message, "n1"),
        "session_control",
        action="reset_confirm",
    )
    assert result["code"] == "RESET_NOT_EXPLICIT"
    assert _state(session_id)["mode"] == "FILL"


@pytest.mark.parametrize("message", ["yes", "reset my draft"])
def test_plain_reset_confirmation_is_allowed(
    enabled: Any, message: str
) -> None:
    session_id = _filling_session()
    engine.set_awaiting(session_id, "reset_confirmation")
    result = _tool(
        _ctx(session_id, message, "n2"),
        "session_control",
        action="reset_confirm",
    )
    assert result["code"] == "SESSION_RESET"


def test_clarification_survives_a_faq_only_turn_and_clears_on_commit(
    enabled: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _filling_session()
    _script(
        monkeypatch,
        _call(
            "ask_clarification",
            {
                "field_id": "dob.date",
                "kind": "missing_part",
                "heard": {"day": 8},
            },
        ),
        AIMessage(content="Which month and year?"),
    )
    controller.handle_turn(_ctx(session_id, "eighth", "k1"))
    _script(
        monkeypatch,
        _call("retrieve_form6_faq", {"query": "documents"}),
        AIMessage(content="Documents are listed in the guide."),
    )
    controller.handle_turn(_ctx(session_id, "what documents?", "k2"))
    seen: list[str] = []
    real = prompt.build_turn_context

    def spy(*args: Any, **kwargs: Any) -> str:
        text = real(*args, **kwargs)
        seen.append(text)
        return text

    monkeypatch.setattr(prompt, "build_turn_context", spy)
    _script(
        monkeypatch,
        _call(
            "propose_field_values",
            {"updates": [{"field_id": "dob.date", "value": "2007-06-08"}]},
        ),
        AIMessage(content="Thanks."),
    )
    controller.handle_turn(_ctx(session_id, "8 June 2007", "k3"))
    assert "CLARIFYING: dob.date" in seen[0]
    with connect() as db:
        row = db.execute(
            "SELECT pending_clarification_json FROM sessions WHERE id=?",
            (session_id,),
        ).fetchone()
    assert row["pending_clarification_json"] is None


def test_claim_filter_after_faq_returns_pending_question(
    enabled: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _filling_session()
    _script(
        monkeypatch,
        _call("retrieve_form6_faq", {"query": "Is Aadhaar mandatory?"}),
        AIMessage(content="Saved."),
    )
    result = controller.handle_turn(_ctx(session_id, "Aadhaar?", "q1"))
    assert "Which state" in result["reply"]
    assert "could not safely map" not in result["reply"]


def test_done_is_only_a_claim_when_standalone() -> None:
    final = {"mode": "FILL", "active_field": None}
    state = tools.TurnState()
    text = "Once the form is done you can export."
    assert controller._drop_claims(text, final, state) == text


def test_confirmation_event_uses_the_engine_code(
    enabled: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    session_id = _filling_session()

    def needs(*_a: Any, **_k: Any) -> Any:
        with connect() as db:
            return engine._tool_result(
                db,
                session_id,
                ok=True,
                code="FIELD_REQUIRES_CONFIRMATION",
                message="c",
                needs_confirmation=[
                    {"field_id": "dob.date", "value": "x", "spellback": "s"}
                ],
            )

    monkeypatch.setattr(engine, "propose_updates", needs)
    ctx = _ctx(session_id, "x", "ev1")
    state = tools.new_turn_state(ctx)
    by_name = {t.name: t for t in tools.make_tools(ctx, state)}
    by_name["propose_field_values"].invoke(
        {"updates": [{"field_id": "dob.date", "value": "x"}]}
    )
    ok_event = [e for e in state.ui_events if e.get("status") == "ok"][0]
    assert ok_event["code"] == "FIELD_REQUIRES_CONFIRMATION"
    assert "field_ids" not in ok_event


def test_a_question_the_model_repeats_is_said_once(
    enabled: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    question = "Are you registering to vote for the first time?"
    session_id = engine.create_session()["session_id"]
    _script(monkeypatch, AIMessage(content=f"{question}\n{question}"))
    result = controller.handle_turn(_ctx(session_id, "Hi.", "t1"))
    assert result["reply"] == question

    session_id = engine.create_session()["session_id"]
    _stream_script(monkeypatch, AIMessage(content=f"{question}\n{question}"))
    spoken: list[str] = []
    result = controller.handle_turn(
        _ctx(session_id, "Hi.", "t2", on_reply_sentence=spoken.append)
    )
    assert spoken == [question]
    assert controller.unspoken_tail(result["reply"], spoken) == ""


# ---- Fast path -----------------------------------------------------------
@pytest.fixture
def fast(enabled: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Turns the fast path on; any model call fails the turn over."""
    configured = dataclasses.replace(enabled, form_agent_fast_path=True)
    monkeypatch.setattr(controller, "settings", configured)

    class _NoModel:

        def invoke(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("the model must not be called")

    monkeypatch.setattr(controller, "create_agent", lambda **_kw: _NoModel())
    return configured


def test_fast_path_saves_a_plain_answer_and_yes_without_the_model(
    fast: Any,
) -> None:
    session_id = _filling_session()
    assert _state(session_id)["active_field"] == "constituency.state_ut"
    heard = controller.handle_turn(_ctx(session_id, "Karnataka.", "f1"))
    assert heard["agent_mode"] == "fast_path"
    assert "Karnataka" in heard["reply"]
    assert heard["awaiting"] == "confirm:constituency.state_ut"
    confirmed = controller.handle_turn(_ctx(session_id, "Yes.", "f2"))
    assert confirmed["agent_mode"] == "fast_path"
    assert _state(session_id)["values"]["constituency.state_ut"] == "Karnataka"
    assert confirmed["reply"].startswith("Saved")


@pytest.mark.parametrize(
    "message",
    ["Karnataka. Is Aadhaar mandatory?", "not Karnataka", "I live in Bengaluru"],
)
def test_fast_path_leaves_anything_else_to_the_model(
    fast: Any, message: str
) -> None:
    session_id = _filling_session()
    result = controller.handle_turn(_ctx(session_id, message, "f1"))
    assert result["agent_mode"] != "fast_path"


def test_simple_form_reads_back_only_names_and_date_of_birth() -> None:
    readback = {
        field.field_id
        for field in domain.fields_for("simple")
        if field.risk == "high"
        and not (field.options and len(field.options) == 1)
    }
    assert readback == {
        "name.english_first_middle",
        "dob.date",
        "relative.name_english",
    }


def test_fast_path_leaves_relation_with_a_name_to_the_model() -> None:
    from backend.app.agent import controller

    current = {
        "active_field": "relative.relationship_type",
        "awaiting": "",
        "values": {},
    }
    assert controller._fast_answer("Father", current) is not None
    # Saving only "father" would drop the name; the model saves both.
    assert controller._fast_answer("My father Ravi Kumar", current) is None
