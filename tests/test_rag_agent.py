from __future__ import annotations

import dataclasses
from typing import Any

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from backend.app import rag_agent
from backend.app.activity import Activity, Op, TurnTimer
from backend.app.engine import create_session, process_message, start_application
from backend.app.rag_agent import (
    answer_form6_question,
    load_faq_chunks,
    registered_tool_names,
    retrieve_chunks,
)


def test_faq_document_sections_are_individual_chunks() -> None:
    chunks = load_faq_chunks()
    assert len(chunks) == 12
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    assert all("**Answer:**" in chunk.content for chunk in chunks)
    assert all("**Source:**" in chunk.content for chunk in chunks)


def test_react_agent_has_exactly_one_tool() -> None:
    assert registered_tool_names() == ("retrieve_form6_faq",)


def test_retriever_ranks_relevant_form6_chunk() -> None:
    assert retrieve_chunks("Can a student use a hostel address?", limit=1)[0].chunk_id == (
        "student-hostel-residence"
    )
    assert retrieve_chunks("Is Aadhaar mandatory?", limit=1)[0].chunk_id == (
        "aadhaar-optionality"
    )


def test_explicit_retrieval_only_mode_remains_source_grounded() -> None:
    result = answer_form6_question("What photograph is required?")
    assert result.mode == "retrieval_only"
    assert result.chunk_ids == ("photograph-requirements",)
    assert "4.5 by 3.5" in result.answer
    assert result.source is not None


class _ToolCallingFakeModel(GenericFakeChatModel):
    def bind_tools(self, tools: Any, **kwargs: Any) -> _ToolCallingFakeModel:
        return self


@pytest.fixture
def scripted_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    script = iter(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "retrieve_form6_faq",
                        "args": {"query": "Is Aadhaar mandatory?"},
                        "id": "call-1",
                    }
                ],
            ),
            AIMessage(content="Aadhaar is optional for Form 6."),
        ]
    )
    agent = create_agent(
        model=_ToolCallingFakeModel(messages=script),
        tools=list(rag_agent.AGENT_TOOLS),
        system_prompt="test",
    )
    monkeypatch.setattr(
        rag_agent,
        "settings",
        dataclasses.replace(rag_agent.settings, rag_agent_enabled=True),
    )
    monkeypatch.setattr(rag_agent, "get_rag_agent", lambda *_args: agent)


def test_rag_turn_emits_activity_sequence_in_order(scripted_agent: None) -> None:
    session_id = create_session()["session_id"]
    events: list[Activity] = []

    result = process_message(
        session_id,
        message="Is Aadhaar mandatory?",
        turn_id="rag-turn",
        idempotency_key="rag-turn",
        expected_revision=0,
        on_activity=events.append,
    )

    assert result["agent_mode"] == "langgraph_react"
    assert [event.phase for event in events] == [
        "started",
        "retrieving",
        "retrieved",
        "composing",
    ]
    assert {(event.turn_id, event.op) for event in events} == {("rag-turn", Op.RAG)}


def test_rag_callbacks_record_llm_and_tool_timings(scripted_agent: None) -> None:
    timer = TurnTimer("timed-turn")
    answer_form6_question("Is Aadhaar mandatory?", timer=timer)
    assert {"rag_decide", "rag_tool", "rag_compose"} <= timer.stages.keys()


def test_raising_activity_callback_does_not_break_the_turn(
    scripted_agent: None,
) -> None:
    def explode(_event: Any) -> None:
        raise RuntimeError("bad callback")

    result = answer_form6_question("Is Aadhaar mandatory?", on_phase=explode)
    assert result.answer == "Aadhaar is optional for Form 6."
    assert result.chunk_ids[0] == "aadhaar-optionality"


def test_activity_callback_does_not_change_text_mode_result() -> None:
    def run(on_activity: Any) -> dict[str, Any]:
        session_id = create_session()["session_id"]
        return process_message(
            session_id,
            message="What photograph is required?",
            turn_id="same",
            idempotency_key="same",
            expected_revision=0,
            on_activity=on_activity,
        )

    events: list[Activity] = []
    without, with_callback = run(None), run(events.append)
    ignored = {"session_id", "state", "events", "created_at", "updated_at"}
    assert {k: v for k, v in without.items() if k not in ignored} == {
        k: v for k, v in with_callback.items() if k not in ignored
    }
    assert [event.phase for event in events] == ["started"]


def test_non_rag_turn_emits_no_activity() -> None:
    session_id = create_session()["session_id"]
    start_application(
        session_id,
        turn_id="start",
        idempotency_key="start",
        expected_revision=0,
        consent=True,
    )
    events: list[Activity] = []
    process_message(
        session_id,
        message="constituency.state_ut=Karnataka",
        turn_id="field",
        idempotency_key="field",
        expected_revision=0,
        on_activity=events.append,
    )
    assert events == []
