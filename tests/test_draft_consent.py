"""Tests for starting a Form 6 draft from a plain spoken "yes"."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.app import engine
from backend.app.main import app


def _mutation(revision: int, key: str, **extra: object) -> dict[str, object]:
    return {
        "turn_id": key,
        "idempotency_key": key,
        "expected_revision": revision,
        **extra,
    }


def _say(client: TestClient, session_id: str, key: str, text: str) -> dict:
    response = client.post(
        f"/api/sessions/{session_id}/messages",
        json=_mutation(0, key, message=text),
    )
    assert response.status_code == 200
    return response.json()


@pytest.mark.parametrize(
    "text", ["yes", "Yes.", "ok", "haan ji", "Theek hai!", "go ahead"]
)
def test_is_bare_affirmative_accepts_plain_yes(text: str) -> None:
    assert engine._is_bare_affirmative(text)


@pytest.mark.parametrize(
    "text",
    ["yes I have a question", "no", "not yet", "yes but what is Form 6", ""],
)
def test_is_bare_affirmative_rejects_other_text(text: str) -> None:
    assert not engine._is_bare_affirmative(text)


def test_first_time_voter_starts_the_draft_without_a_consent_question() -> None:
    with TestClient(app) as client:
        session_id = client.post("/api/sessions").json()["session_id"]
        started = _say(client, session_id, "t1", "I am a first time voter")
        assert started["mode"] == "FILL"
        assert started["state"]["awaiting"] == "field:constituency.state_ut"


def test_plain_yes_without_consent_question_does_not_start() -> None:
    with TestClient(app) as client:
        session_id = client.post("/api/sessions").json()["session_id"]
        reply = _say(client, session_id, "t1", "yes")
        assert reply["mode"] == "EXPLORE"
        assert reply["state"]["values"] == {}
