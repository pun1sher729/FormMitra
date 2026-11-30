"""Cross-stream lifecycle, persistence and API fixes (review findings)."""

from __future__ import annotations

import dataclasses
import threading
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.app import config, domain, engine, main, session_lifecycle
from backend.app import turn_control
from backend.app.database import connect, initialize_database
from backend.app.database import write_transaction
from backend.app.engine import FormMitraError


@pytest.fixture(autouse=True)
def _database() -> None:
    initialize_database()


def _new(start: bool = True) -> str:
    sid = engine.create_session()["session_id"]
    if start:
        engine.start_application(
            sid,
            turn_id="s",
            idempotency_key=f"s-{sid}",
            expected_revision=0,
            consent=True,
        )
    return sid


def _row(sid: str) -> Any:
    with connect() as db:
        return engine.session_row(db, sid)


def _say(sid: str, text: str, key: str) -> dict[str, Any]:
    return engine.process_message(
        sid,
        message=text,
        turn_id=key,
        idempotency_key=key,
        expected_revision=_row(sid)["revision"],
    )


def _events(sid: str, event_type: str) -> int:
    with connect() as db:
        return db.execute(
            "SELECT COUNT(*) FROM events WHERE session_id=? AND "
            "event_type=?",
            (sid, event_type),
        ).fetchone()[0]


def _ready_for_review() -> tuple[str, int]:
    sid = _new()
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
        sid, updates, turn_id="x", expected_revision=0, idempotency_key="f"
    )
    revision = engine.get_state(sid)["revision"]
    engine.confirm_candidates(
        sid,
        list(engine.get_state(sid)["candidates"]),
        turn_id="z",
        expected_revision=revision,
        idempotency_key="c",
    )
    revision = engine.get_state(sid)["revision"]
    engine.prepare_review(
        sid, turn_id="r", idempotency_key="r", expected_revision=revision
    )
    return sid, revision


# Finding 1: an ended session continues.


@pytest.mark.parametrize("reason", ["user_ended", "silence"])
def test_text_turn_resumes_an_ended_session(reason: str) -> None:
    sid = _new()
    session_lifecycle.end_session(sid, reason)
    assert _row(sid)["mode"] == "PAUSED"
    result = _say(sid, "Karnataka", f"t-{reason}")
    row = _row(sid)
    assert row["mode"] == "FILL"
    assert row["ended_reason"] is None
    assert row["paused_from_mode"] is None
    events = [e["type"] for e in result["ui_events"]]
    assert events[0] == "mode_changed"
    assert result["ui_events"][0]["mode"] == "FILL"


def test_agent_requested_pause_needs_an_explicit_resume() -> None:
    sid = _new()
    engine.set_mode(sid, "PAUSED", turn_id="p", reason="user_paused")
    _say(sid, "Karnataka", "t-agent-pause")
    row = _row(sid)
    assert row["mode"] == "PAUSED"
    assert row["paused_from_mode"] == "FILL"


def test_offer_resumes_an_ended_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sid = _new()
    session_lifecycle.end_session(sid, "user_ended")

    class _NoAnswer:
        async def handle_web_request(self, **_: Any) -> None:
            return None

        async def close(self) -> None:
            return None

    monkeypatch.setattr(
        main,
        "settings",
        dataclasses.replace(main.settings, sarvam_api_key="key"),
    )
    monkeypatch.setattr(main, "small_webrtc_handler", _NoAnswer())
    with TestClient(main.app) as client:
        response = client.post(
            "/api/offer",
            json={"sdp": "v=0", "type": "offer", "session_id": sid},
        )
    assert response.status_code == 503  # Our fake produced no answer.
    row = _row(sid)
    assert row["mode"] == "FILL"
    assert row["ended_reason"] is None


# Finding 2: review/approve and routing respect PAUSED and consent.


def test_review_and_approve_reject_a_paused_session() -> None:
    sid = _new()
    session_lifecycle.end_session(sid, "user_ended")
    revision = _row(sid)["revision"]
    with pytest.raises(FormMitraError) as review:
        engine.prepare_review(
            sid, turn_id="r", idempotency_key="r1", expected_revision=revision
        )
    assert review.value.code == "SESSION_PAUSED"
    assert review.value.status_code == 409
    with pytest.raises(FormMitraError) as approve:
        engine.approve_export(
            sid,
            turn_id="a",
            idempotency_key="a1",
            expected_revision=revision,
            approved=True,
        )
    assert approve.value.code == "SESSION_PAUSED"
    assert _row(sid)["mode"] == "PAUSED"


def test_review_requires_consent_first() -> None:
    sid = _new(start=False)
    with pytest.raises(FormMitraError) as error:
        engine.prepare_review(
            sid, turn_id="r", idempotency_key="r", expected_revision=0
        )
    assert error.value.code == "CONSENT_REQUIRED"
    assert error.value.status_code == 409
    assert _row(sid)["mode"] == "EXPLORE"


def test_route_hint_does_not_change_a_paused_mode() -> None:
    sid = _new()
    engine.set_mode(sid, "PAUSED", turn_id="p", reason="user_paused")
    _say(sid, "I am already registered and shifted", "t-route")
    row = _row(sid)
    assert row["mode"] == "PAUSED"
    assert row["paused_from_mode"] == "FILL"


# Finding 3: stuck approve, write lock, concurrency.


def test_failed_render_can_be_retried_with_the_same_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sid, revision = _ready_for_review()
    real = engine.render_documents
    calls: list[int] = []

    def flaky(session_id: str, rev: int) -> Any:
        calls.append(1)
        if len(calls) == 1:
            raise OSError("disk full")
        return real(session_id, rev)

    monkeypatch.setattr(engine, "render_documents", flaky)
    kwargs = dict(
        turn_id="a",
        idempotency_key="approve-1",
        expected_revision=revision,
        approved=True,
    )
    with pytest.raises(OSError):
        engine.approve_export(sid, **kwargs)
    assert _row(sid)["mode"] == "REVIEW"
    result = engine.approve_export(sid, **kwargs)
    assert result["ui_events"][0]["type"] == "session_completed"
    assert _row(sid)["completed_at"] is not None
    again = engine.approve_export(sid, **kwargs)
    assert again["code"] == "EXPORT_APPROVED"


def test_write_transactions_serialize_check_then_write() -> None:
    sid = _new()
    with write_transaction() as db:
        db.execute("CREATE TABLE IF NOT EXISTS counter(n INTEGER)")
        db.execute("DELETE FROM counter")
        db.execute("INSERT INTO counter VALUES(0)")

    def bump() -> None:
        for _ in range(10):
            with write_transaction() as db:
                n = db.execute("SELECT n FROM counter").fetchone()[0]
                db.execute("UPDATE counter SET n=?", (n + 1,))

    threads = [threading.Thread(target=bump) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    with connect() as db:
        assert db.execute("SELECT n FROM counter").fetchone()[0] == 40
        db.execute("DROP TABLE counter")
    assert sid


def test_write_transaction_rolls_back_on_error() -> None:
    sid = _new()
    with pytest.raises(RuntimeError):
        with write_transaction() as db:
            db.execute("UPDATE sessions SET mode='REVIEW' WHERE id=?", (sid,))
            raise RuntimeError("boom")
    assert _row(sid)["mode"] == "FILL"


@pytest.mark.parametrize(
    "path", ["consent-start", "review", "approve-export"]
)
def test_mutating_routes_reject_a_running_voice_turn(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    sid = _new(start=False)
    monkeypatch.setattr(turn_control, "voice_turn_in_progress", lambda _: True)
    with TestClient(main.app) as client:
        response = client.post(
            f"/api/sessions/{sid}/{path}",
            json={
                "turn_id": "t",
                "idempotency_key": f"k-{path}",
                "expected_revision": 0,
            },
        )
    assert response.status_code == 409
    assert response.json()["code"] == "TURN_IN_PROGRESS"


# Finding 4: end_session / undo_ending.


def test_double_end_writes_one_session_ending_event() -> None:
    sid = _new()
    session_lifecycle.end_session(sid, "user_ended")
    session_lifecycle.end_session(sid, "user_ended")
    assert _events(sid, "session_ending") == 1
    assert _row(sid)["ended_reason"] == "user_ended"


def test_auto_end_after_completion_cleared_does_nothing() -> None:
    sid = _new()
    session_lifecycle.end_session(sid, "completed", "bye")
    row = _row(sid)
    assert row["mode"] == "FILL"
    assert row["ended_reason"] is None
    assert _events(sid, "session_ending") == 0


def test_end_after_completion_keeps_completed_state_once() -> None:
    sid, revision = _ready_for_review()
    engine.approve_export(
        sid,
        turn_id="a",
        idempotency_key="a",
        expected_revision=revision,
        approved=True,
    )
    session_lifecycle.end_session(sid, "completed", "bye")
    session_lifecycle.end_session(sid, "completed", "bye")
    row = _row(sid)
    assert row["mode"] == "DRAFT_READY"
    assert row["ended_reason"] == "completed"
    assert _events(sid, "session_ending") == 1


def test_undo_ending_restores_mode_and_removes_the_event() -> None:
    sid = _new()
    session_lifecycle.end_session(sid, "silence")
    session_lifecycle.undo_ending(sid)
    row = _row(sid)
    assert row["mode"] == "FILL"
    assert row["ended_reason"] is None
    assert _events(sid, "session_ending") == 0


def test_undo_ending_leaves_an_agent_pause_alone() -> None:
    sid = _new()
    engine.set_mode(sid, "PAUSED", turn_id="p", reason="user_paused")
    session_lifecycle.undo_ending(sid)
    assert _row(sid)["mode"] == "PAUSED"


# Finding 5: nits.


def test_end_endpoint_accepts_a_missing_body() -> None:
    sid = _new()
    with TestClient(main.app) as client:
        response = client.post(f"/api/sessions/{sid}/end")
    assert response.status_code == 200
    assert _row(sid)["ended_reason"] == "user_ended"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1", True),
        ("TRUE", True),
        (" yes ", True),
        ("On", True),
        ("0", False),
        ("False", False),
        ("NO", False),
        ("off", False),
    ],
)
def test_parse_bool_accepts_common_spellings(raw: str, expected: bool) -> None:
    assert config.parse_bool(raw, not expected) is expected


def test_parse_bool_falls_back_to_the_default() -> None:
    assert config.parse_bool(None, True) is True
    assert config.parse_bool("maybe", False) is False


def test_voice_input_lock_setting_is_parsed() -> None:
    base = config.settings
    on = dataclasses.replace(base, voice_input_lock="processing")
    off = dataclasses.replace(base, voice_input_lock="OFF")
    assert on.voice_input_lock_enabled is True
    assert off.voice_input_lock_enabled is False


def test_startup_fails_fast_on_bad_silence_times(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad = dataclasses.replace(
        main.settings,
        voice_silence_nudge_s=12.0,
        voice_silence_disconnect_s=6.0,
    )
    monkeypatch.setattr(main, "settings", bad)
    with pytest.raises(ValueError):
        with TestClient(main.app):
            pass
