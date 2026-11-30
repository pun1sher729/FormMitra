"""Tests for stream 02: confirmation, clarification and spelling proposals."""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import pytest

from backend.app import confirmation
from backend.app import domain
from backend.app import engine
from backend.app.agent import tools
from backend.app.contracts import TurnContext
from backend.app.database import connect
from backend.app.database import initialize_database
from backend.app.engine import get_state


@pytest.fixture(autouse=True)
def _database() -> None:
    initialize_database()


@pytest.fixture(autouse=True)
def _deterministic(monkeypatch: pytest.MonkeyPatch) -> None:
    """Runs turns on the deterministic path regardless of the environment."""
    monkeypatch.setattr(
        engine,
        "settings",
        dataclasses.replace(engine.settings, form_agent_enabled=False),
    )


def _filling_session(active_field: str | None = None) -> str:
    session_id = engine.create_session()["session_id"]
    engine.start_application(
        session_id,
        turn_id="start",
        idempotency_key="start",
        expected_revision=0,
        consent=True,
    )
    if active_field:
        with connect() as db:
            db.execute(
                "UPDATE sessions SET active_field=? WHERE id=?",
                (active_field, session_id),
            )
    return session_id


_COUNTER = {"n": 0}


def _key() -> str:
    _COUNTER["n"] += 1
    return f"k{_COUNTER['n']}"


def _say(session_id: str, text: str) -> dict[str, Any]:
    key = _key()
    return engine.process_message(
        session_id,
        message=text,
        turn_id=key,
        idempotency_key=key,
        expected_revision=get_state(session_id)["revision"],
    )


def _propose(session_id: str, updates: list[dict[str, Any]]) -> dict[str, Any]:
    key = _key()
    return engine.propose_updates(
        session_id,
        updates,
        turn_id=key,
        expected_revision=get_state(session_id)["revision"],
        idempotency_key=key,
    )


def _confirm(session_id: str, field_ids: list[str]) -> dict[str, Any]:
    key = _key()
    return engine.confirm_candidates(
        session_id,
        field_ids,
        turn_id=key,
        expected_revision=get_state(session_id)["revision"],
        idempotency_key=key,
    )


def _event_types(result: dict[str, Any]) -> list[str]:
    return [e["type"] for e in result["ui_events"]]


# 1. A name proposal is held, not saved.
def test_name_proposal_requires_confirmation_and_changes_nothing() -> None:
    session_id = _filling_session()
    before = get_state(session_id)
    result = _propose(
        session_id,
        [{"field_id": "name.english_first_middle", "value": "ravi kiran"}],
    )
    assert result["code"] == "FIELD_REQUIRES_CONFIRMATION"
    assert result["committed"] == []
    assert result["next_action"] == "confirm"
    item = result["needs_confirmation"][0]
    assert item["value"] == "Ravi Kiran"
    assert "R-A-V-I K-I-R-A-N" in item["spellback"]
    event = result["ui_events"][0]
    assert event["type"] == "field_confirmation_needed"
    assert event["field_id"] == "name.english_first_middle"
    assert event["value"] == "Ravi Kiran"
    assert event["reason"]
    state = get_state(session_id)
    assert state["values"] == {}
    assert state["progress"] == before["progress"]
    assert state["revision"] == before["revision"]
    candidate = state["candidates"]["name.english_first_middle"]
    assert candidate["status"] == "requires_confirmation"
    assert candidate["spellback"] == item["spellback"]
    assert state["awaiting"] == "confirm:name.english_first_middle"
    assert _status(state, "name.english_first_middle") == (
        "requires_confirmation"
    )


def _status(state: dict[str, Any], field_id: str) -> str:
    return next(
        f["status"] for f in state["form"]["fields"] if f["key"] == field_id
    )


# 2. "yes" while awaiting commits, bumping the revision once.
def test_yes_confirms_and_bumps_revision_once() -> None:
    session_id = _filling_session()
    _propose(
        session_id,
        [{"field_id": "name.english_first_middle", "value": "Ravi Kiran"}],
    )
    revision = get_state(session_id)["revision"]
    result = _say(session_id, "yes")
    state = result["state"]
    assert state["values"]["name.english_first_middle"] == "Ravi Kiran"
    assert state["revision"] == revision + 1
    assert state["candidates"] == {} or all(
        k != "name.english_first_middle" for k in state["candidates"]
    )
    assert "candidate_cleared" in _event_types(result)
    cleared = next(
        e for e in result["ui_events"] if e["type"] == "candidate_cleared"
    )
    assert cleared["reason"] == "confirmed"
    assert state["fields"]["name.english_first_middle"]["status"] == "confirmed"
    assert _status(state, "name.english_first_middle") == "confirmed"


# 3. "No, it's ..." replaces the candidate without committing.
def test_no_with_new_value_replaces_the_candidate() -> None:
    session_id = _filling_session()
    _propose(
        session_id,
        [{"field_id": "name.english_first_middle", "value": "Ravi Kiran"}],
    )
    result = _say(session_id, "No, it's Ravi Dev Kiran")
    state = result["state"]
    assert state["values"] == {}
    candidate = state["candidates"]["name.english_first_middle"]
    assert candidate["value"] == "Ravi Dev Kiran"
    assert candidate["status"] == "requires_confirmation"
    assert state["awaiting"] == "confirm:name.english_first_middle"
    cleared = [
        e for e in result["ui_events"] if e["type"] == "candidate_cleared"
    ]
    assert cleared[0]["reason"] == "superseded"
    assert "R-A-V-I D-E-V K-I-R-A-N" in result["reply"]


def test_plain_no_rejects_the_candidate_and_reasks() -> None:
    session_id = _filling_session()
    _propose(
        session_id, [{"field_id": "name.english_first_middle", "value": "Ravi"}]
    )
    result = _say(session_id, "no")
    assert result["state"]["candidates"] == {}
    assert result["state"]["values"] == {}
    cleared = next(
        e for e in result["ui_events"] if e["type"] == "candidate_cleared"
    )
    assert cleared["reason"] == "rejected"
    assert "name in English" in result["reply"]


# 4. A spoken self-correction never stores the corrected-away value.
def test_self_correction_in_one_utterance_is_resolved() -> None:
    session_id = _filling_session("dob.date")
    result = _say(session_id, "eight June twenty sixteen, sorry, fifteen")
    state = result["state"]
    assert state["values"] == {}
    candidate = state["candidates"]["dob.date"]
    assert candidate["value"] == "2015-06-08"
    assert candidate["status"] == "requires_confirmation"
    assert "2016" not in json.dumps(state["candidates"])
    assert "2016" not in result["reply"]
    confirmed = _say(session_id, "yes")
    assert confirmed["state"]["values"]["dob.date"] == "2015-06-08"


def test_propose_updates_resolves_self_corrections_for_the_agent_path() -> None:
    session_id = _filling_session()
    result = _propose(
        session_id,
        [
            {
                "field_id": "name.english_first_middle",
                "value": "Ravi Kumar, no, Ravi Kiran",
            }
        ],
    )
    assert result["needs_confirmation"][0]["value"] == "Ravi Kiran"


# 5. A partial date asks only for the missing part, then merges.
def test_missing_part_clarification_then_merge() -> None:
    session_id = _filling_session("dob.date")
    first = _say(session_id, "eight June")
    state = first["state"]
    assert state["values"] == {}
    candidate = state["candidates"]["dob.date"]
    assert candidate["status"] == "candidate"
    assert candidate["ambiguity"]["kind"] == "missing_part"
    assert candidate["ambiguity"]["heard"] == {"day": 8, "month": 6}
    assert first["next_action"] == "clarify"
    assert "clarification_needed" in _event_types(first)
    assert "8 June" in first["reply"] and "year" in first["reply"]
    assert _status(state, "dob.date") == "candidate"
    assert state["awaiting"] == "field:dob.date"
    with connect() as db:
        pending = db.execute(
            "SELECT pending_clarification_json FROM sessions WHERE id=?",
            (session_id,),
        ).fetchone()[0]
    assert json.loads(pending)["field_id"] == "dob.date"

    second = _say(session_id, "2015")
    state = second["state"]
    assert state["values"] == {}  # still needs confirmation
    candidate = state["candidates"]["dob.date"]
    assert candidate["value"] == "2015-06-08"
    assert candidate["status"] == "requires_confirmation"
    with connect() as db:
        pending = db.execute(
            "SELECT pending_clarification_json FROM sessions WHERE id=?",
            (session_id,),
        ).fetchone()[0]
    assert pending is None
    assert (
        _say(session_id, "haan ji")["state"]["values"]["dob.date"]
        == "2015-06-08"
    )


def test_conflicting_years_ask_which_one_and_accept_a_short_answer() -> None:
    session_id = _filling_session("dob.date")
    first = _say(session_id, "8 June 2015 or 2016")
    assert "2015 or 2016" in first["reply"]
    second = _say(session_id, "sixteen")
    assert second["state"]["candidates"]["dob.date"]["value"] == "2016-06-08"
    assert second["state"]["values"] == {}


# 6. A short PIN is a digit-count clarification and is never saved.
def test_pin_with_five_digits_asks_again_and_does_not_commit() -> None:
    session_id = _filling_session("residence.pin")
    result = _say(session_id, "56006")
    state = result["state"]
    assert state["values"] == {}
    ambiguity = state["candidates"]["residence.pin"]["ambiguity"]
    assert ambiguity["kind"] == "digit_count"
    assert ambiguity["heard"]["digits"] == "56006"
    assert "last 1 digits" in result["reply"] or "digit" in result["reply"]
    again = _say(session_id, "five six zero zero six eight")
    assert again["state"]["candidates"]["residence.pin"]["value"] == "560068"
    assert again["state"]["values"] == {}


# 7. A stale candidate cannot be confirmed.
def test_confirming_at_a_stale_revision_is_refused() -> None:
    session_id = _filling_session()
    _propose(
        session_id, [{"field_id": "name.english_first_middle", "value": "Ravi"}]
    )
    # The revision moves for a reason other than a normal field commit.
    with connect() as db:
        db.execute(
            "UPDATE sessions SET revision=revision+1 WHERE id=?", (session_id,)
        )
    result = _confirm(session_id, ["name.english_first_middle"])
    assert result["ok"] is False
    assert result["code"] == "STALE_CANDIDATE"
    assert "name.english_first_middle" not in get_state(session_id)["values"]
    # A stale candidate is removed, not left lingering.
    assert (
        "name.english_first_middle" not in get_state(session_id)["candidates"]
    )
    cleared = [
        e for e in result["ui_events"] if e["type"] == "candidate_cleared"
    ]
    assert cleared[0]["reason"] == "stale"
    assert get_state(session_id)["awaiting"] is None


def test_other_commits_do_not_make_candidates_stale() -> None:
    session_id = _filling_session()
    _propose(
        session_id,
        [
            {"field_id": "name.english_first_middle", "value": "Ravi"},
            {"field_id": "name.english_surname", "value": "Kiran"},
        ],
    )
    # A low-risk commit between the proposal and the confirmation.
    _propose(session_id, [{"field_id": "contact.email", "value": "a@b.co"}])
    first = _confirm(session_id, ["name.english_first_middle"])
    assert first["code"] == "COMMITTED"
    # The second candidate was not made stale by the first confirmation.
    second = _confirm(session_id, ["name.english_surname"])
    assert second["code"] == "COMMITTED"
    assert get_state(session_id)["values"]["name.english_surname"] == "Kiran"


def test_confirm_requires_a_requires_confirmation_candidate() -> None:
    session_id = _filling_session()
    with connect() as db:
        db.execute(
            "INSERT INTO field_candidates(session_id,field_id,value_json,"
            "status,source_turn_id,created_revision) VALUES(?,?,?,?,?,?)",
            (session_id, "residence.pin", '"560068"', "candidate", "t", 0),
        )
    result = _confirm(session_id, ["residence.pin"])
    assert result["code"] == "NO_CANDIDATES"
    assert get_state(session_id)["values"] == {}


# 8. Low-risk values commit directly.
def test_low_risk_email_commits_directly() -> None:
    session_id = _filling_session()
    result = _propose(
        session_id,
        [
            {
                "field_id": "contact.email",
                "value": "ravi dot kiran at gmail dot com",
            }
        ],
    )
    assert result["code"] == "COMMITTED"
    assert result["committed"][0]["value"] == "ravi.kiran@gmail.com"
    assert result["needs_confirmation"] == []
    assert get_state(session_id)["values"]["contact.email"] == (
        "ravi.kiran@gmail.com"
    )


# 9. "okay" never confirms a candidate unless a confirmation was asked.
def test_okay_while_awaiting_export_approval_does_not_confirm() -> None:
    session_id = _filling_session()
    _propose(
        session_id, [{"field_id": "name.english_first_middle", "value": "Ravi"}]
    )
    engine.set_awaiting(session_id, "export_approval")
    result = _say(session_id, "okay")
    state = result["state"]
    assert state["values"] == {}
    assert state["candidates"]["name.english_first_middle"]["status"] == (
        "requires_confirmation"
    )
    assert state["awaiting"] == "export_approval"


def test_okay_while_awaiting_confirmation_asks_again() -> None:
    session_id = _filling_session()
    _propose(
        session_id, [{"field_id": "name.english_first_middle", "value": "Ravi"}]
    )
    result = _say(session_id, "okay")
    assert result["state"]["values"] == {}
    assert "yes or no" in result["reply"]
    assert "R-A-V-I" in result["reply"]
    assert result["state"]["awaiting"] == "confirm:name.english_first_middle"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("yes", "yes"),
        ("Yes.", "yes"),
        ("correct", "yes"),
        ("right", "yes"),
        ("haan", "yes"),
        ("haan ji", "yes"),
        ("sahi hai", "yes"),
        ("theek hai", "yes"),
        ("bilkul", "yes"),
        ("Yes, confirmed.", "yes"),
        ("Confirmed.", "yes"),
        ("I confirm", "yes"),
        ("I don't confirm", "unclear"),
        ("no", "no"),
        ("nahi", "no"),
        ("galat", "no"),
        ("wrong", "no"),
        ("no, it's Ravi", "no"),
        ("okay", "unclear"),
        ("hmm", "unclear"),
        ("yes but wrong spelling", "unclear"),
        ("what is Form 6", "unclear"),
    ],
)
def test_interpret_confirmation(text: str, expected: str) -> None:
    assert confirmation.interpret_confirmation(text) == expected


def test_a_question_while_awaiting_keeps_the_candidate() -> None:
    session_id = _filling_session()
    _propose(
        session_id, [{"field_id": "name.english_first_middle", "value": "Ravi"}]
    )
    result = _say(session_id, "Is Aadhaar compulsory?")
    assert result["state"]["values"] == {}
    assert "name.english_first_middle" in result["state"]["candidates"]
    assert result["state"]["awaiting"] == "confirm:name.english_first_middle"


# 10. Official-language spelling proposal.
def _confirm_state(session_id: str, state_name: str) -> None:
    _propose(
        session_id, [{"field_id": "constituency.state_ut", "value": state_name}]
    )
    assert (
        _confirm(session_id, ["constituency.state_ut"])["code"] == "COMMITTED"
    )


def test_transliteration_is_proposed_then_confirmed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str]] = []

    def fake(text: str, target: str) -> str:
        calls.append((text, target))
        return "रवि"

    monkeypatch.setattr(confirmation, "transliterate_name", fake)
    session_id = _filling_session()
    _confirm_state(session_id, "Maharashtra")
    _propose(
        session_id, [{"field_id": "name.english_first_middle", "value": "Ravi"}]
    )
    result = _say(session_id, "yes")
    assert calls == [("Ravi", "mr-IN")]
    state = result["state"]
    assert state["values"]["name.english_first_middle"] == "Ravi"
    candidate = state["candidates"]["name.local_first_middle"]
    assert candidate["status"] == "requires_confirmation"
    assert candidate["value"] == "रवि"
    assert "name.local_first_middle" not in state["values"]
    proposed = next(
        e
        for e in result["ui_events"]
        if e["type"] == "transliteration_proposed"
    )
    assert proposed["source_field_id"] == "name.english_first_middle"
    assert proposed["field_id"] == "name.local_first_middle"
    assert proposed["script"] == "devanagari"
    assert proposed["value"] == "रवि"
    assert any(
        e["type"] == "field_confirmation_needed"
        and e["field_id"] == "name.local_first_middle"
        for e in result["ui_events"]
    )
    assert state["awaiting"] == "confirm:name.local_first_middle"
    confirmed = _say(session_id, "yes")
    assert confirmed["state"]["values"]["name.local_first_middle"] == ("रवि")
    assert len(calls) == 1


def test_transliteration_without_a_key_is_manual_not_an_error() -> None:
    # conftest removes SARVAM_API_KEY, so there is no provider.
    session_id = _filling_session()
    _confirm_state(session_id, "Maharashtra")
    _propose(
        session_id, [{"field_id": "name.english_first_middle", "value": "Ravi"}]
    )
    result = _say(session_id, "yes")
    state = result["state"]
    assert state["values"]["name.english_first_middle"] == "Ravi"
    assert _status(state, "name.local_first_middle") == "manually_required"
    assert "official language" in result["reply"]
    assert "name.local_first_middle" not in state["values"]
    # The reply asks the next field, so awaiting points at it.
    assert state["awaiting"] == f"field:{engine.next_field(state['values'])}"
    assert engine.next_field(state["values"]) != "name.local_first_middle"


def test_transliteration_for_an_unsupported_state_is_manual(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*_args: Any) -> str:
        raise AssertionError("no provider call for an unsupported state")

    monkeypatch.setattr(confirmation, "transliterate_name", fail)
    session_id = _filling_session()
    _confirm_state(session_id, "Goa")
    _propose(
        session_id, [{"field_id": "name.english_first_middle", "value": "Ravi"}]
    )
    result = _say(session_id, "yes")
    assert _status(result["state"], "name.local_first_middle") == (
        "manually_required"
    )


def test_rejected_transliteration_becomes_manual(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(confirmation, "transliterate_name", lambda *_: "रवि")
    session_id = _filling_session()
    _confirm_state(session_id, "Bihar")
    _propose(
        session_id, [{"field_id": "name.english_first_middle", "value": "Ravi"}]
    )
    _say(session_id, "yes")
    result = _say(session_id, "no")
    state = result["state"]
    assert _status(state, "name.local_first_middle") == "manually_required"
    assert "name.local_first_middle" not in state["values"]
    assert "official language" in result["reply"]


def test_transliteration_calls_sarvam_rest_with_a_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent: dict[str, Any] = {}

    class _Response:

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, str]:
            return {"transliterated_text": "रवि"}

    def fake_post(url: str, **kwargs: Any) -> _Response:
        sent.update(url=url, **kwargs)
        return _Response()

    monkeypatch.setattr(
        confirmation,
        "settings",
        dataclasses.replace(confirmation.settings, sarvam_api_key="secret"),
    )
    monkeypatch.setattr(confirmation.httpx, "post", fake_post)
    assert confirmation.transliterate_name("Ravi", "hi-IN") == "रवि"
    assert sent["url"] == "https://api.sarvam.ai/transliterate"
    assert sent["headers"] == {"api-subscription-key": "secret"}
    assert sent["json"] == {
        "input": "Ravi",
        "source_language_code": "en-IN",
        "target_language_code": "hi-IN",
    }
    assert sent["timeout"] == 3.0


def test_transliteration_failure_returns_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*_args: Any, **_kwargs: Any) -> None:
        raise confirmation.httpx.ConnectTimeout("slow")

    monkeypatch.setattr(
        confirmation,
        "settings",
        dataclasses.replace(confirmation.settings, sarvam_api_key="secret"),
    )
    monkeypatch.setattr(confirmation.httpx, "post", boom)
    assert confirmation.transliterate_name("Ravi", "hi-IN") is None
    assert confirmation.transliterate_name("", "hi-IN") is None


def test_state_script_table() -> None:
    assert confirmation.official_script("Uttar Pradesh") == (
        "hi-IN",
        "devanagari",
    )
    assert confirmation.official_script(" karnataka ")[0] == "kn-IN"
    assert confirmation.official_script("Goa") is None
    assert confirmation.official_script(None) is None


# Spellbacks.
def test_spellbacks() -> None:
    assert "R-A-V-I K-I-R-A-N" in confirmation.spellback(
        "name.english_first_middle", "Ravi Kiran"
    )
    assert confirmation.spellback("dob.date", "2007-06-08") == "8 June 2007"
    assert confirmation.spellback("dob.date", "2007-06-08", "hinglish") == (
        "8 June, do hazaar saat"
    )
    assert confirmation.spellback("residence.pin", "560068") == (
        "five six zero, zero six eight"
    )
    assert confirmation.spellback("contact.phone", "9876543210").count(",") == 2
    assert confirmation.spellback(
        "relative.relationship_type", "legal_guardian"
    ) == ("legal guardian")


# Lifecycle and statuses.
def test_commit_path_clears_the_pending_clarification() -> None:
    session_id = _filling_session()
    engine.clarify_pending(
        session_id,
        {
            "field_id": "residence.tehsil",
            "kind": "unclear_audio",
            "heard": {},
            "options": [],
        },
        turn_id="c",
    )
    _propose(session_id, [{"field_id": "residence.tehsil", "value": "Anekal"}])
    with connect() as db:
        pending = db.execute(
            "SELECT pending_clarification_json FROM sessions WHERE id=?",
            (session_id,),
        ).fetchone()[0]
    assert pending is None


def test_field_status_uses_the_contract_enum() -> None:
    session_id = _filling_session("dob.date")
    _say(session_id, "eight June")
    _propose(session_id, [{"field_id": "residence.tehsil", "value": "Anekal"}])
    _propose(
        session_id, [{"field_id": "name.english_first_middle", "value": "Ravi"}]
    )
    _propose(session_id, [{"field_id": "residence.pin", "value": "12"}])
    engine.skip_field(
        session_id,
        "contact.email",
        turn_id="s",
        expected_revision=get_state(session_id)["revision"],
        idempotency_key="skip",
    )
    state = get_state(session_id)
    allowed = {
        "unfilled",
        "candidate",
        "requires_confirmation",
        "confirmed",
        "invalid",
        "not_applicable",
        "manually_required",
    }
    assert {f["status"] for f in state["form"]["fields"]} <= allowed
    assert _status(state, "residence.tehsil") == "confirmed"
    assert (
        _status(state, "name.english_first_middle") == "requires_confirmation"
    )
    assert _status(state, "dob.date") == "candidate"
    # A value that fails the check is never written (validate before write).
    assert _status(state, "residence.pin") == "unfilled"
    assert _status(state, "contact.email") == "not_applicable"
    assert _status(state, "aadhaar.choice") == "manually_required"
    assert _status(state, "residence.house") == "unfilled"


def test_newer_proposal_supersedes_the_candidate() -> None:
    session_id = _filling_session()
    _propose(session_id, [{"field_id": "residence.house", "value": "12"}])
    second = _propose(
        session_id, [{"field_id": "residence.house", "value": "14"}]
    )
    cleared = [
        e for e in second["ui_events"] if e["type"] == "candidate_cleared"
    ]
    assert cleared[0]["reason"] == "superseded"
    assert (
        get_state(session_id)["candidates"]["residence.house"]["value"] == "14"
    )


def test_clarification_events_and_reject_event() -> None:
    session_id = _filling_session()
    result = _propose(session_id, [{"field_id": "dob.date", "value": "8 June"}])
    assert result["code"] == "CLARIFICATION_NEEDED"
    assert result["clarifications"][0]["kind"] == "missing_part"
    event = result["ui_events"][0]
    assert event["type"] == "clarification_needed"
    assert event["heard"] == {"day": 8, "month": 6}
    rejected = engine.reject_candidates(session_id, ["dob.date"], turn_id="r")
    assert rejected["ui_events"][0]["reason"] == "rejected"
    assert "dob.date" not in get_state(session_id)["candidates"]


def test_hinglish_style_replies() -> None:
    session_id = _filling_session()
    result = engine.propose_updates(
        session_id,
        [{"field_id": "dob.date", "value": "2007-06-08"}],
        turn_id="h",
        expected_revision=0,
        idempotency_key="h",
        style="hinglish",
    )
    assert (
        result["needs_confirmation"][0]["spellback"] == "8 June, do hazaar saat"
    )


# Acceptance.
_SAMPLES = {
    "pin": "560068",
    "date": "2001-06-08",
    "phone": "9876543210",
    "email": "a@b.co",
    "name": "Ravi",
    "month_year": "2020-03",
    "state": "Karnataka",
}


def _needs_readback(field: domain.Field) -> bool:
    """High-risk fields read back before saving (a one-option field is not)."""
    return (
        field.risk == "high"
        and not field.manual_only
        and not (field.options and len(field.options) == 1)
    )


def test_no_high_risk_field_reaches_field_values_without_confirmation() -> None:
    session_id = _filling_session()
    high = [f for f in domain.FIELDS if _needs_readback(f)]
    assert high
    updates = [
        {
            "field_id": f.field_id,
            "value": f.options[0]
            if f.options
            else _SAMPLES.get(f.kind, "Sample"),
        }
        for f in high
    ]
    result = _propose(session_id, updates)
    assert result["committed"] == []
    state = get_state(session_id)
    assert not set(state["values"]) & {f.field_id for f in high}
    assert {f.field_id for f in high} <= set(state["candidates"])
    for field in high:
        assert state["candidates"][field.field_id]["status"] == (
            "requires_confirmation"
        )
    # Only a confirmation turn moves them into field_values.
    committed = _confirm(session_id, [f.field_id for f in high])
    assert {c["field_id"] for c in committed["committed"]} == {
        f.field_id for f in high
    }


# S§8.5 style journey in text mode on the deterministic path.
def test_spoken_journey_in_text_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(confirmation, "transliterate_name", lambda *_: "रवि")
    session_id = _filling_session()
    steps = [
        ("Karnataka", "constituency.state_ut", "Karnataka"),
    ]
    for text, field_id, value in steps:
        turn = _say(session_id, text)
        assert field_id in turn["state"]["candidates"]
        assert field_id not in turn["state"]["values"]
        assert _say(session_id, "yes")["state"]["values"][field_id] == value
    turn = _say(session_id, "Bengaluru South")
    assert turn["state"]["active_field"] == (
        "constituency.assembly_constituency_name"
    )
    _say(session_id, "yes")
    turn = _say(session_id, "my name is Ravi Kiran")
    assert set(turn["state"]["candidates"]) >= {
        "name.english_first_middle",
        "name.english_surname",
    }
    assert "R-A-V-I" in turn["reply"] and "K-I-R-A-N" in turn["reply"]
    turn = _say(session_id, "yes")
    assert turn["state"]["values"]["name.english_surname"] == "Kiran"
    assert "name.local_first_middle" in turn["state"]["candidates"]
    turn = _say(session_id, "yes")
    assert turn["state"]["values"]["name.local_first_middle"]
    state = get_state(session_id)
    assert all(
        item["status"] != "requires_confirmation"
        for item in state["candidates"].values()
    )


# ---- Review fixes -------------------------------------------------------
def _agent_ctx(session_id: str, message: str) -> TurnContext:
    key = _key()
    return TurnContext(
        session_id=session_id,
        message=message,
        turn_id=key,
        idempotency_key=key,
        expected_revision=get_state(session_id)["revision"],
    )


def _agent_tool(ctx: TurnContext, name: str, **args: Any) -> dict[str, Any]:
    by_name = {t.name: t for t in tools.make_tools(ctx)}
    return json.loads(by_name[name].invoke(args))


def test_b1_a_candidate_cannot_be_confirmed_in_its_own_turn() -> None:
    session_id = _filling_session()
    # The user heard "Kumar" earlier; the model now proposes "Sharma".
    _propose(
        session_id, [{"field_id": "name.english_surname", "value": "Kumar"}]
    )
    ctx = _agent_ctx(session_id, "yes")
    state = tools.new_turn_state(ctx)
    by_name = {t.name: t for t in tools.make_tools(ctx, state)}
    proposed = json.loads(
        by_name["propose_field_values"].invoke(
            {
                "updates": [
                    {"field_id": "name.english_surname", "value": "Sharma"}
                ]
            }
        )
    )
    assert proposed["code"] == "FIELD_REQUIRES_CONFIRMATION"
    confirmed = json.loads(
        by_name["confirm_field_values"].invoke(
            {"field_ids": ["name.english_surname"]}
        )
    )
    assert confirmed["ok"] is False
    assert confirmed["code"] == "NOT_READ_BACK"
    state = get_state(session_id)
    assert "name.english_surname" not in state["values"]
    assert state["candidates"]["name.english_surname"]["value"] == "Sharma"


def test_b1_engine_refuses_same_turn_confirmation() -> None:
    session_id = _filling_session()
    result = engine.propose_updates(
        session_id,
        [{"field_id": "name.english_surname", "value": "Sharma"}],
        turn_id="same",
        expected_revision=0,
        idempotency_key="same-1",
    )
    assert result["code"] == "FIELD_REQUIRES_CONFIRMATION"
    confirmed = engine.confirm_candidates(
        session_id,
        ["name.english_surname"],
        turn_id="same",
        expected_revision=0,
        idempotency_key="same-2",
    )
    assert confirmed["code"] == "NOT_READ_BACK" and not confirmed["ok"]
    assert get_state(session_id)["values"] == {}


def test_b2_agent_confirm_needs_a_yes_in_the_message() -> None:
    session_id = _filling_session()
    _propose(session_id, [{"field_id": "dob.date", "value": "2007-06-08"}])
    refused = _agent_tool(
        _agent_ctx(session_id, "actually my DOB is 9 June 2007"),
        "confirm_field_values",
        field_ids=["dob.date"],
    )
    assert refused["ok"] is False and refused["code"] == "NOT_CONFIRMED"
    assert get_state(session_id)["values"] == {}
    accepted = _agent_tool(
        _agent_ctx(session_id, "haan ji"),
        "confirm_field_values",
        field_ids=["dob.date"],
    )
    assert accepted["code"] == "COMMITTED"
    assert get_state(session_id)["values"]["dob.date"] == "2007-06-08"


def test_s3_unrelated_message_is_not_swallowed_by_a_clarification() -> None:
    session_id = _filling_session("dob.date")
    _say(session_id, "eight June")
    result = _say(session_id, "my email is a@b.co")
    state = result["state"]
    assert state["values"]["contact.email"] == "a@b.co"
    # The pending date question is still open.
    assert state["candidates"]["dob.date"]["ambiguity"]["heard"] == {
        "day": 8,
        "month": 6,
    }


def test_s4_no_surname_skips_the_optional_field() -> None:
    for text in ("no surname", "I don't have a surname", "surname nahi"):
        session_id = _filling_session()
        result = _say(session_id, text)
        state = result["state"]
        assert state["fields"]["name.english_surname"]["status"] == (
            "not_applicable"
        )
        assert "name.english_surname" not in state["candidates"]
    session_id = _filling_session()
    turn = _say(session_id, "my name is Ravi Kiran, no surname")
    assert (
        turn["state"]["candidates"]["name.english_first_middle"]["value"]
        == "Ravi Kiran"
    )
    assert turn["state"]["fields"]["name.english_surname"]["status"] == (
        "not_applicable"
    )


def test_s8_transliteration_when_the_state_is_confirmed_after_the_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        confirmation, "transliterate_name", lambda *_: "\u0930\u0935\u093f"
    )
    session_id = _filling_session()
    _propose(
        session_id, [{"field_id": "name.english_first_middle", "value": "Ravi"}]
    )
    assert _confirm(session_id, ["name.english_first_middle"])["ok"]
    # No state yet, so no proposal.
    assert "name.local_first_middle" not in get_state(session_id)["candidates"]
    _propose(session_id, [{"field_id": "constituency.state_ut", "value": "UP"}])
    result = _confirm(session_id, ["constituency.state_ut"])
    proposed = [
        e
        for e in result["ui_events"]
        if e["type"] == "transliteration_proposed"
    ]
    assert proposed and proposed[0]["lang"] == "hi-IN"
    assert proposed[0]["script"] == "devanagari"
    assert (
        get_state(session_id)["candidates"]["name.local_first_middle"]["status"]
        == "requires_confirmation"
    )


def test_s9_one_word_correction_targets_the_closest_candidate() -> None:
    session_id = _filling_session()
    _propose(
        session_id,
        [
            {"field_id": "name.english_first_middle", "value": "Ravi"},
            {"field_id": "name.english_surname", "value": "Kumar"},
        ],
    )
    result = _say(session_id, "no, Kumaar")
    candidates = result["state"]["candidates"]
    assert candidates["name.english_surname"]["value"] == "Kumaar"
    assert candidates["name.english_first_middle"]["value"] == "Ravi"
    # A word that matches neither is not guessed: the engine asks again.
    unclear = _say(session_id, "no, Zzzzzz")
    assert (
        unclear["state"]["candidates"]["name.english_surname"]["value"]
        == "Kumaar"
    )
    assert "yes or no" in unclear["reply"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("is it correct?", "unclear"),
        ("No. 12 MG Road", "unclear"),
        ("no, 12 MG Road", "no"),
        ("yes?", "yes"),
    ],
)
def test_interpret_confirmation_edge_cases(text: str, expected: str) -> None:
    assert confirmation.interpret_confirmation(text) == expected


def test_official_script_tolerates_abbreviations_and_punctuation() -> None:
    assert confirmation.official_script("U.P.")[0] == "hi-IN"
    assert confirmation.official_script("T.N.")[0] == "ta-IN"
    assert confirmation.official_script("WB")[0] == "bn-IN"
    assert confirmation.official_script("Tamil Nadu.")[0] == "ta-IN"
    assert confirmation.official_script("J&K") is None


def test_single_missing_digit_wording_is_singular() -> None:
    session_id = _filling_session("residence.pin")
    result = _say(session_id, "56006")
    assert "last digit" in result["reply"]
    assert "1 digits" not in result["reply"]


def test_transliteration_survives_a_malformed_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Response:

        def raise_for_status(self) -> None:
            return None

        def json(self) -> list[str]:
            return ["not", "a", "dict"]

    monkeypatch.setattr(
        confirmation,
        "settings",
        dataclasses.replace(confirmation.settings, sarvam_api_key="k"),
    )
    monkeypatch.setattr(
        confirmation.httpx, "post", lambda *_a, **_k: _Response()
    )
    assert confirmation.transliterate_name("Ravi", "hi-IN") is None


def _sample(field: domain.Field) -> str:
    if field.options:
        return field.options[0]
    return _SAMPLES.get(field.kind, "Sample")


def test_acceptance_every_high_risk_field_via_agent_tools() -> None:
    high = [f for f in domain.FIELDS if _needs_readback(f)]
    for field in high:
        session_id = _filling_session()
        # A full name, so a one-word name does not trigger the surname check.
        value = "Ravi Kumar" if field.kind == "name" else _sample(field)
        proposed = _agent_tool(
            _agent_ctx(session_id, value),
            "propose_field_values",
            updates=[{"field_id": field.field_id, "value": value}],
        )
        assert proposed["code"] == "FIELD_REQUIRES_CONFIRMATION", field.field_id
        assert field.field_id not in get_state(session_id)["values"]
        # Same-turn confirmation is refused and an unrelated message too.
        for message in ("actually something else", "hmm"):
            refused = _agent_tool(
                _agent_ctx(session_id, message),
                "confirm_field_values",
                field_ids=[field.field_id],
            )
            assert refused["ok"] is False, field.field_id
            assert field.field_id not in get_state(session_id)["values"]
        done = _agent_tool(
            _agent_ctx(session_id, "yes"),
            "confirm_field_values",
            field_ids=[field.field_id],
        )
        assert done["code"] == "COMMITTED", field.field_id
        assert field.field_id in get_state(session_id)["values"]


def test_acceptance_every_high_risk_field_via_deterministic_turns() -> None:
    high = [f for f in domain.FIELDS if _needs_readback(f)]
    for field in high:
        session_id = _filling_session()
        turn = _say(session_id, f"{field.field_id}={_sample(field)}")
        state = turn["state"]
        assert field.field_id not in state["values"], field.field_id
        assert state["candidates"][field.field_id]["status"] == (
            "requires_confirmation"
        )
        done = _say(session_id, "yes")
        assert field.field_id in done["state"]["values"], field.field_id


# ---- Final review fixes ------------------------------------------------
def _fake_script(text: str, _target: str) -> str:
    return "<" + text + ">"


def _local_session(monkeypatch: pytest.MonkeyPatch, state: str = "Bihar") -> str:
    monkeypatch.setattr(confirmation, "transliterate_name", _fake_script)
    session_id = _filling_session()
    _confirm_state(session_id, state)
    _propose(
        session_id, [{"field_id": "name.english_first_middle", "value": "Ravi"}]
    )
    result = _confirm(session_id, ["name.english_first_middle"])
    assert get_state(session_id)["candidates"]["name.local_first_middle"][
        "value"
    ] == "<Ravi>", result
    return session_id


def test_n1_changing_the_english_name_replaces_the_local_spelling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id = _local_session(monkeypatch)
    _propose(
        session_id, [{"field_id": "name.english_first_middle", "value": "Mohan"}]
    )
    result = _confirm(session_id, ["name.english_first_middle"])
    candidate = get_state(session_id)["candidates"]["name.local_first_middle"]
    assert candidate["value"] == "<Mohan>"
    assert candidate["status"] == "requires_confirmation"
    cleared = [e for e in result["ui_events"] if e["type"] == "candidate_cleared"]
    assert any(e["reason"] == "stale" for e in cleared)
    assert any(e["type"] == "transliteration_proposed" for e in result["ui_events"])


def test_n1_changing_the_state_drops_the_local_spelling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id = _local_session(monkeypatch)
    _propose(session_id, [{"field_id": "constituency.state_ut", "value": "Goa"}])
    result = _confirm(session_id, ["constituency.state_ut"])
    state = get_state(session_id)
    assert _status(state, "name.local_first_middle") == "manually_required"
    assert "name.local_first_middle" not in state["values"]
    assert any(e["type"] == "field_manual_required" for e in result["ui_events"])
    again = _confirm(session_id, ["name.local_first_middle"])
    assert again["code"] == "NO_CANDIDATES"
    assert "name.local_first_middle" not in get_state(session_id)["values"]


def test_n1_state_change_to_another_script_state_reproposes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id = _local_session(monkeypatch)
    _propose(
        session_id, [{"field_id": "constituency.state_ut", "value": "Karnataka"}]
    )
    result = _confirm(session_id, ["constituency.state_ut"])
    proposed = [
        e for e in result["ui_events"] if e["type"] == "transliteration_proposed"
    ]
    assert proposed and proposed[0]["lang"] == "kn-IN"


def test_skipped_surname_is_worded_as_skipped() -> None:
    session_id = _filling_session()
    result = _say(session_id, "no surname")
    assert "Skipped Surname in English" in result["reply"]
    assert "Saved" not in result["reply"]


def test_manual_marker_emits_an_event_without_a_key() -> None:
    session_id = _filling_session()
    _confirm_state(session_id, "Maharashtra")
    _propose(
        session_id, [{"field_id": "name.english_first_middle", "value": "Ravi"}]
    )
    result = _say(session_id, "yes")
    event = next(
        e for e in result["ui_events"] if e["type"] == "field_manual_required"
    )
    assert event["field_id"] == "name.local_first_middle"
    assert event["source_field_id"] == "name.english_first_middle"


def test_unrelated_answer_reasks_the_open_clarification() -> None:
    session_id = _filling_session("dob.date")
    _say(session_id, "eight June")
    result = _say(session_id, "my email is a@b.co")
    assert "Saved Email" in result["reply"]
    assert "year" in result["reply"]
    assert result["state"]["awaiting"] == "field:dob.date"


# 11. Validate before write: a failing value writes nothing.
def test_invalid_value_writes_nothing() -> None:
    session_id = _filling_session()
    before = get_state(session_id)
    events_before = len(engine.list_events(session_id))
    result = _propose(
        session_id, [{"field_id": "dob.date", "value": "31 February 2007"}]
    )
    assert not result["ok"]
    assert result["code"] == "INVALID"
    issue = result["invalid"][0]
    assert issue["field_id"] == "dob.date"
    assert issue["code"] == "DATE_NOT_REAL"
    assert issue["message"]
    assert issue["heard"] == "31 February 2007"
    assert result["ui_events"] == []
    state = get_state(session_id)
    assert state["values"] == before["values"]
    assert "dob.date" not in state["candidates"]
    assert state["revision"] == before["revision"]
    assert _status(state, "dob.date") == "unfilled"
    assert len(engine.list_events(session_id)) == events_before


# 12. A failing value leaves an existing confirmed value alone.
def test_invalid_value_keeps_confirmed_value() -> None:
    session_id = _filling_session()
    _propose(
        session_id, [{"field_id": "contact.email", "value": "ravi@example.com"}]
    )
    before = get_state(session_id)
    assert before["values"]["contact.email"] == "ravi@example.com"
    result = _propose(
        session_id, [{"field_id": "contact.email", "value": "not an email"}]
    )
    assert result["code"] == "INVALID"
    assert result["invalid"][0]["code"] == "EMAIL_INVALID"
    state = get_state(session_id)
    assert state["values"]["contact.email"] == "ravi@example.com"
    assert state["revision"] == before["revision"]
    assert "contact.email" not in state["candidates"]


# 13. Valid updates in the same call still commit.
def test_mixed_valid_and_invalid_updates() -> None:
    session_id = _filling_session()
    before = get_state(session_id)
    result = _propose(
        session_id,
        [
            {"field_id": "residence.tehsil", "value": "Anekal"},
            {"field_id": "dob.date", "value": "31 February 2007"},
        ],
    )
    assert result["code"] == "COMMITTED"
    assert [c["field_id"] for c in result["committed"]] == ["residence.tehsil"]
    assert [i["field_id"] for i in result["invalid"]] == ["dob.date"]
    state = get_state(session_id)
    assert state["revision"] == before["revision"] + 1
    assert state["values"]["residence.tehsil"] == "Anekal"
    assert "dob.date" not in state["values"]
    assert "dob.date" not in state["candidates"]


# ---- Natural confirmations, declaration and surname ----------------------
@pytest.mark.parametrize(
    "text",
    ["Yeah, go ahead.", "Yes, yes, yes.", "haan ji, aage badho", "Correct."],
)
def test_natural_agreement_is_a_yes(text: str) -> None:
    assert confirmation.interpret_confirmation(text) == "yes"


@pytest.mark.parametrize(
    ("text", "rest"),
    [
        ("Yeah, go ahead.", ""),
        ("Yeah, his name is Ravi Kumar.", "his name is Ravi Kumar."),
        ("Haan ji, mere pita ka naam Ravi hai", "mere pita ka naam Ravi hai"),
    ],
)
def test_split_affirmation_keeps_the_next_answer(text: str, rest: str) -> None:
    assert confirmation.split_affirmation(text) == rest


@pytest.mark.parametrize(
    "text",
    ["Yes but it is spelled differently", "no, Ravi", "okay", "hmm"],
)
def test_split_affirmation_refuses_corrections(text: str) -> None:
    assert confirmation.split_affirmation(text) is None


def test_yes_with_the_next_answer_confirms_and_returns_it() -> None:
    session_id = _filling_session()
    _propose(
        session_id,
        [{"field_id": "relative.relationship_type", "value": "father"}],
    )
    ctx = _agent_ctx(session_id, "Yeah, his name is Ravi Kumar.")
    done = _agent_tool(
        ctx, "confirm_field_values", field_ids=["relative.relationship_type"]
    )
    assert done["code"] == "COMMITTED"
    assert done["extra_answer"] == "his name is Ravi Kumar."


def test_yes_that_restates_a_name_is_a_correction() -> None:
    session_id = _filling_session()
    _propose(
        session_id,
        [{"field_id": "relative.name_english", "value": "Ravi Kumar"}],
    )
    field_ids = ["relative.name_english"]
    restated = _agent_tool(
        _agent_ctx(session_id, "Yes, Ravi Kumar Singh"),
        "confirm_field_values",
        field_ids=field_ids,
    )
    assert restated["code"] == "RESTATED_VALUE"
    repeated = _agent_tool(
        _agent_ctx(session_id, "Yes, Ravi Kumar is correct"),
        "confirm_field_values",
        field_ids=field_ids,
    )
    assert repeated["code"] == "COMMITTED"


def test_declaration_yes_is_saved_without_a_readback() -> None:
    session_id = _filling_session()
    field_id = "declaration.truthful_first_time_confirmation"
    result = _propose(session_id, [{"field_id": field_id, "value": "yes"}])
    assert [c["field_id"] for c in result["committed"]] == [field_id]
    refused = _propose(
        _filling_session(), [{"field_id": field_id, "value": "no I don't"}]
    )
    assert refused["committed"] == []


def test_one_word_relative_name_asks_for_a_surname_once() -> None:
    session_id = _filling_session()
    update = [{"field_id": "relative.name_english", "value": "Ravi"}]
    asked = _agent_tool(
        _agent_ctx(session_id, "Ravi"), "propose_field_values", updates=update
    )
    assert "surname_check" in asked
    assert asked["clarifications"][0]["heard"]["surname"] == ""
    assert "relative.name_english" not in get_state(session_id)["candidates"]
    # The user says there is no surname: the single name is now accepted.
    again = _agent_tool(
        _agent_ctx(session_id, "no surname"),
        "propose_field_values",
        updates=update,
    )
    assert again["code"] == "FIELD_REQUIRES_CONFIRMATION"
    assert "surname_check" not in again
