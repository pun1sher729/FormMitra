"""Cross-stream form-logic fixes: Devanagari answers, conditional fields."""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import pytest

from backend.app import confirmation
from backend.app import engine
from backend.app import extraction
from backend.app import normalizers
from backend.app import rag_agent
from backend.app.agent import controller
from backend.app.agent import prompt as prompt_lib
from backend.app.agent import tools
from backend.app.database import connect
from backend.app.database import initialize_database
from backend.app.domain import FIELD_MAP
from backend.app.engine import get_state
from backend.app.validators import next_field
from backend.app.validators import required_field_ids
from backend.app.validators import validate_values


@pytest.fixture(autouse=True)
def _database() -> None:
    initialize_database()


@pytest.fixture(autouse=True)
def _deterministic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        engine,
        "settings",
        dataclasses.replace(engine.settings, form_agent_enabled=False),
    )


_COUNTER = {"n": 0}


def _key() -> str:
    _COUNTER["n"] += 1
    return f"x{_COUNTER['n']}"


def _session() -> str:
    session_id = engine.create_session()["session_id"]
    engine.start_application(
        session_id,
        turn_id="start",
        idempotency_key="start",
        expected_revision=0,
        consent=True,
    )
    return session_id


def _rev(session_id: str) -> int:
    return int(get_state(session_id)["revision"])


def _propose(session_id: str, updates: list[dict[str, Any]]) -> dict[str, Any]:
    key = _key()
    return engine.propose_updates(
        session_id,
        updates,
        turn_id=key,
        expected_revision=_rev(session_id),
        idempotency_key=key,
    )


def _confirm(session_id: str, field_ids: list[str]) -> dict[str, Any]:
    key = _key()
    return engine.confirm_candidates(
        session_id,
        field_ids,
        turn_id=key,
        expected_revision=_rev(session_id),
        idempotency_key=key,
    )


def _set(session_id: str, field_id: str, value: Any) -> None:
    """Proposes a value and confirms it when it needs confirmation."""
    result = _propose(session_id, [{"field_id": field_id, "value": value}])
    if result["needs_confirmation"]:
        assert _confirm(session_id, [field_id])["code"] == "COMMITTED"
    else:
        assert result["code"] == "COMMITTED", result


def _say(session_id: str, text: str, language: Any = None) -> dict[str, Any]:
    key = _key()
    return engine.process_message(
        session_id,
        message=text,
        turn_id=key,
        idempotency_key=key,
        expected_revision=_rev(session_id),
        language=language,
    )


def _skip(session_id: str, field_id: str) -> dict[str, Any]:
    key = _key()
    return engine.skip_field(
        session_id,
        field_id,
        turn_id=key,
        expected_revision=_rev(session_id),
        idempotency_key=key,
    )


def _values(session_id: str) -> dict[str, Any]:
    return get_state(session_id)["values"]


# --- 1. Devanagari vocabulary ------------------------------------------------


@pytest.mark.parametrize(
    "text",
    ["हाँ", "हां", "हाँ सही है", "जी हाँ", "जी", "सही है", "ठीक है", "हाँ?"],
)
def test_devanagari_yes_is_accepted(text: str) -> None:
    assert confirmation.interpret_confirmation(text) == "yes"


@pytest.mark.parametrize("text", ["नहीं", "नही", "गलत", "नहीं, राम"])
def test_devanagari_no_is_a_refusal(text: str) -> None:
    assert confirmation.interpret_confirmation(text) == "no"


def test_devanagari_word_starting_like_no_is_not_a_refusal() -> None:
    assert confirmation.interpret_confirmation("नाम राम") == "unclear"
    assert confirmation.split_negation("नहीं, राम") == (True, "राम")


def test_devanagari_draft_consent_and_bare_yes() -> None:
    assert engine._is_explicit_draft_consent("हाँ शुरू करो")
    assert engine._is_explicit_draft_consent("मेरा ड्राफ्ट शुरू करो")
    assert engine._is_bare_affirmative("हाँ")
    assert engine._is_bare_affirmative("जी हाँ।")
    assert not engine._is_bare_affirmative("नहीं")


def test_devanagari_reset_phrase_and_negation() -> None:
    assert tools._is_explicit_reset("हाँ रीसेट")
    assert not tools._is_explicit_reset("नहीं हाँ रीसेट")


def test_devanagari_bare_answer_is_not_a_text_value() -> None:
    assert extraction.is_bare_answer("हाँ")
    assert extraction.is_bare_answer("नहीं")


def test_devanagari_yes_confirms_a_pending_name() -> None:
    session_id = _session()
    _propose(
        session_id, [{"field_id": "name.english_first_middle", "value": "Ravi"}]
    )
    result = _say(session_id, "हाँ")
    assert result["state"]["values"]["name.english_first_middle"] == "Ravi"


def test_devanagari_no_rejects_a_pending_name() -> None:
    session_id = _session()
    _propose(
        session_id, [{"field_id": "name.english_first_middle", "value": "Ravi"}]
    )
    result = _say(session_id, "नहीं")
    assert "name.english_first_middle" not in result["state"]["values"]
    assert "name.english_first_middle" not in result["state"]["candidates"]


@pytest.mark.parametrize(
    ("field_id", "text", "expected"),
    [
        ("gender.official_choice", "महिला", "female"),
        ("gender.official_choice", "पुरुष", "male"),
        ("photo.availability", "हाँ", "yes"),
        ("photo.availability", "नहीं", "no"),
        ("disability.declared", "हां", "yes"),
        ("contact.phone_belongs_to", "मेरा", "self"),
        ("contact.email_belongs_to", "रिश्तेदार", "relative"),
        ("relative.relationship_type", "पिता", "father"),
        ("relative.relationship_type", "माता", "mother"),
        ("relative.relationship_type", "पति", "husband"),
        ("dob.age_proof_type", "आधार कार्ड", "aadhaar_card"),
        ("dob.age_proof_type", "जन्म प्रमाण पत्र", "birth_certificate"),
        ("residence.proof_type", "बिजली का बिल", "utility_bill"),
        ("residence.proof_type", "पासबुक", "bank_or_post_passbook"),
        ("disability.category", "सुनने", "hearing_speech"),
    ],
)
def test_devanagari_enum_synonyms(
    field_id: str, text: str, expected: str
) -> None:
    result = normalizers.normalize_field(FIELD_MAP[field_id], text)
    assert result.error is None
    assert result.ambiguity is None
    assert result.value == expected


def test_devanagari_digits_work_for_pin_phone_and_date() -> None:
    pin = normalizers.normalize_field(FIELD_MAP["residence.pin"], "५६०००१")
    assert pin.value == "560001"
    phone = normalizers.normalize_field(
        FIELD_MAP["contact.phone"], "९८७६५४३२१०"
    )
    assert phone.value == "9876543210"
    born = normalizers.normalize_field(FIELD_MAP["dob.date"], "८/६/२००७")
    assert born.value == "2007-06-08"
    spoken = normalizers.normalize_field(FIELD_MAP["dob.date"], "८ जून २००७")
    assert spoken.value == "2007-06-08"
    assert normalizers.parse_spoken_number("१५") == 15


def test_devanagari_digit_words_make_a_pin() -> None:
    result = normalizers.normalize_field(
        FIELD_MAP["residence.pin"], "पांच छह शून्य शून्य शून्य एक"
    )
    assert result.value == "560001"


# --- 2. Conditionally required fields ---------------------------------------


def test_skip_of_conditionally_required_field_is_rejected() -> None:
    session_id = _session()
    _set(session_id, "family_member.present", "yes")
    result = _skip(session_id, "family_member.name")
    assert result["ok"] is False
    assert result["code"] == "FIELD_REQUIRED"
    assert "family_member.name" not in _values(session_id)


def test_skip_is_allowed_once_the_condition_no_longer_holds() -> None:
    session_id = _session()
    _set(session_id, "family_member.present", "no")
    result = _skip(session_id, "family_member.name")
    assert result["ok"] is True


def test_none_commit_for_required_if_field_is_rejected() -> None:
    session_id = _session()
    _set(session_id, "disability.declared", "yes")
    result = _propose(
        session_id, [{"field_id": "disability.category", "value": None}]
    )
    assert result["committed"] == []
    assert result["invalid"][0]["code"] == "FIELD_REQUIRED"


def test_none_value_counts_as_missing_for_required_if_fields() -> None:
    values = {"family_member.present": "yes", "family_member.name": None}
    codes = {
        (issue["field_id"], issue["code"]) for issue in validate_values(values)
    }
    assert ("family_member.name", "REQUIRED_MISSING") in codes
    filled = {
        field_id: "x"
        for field_id in required_field_ids(values)
        if field_id != "family_member.name"
    }
    assert next_field({**filled, **values}) == "family_member.name"


def test_skipped_optional_field_is_still_filled() -> None:
    values = {"contact.phone": None}
    codes = {issue["field_id"] for issue in validate_values(values)}
    assert "contact.phone_belongs_to" not in codes
    assert next_field(values) != "contact.phone"


def test_progress_does_not_count_none_for_required_if_field() -> None:
    session_id = _session()
    _set(session_id, "family_member.present", "yes")
    before = get_state(session_id)["progress"]
    with connect() as db:
        db.execute(
            "INSERT OR REPLACE INTO field_values(session_id,field_id,"
            "value_json,status,source_turn_id,updated_revision) "
            "VALUES(?,?,?,?,?,?)",
            (session_id, "family_member.name", "null", "not_applicable", "t", 1),
        )
    after = get_state(session_id)["progress"]
    assert after["complete"] == before["complete"]
    missing = engine.get_missing_requirements(session_id)["required_missing"]
    assert "family_member.name" in missing


def test_prompt_describes_conditional_fields_as_required_if() -> None:
    listing = prompt_lib.field_catalog()
    line = next(
        item for item in listing.splitlines() if "family_member.name" in item
    )
    assert "required if family_member.present == yes" in line
    assert "optional" not in line


# --- 3. Parent change clears dependents -------------------------------------


def test_changing_age_proof_clears_other_proof_name() -> None:
    session_id = _session()
    _set(session_id, "dob.age_proof_type", "other")
    _set(session_id, "dob.other_proof_name", "Ration card")
    assert _values(session_id)["dob.other_proof_name"] == "Ration card"
    _set(session_id, "dob.age_proof_type", "pan_card")
    assert "dob.other_proof_name" not in _values(session_id)
    assert "dob.other_proof_name" not in get_state(session_id)["candidates"]


def test_family_member_no_clears_details() -> None:
    session_id = _session()
    _set(session_id, "family_member.present", "yes")
    _set(session_id, "family_member.name", "Asha Rao")
    _set(session_id, "family_member.relationship", "sister")
    _set(session_id, "family_member.present", "no")
    values = _values(session_id)
    assert "family_member.name" not in values
    assert "family_member.relationship" not in values


def test_export_filters_inapplicable_values() -> None:
    session_id = _session()
    _set(session_id, "family_member.present", "no")
    # Simulate a stale row that bypassed the cleanup.
    with connect() as db:
        db.execute(
            "INSERT OR REPLACE INTO field_values(session_id,field_id,"
            "value_json,status,source_turn_id,updated_revision) "
            "VALUES(?,?,?,?,?,?)",
            (
                session_id,
                "family_member.name",
                json.dumps("Asha"),
                "confirmed",
                "t",
                1,
            ),
        )
    revision = _rev(session_id)
    with connect() as db:
        db.execute(
            "INSERT OR REPLACE INTO approvals(session_id,revision,"
            "validation_hash) VALUES(?,?,?)",
            (session_id, revision, "x"),
        )
        db.execute(
            "UPDATE sessions SET mode='DRAFT_APPROVED' WHERE id=?",
            (session_id,),
        )
    _, json_path = engine.render_documents(session_id, revision)[0], (
        engine.render_documents(session_id, revision)[1]
    )
    exported = json.loads(json_path.read_text(encoding="utf-8"))
    assert "family_member.name" not in exported["values"]
    assert exported["values"]["family_member.present"] == "no"


def test_pending_confirmation_on_hidden_field_is_dropped() -> None:
    session_id = _session()
    _set(session_id, "family_member.present", "yes")
    _propose(
        session_id, [{"field_id": "family_member.name", "value": "Asha Rao"}]
    )
    state = get_state(session_id)
    assert "family_member.name" in state["candidates"]
    engine.set_awaiting(session_id, "confirm:family_member.name")
    _set(session_id, "family_member.present", "no")
    state = get_state(session_id)
    assert "family_member.name" not in state["candidates"]
    assert state["awaiting"] != "confirm:family_member.name"
    assert not (state["awaiting"] or "").endswith("family_member.name")


def test_awaiting_field_that_becomes_hidden_is_repointed() -> None:
    session_id = _session()
    _set(session_id, "family_member.present", "yes")
    engine.set_awaiting(session_id, "field:family_member.name")
    _set(session_id, "family_member.present", "no")
    awaiting = get_state(session_id)["awaiting"] or ""
    assert awaiting != "field:family_member.name"


# --- 4. Stale official-language names ---------------------------------------


def test_english_name_correction_replans_official_language_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str]] = []

    def fake(text: str, target: str) -> str:
        calls.append((text, target))
        return {"Ravi": "रवि", "Rahul": "राहुल"}[text]

    monkeypatch.setattr(confirmation, "transliterate_name", fake)
    session_id = _session()
    _set(session_id, "constituency.state_ut", "Maharashtra")
    _propose(
        session_id, [{"field_id": "name.english_first_middle", "value": "Ravi"}]
    )
    _say(session_id, "yes")
    _say(session_id, "yes")
    assert _values(session_id)["name.local_first_middle"] == "रवि"

    _propose(
        session_id,
        [{"field_id": "name.english_first_middle", "value": "Rahul"}],
    )
    result = _say(session_id, "yes")
    assert calls[-1] == ("Rahul", "mr-IN")
    assert "name.local_first_middle" not in _values(session_id)
    candidate = result["state"]["candidates"]["name.local_first_middle"]
    assert candidate["value"] == "राहुल"
    confirmed = _say(session_id, "yes")
    assert confirmed["state"]["values"]["name.local_first_middle"] == "राहुल"


def test_state_correction_replans_official_language_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str]] = []

    def fake(text: str, target: str) -> str:
        calls.append((text, target))
        return "रवि" if target == "mr-IN" else "ரவி"

    monkeypatch.setattr(confirmation, "transliterate_name", fake)
    session_id = _session()
    _set(session_id, "constituency.state_ut", "Maharashtra")
    _propose(
        session_id, [{"field_id": "name.english_first_middle", "value": "Ravi"}]
    )
    _say(session_id, "yes")
    _say(session_id, "yes")
    assert _values(session_id)["name.local_first_middle"] == "रवि"

    _propose(
        session_id, [{"field_id": "constituency.state_ut", "value": "Kerala"}]
    )
    result = _say(session_id, "yes")
    assert calls[-1][1] == "ml-IN"
    assert "name.local_first_middle" not in _values(session_id)
    assert "name.local_first_middle" in result["state"]["candidates"]


# --- 5. Option answers containing FAQ words ---------------------------------


@pytest.mark.parametrize(
    ("active", "text"),
    [
        ("dob.age_proof_type", "aadhaar card"),
        ("residence.proof_type", "aadhaar card"),
        ("contact.phone_belongs_to", "relative"),
        ("contact.email_belongs_to", "relative"),
    ],
)
def test_option_answer_is_not_a_faq_question(active: str, text: str) -> None:
    assert not rag_agent.looks_like_form6_question(text, active)
    updates = extraction._extract_updates(text, active)
    assert [u["field_id"] for u in updates] == [active]


def test_real_questions_still_go_to_the_faq() -> None:
    assert rag_agent.looks_like_form6_question(
        "Can I use an aadhaar card?", "dob.age_proof_type"
    )
    assert rag_agent.looks_like_form6_question("aadhaar card", None)
    assert (
        extraction._extract_updates(
            "What documents do I need?", "dob.age_proof_type"
        )
        == []
    )


def test_aadhaar_card_answer_saves_age_proof_without_faq() -> None:
    session_id = _session()
    with connect() as db:
        db.execute(
            "UPDATE sessions SET active_field='dob.age_proof_type' WHERE id=?",
            (session_id,),
        )
    result = _say(session_id, "aadhaar card")
    candidates = result["state"]["candidates"]
    assert candidates["dob.age_proof_type"]["value"] == "aadhaar_card"
    assert result["agent_mode"] == "deterministic_form_engine"
    assert result["retrieved_chunk_ids"] == []


# --- 6. awaiting stays on the active field ----------------------------------


def test_deterministic_commit_keeps_awaiting_on_next_field() -> None:
    session_id = _session()
    with connect() as db:
        db.execute(
            "UPDATE sessions SET active_field='constituency.state_ut' "
            "WHERE id=?",
            (session_id,),
        )
    result = _say(session_id, "photo.availability=yes")
    state = result["state"]
    assert state["awaiting"] == f"field:{next_field(state['values'])}"


# --- 7. Hinglish fallbacks ---------------------------------------------------


def test_safe_reply_uses_hinglish_prompt_and_text() -> None:
    final = {"active_field": "residence.pin", "mode": "FILL"}
    state = tools.TurnState(max_steps=1, awaiting_at_start=None)
    english = controller._safe_reply(final, state, "english")
    hinglish = controller._safe_reply(final, state, "hinglish")
    assert english != hinglish
    assert FIELD_MAP["residence.pin"].prompt in english
    assert FIELD_MAP["residence.pin"].prompt not in hinglish
    assert controller._pending_prompt(final, "hinglish") != (
        FIELD_MAP["residence.pin"].prompt
    )


def test_clarification_question_uses_hinglish_prompt() -> None:
    ambiguity = {
        "field_id": "residence.pin",
        "kind": "unclear_audio",
        "heard": {},
        "options": [],
    }
    english = confirmation.clarification_question(ambiguity, "english")
    hinglish = confirmation.clarification_question(ambiguity, "hinglish")
    assert FIELD_MAP["residence.pin"].prompt in english
    assert FIELD_MAP["residence.pin"].prompt not in hinglish


def test_manual_notice_uses_hinglish_on_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(confirmation, "transliterate_name", lambda *_: "रवि")
    session_id = _session()
    _set(session_id, "constituency.state_ut", "Maharashtra")
    _propose(
        session_id, [{"field_id": "name.english_first_middle", "value": "Ravi"}]
    )
    _say(session_id, "yes")
    key = _key()
    with connect() as db:
        staged = engine._reject_in_tx(
            db,
            session_id,
            ["name.local_first_middle"],
            turn_id=key,
            style="hinglish",
        )
    assert staged.notices == [engine.reply("translit.manual", "hinglish")]


# --- 8. Nits ----------------------------------------------------------------


def test_future_date_of_birth_is_rejected() -> None:
    result = normalizers.normalize_field(FIELD_MAP["dob.date"], "2026-12-31")
    assert result.value is None
    assert result.code == "DOB_IN_FUTURE"


def test_commit_and_error_in_one_turn_mentions_both() -> None:
    session_id = _session()
    result = _say(session_id, "contact.email=ravi@example.com, residence.pin=12")
    assert result["changes"]
    assert result["errors"]
    assert result["errors"][0]["message"] in result["reply"]
    assert "email" in result["reply"].lower()


# --- 9. Paused sessions are not silently resumed -----------------------------


def test_commit_on_paused_session_is_rejected() -> None:
    session_id = _session()
    with connect() as db:
        db.execute(
            "UPDATE sessions SET mode='PAUSED',paused_from_mode='FILL' "
            "WHERE id=?",
            (session_id,),
        )
    result = _propose(
        session_id, [{"field_id": "photo.availability", "value": "yes"}]
    )
    assert result["ok"] is False
    assert result["code"] == "SESSION_PAUSED"
    state = get_state(session_id)
    assert state["mode"] == "PAUSED"
    assert "photo.availability" not in state["values"]
