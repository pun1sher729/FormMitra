"""Tests for stream 03: Form 6 schema, next question and validation."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from backend.app import domain, engine, replies, validators
from backend.app.database import connect, initialize_database
from backend.app.engine import create_session, get_state, start_application
from backend.app.normalizers import normalize_value

_SAMPLES = {
    "pin": "560068",
    "date": "2001-06-08",
    "phone": "9876543210",
    "state": "Karnataka",
    "month_year": "2020-03",
}


@pytest.fixture(autouse=True)
def _database() -> None:
    initialize_database()


def _sample(field: domain.Field) -> str:
    if field.options:
        return field.options[0]
    return _SAMPLES.get(field.kind, "Sample")


def _required_values() -> dict[str, Any]:
    return {
        f.field_id: _sample(f)
        for f in domain.FIELDS
        if f.required and not f.manual_only
    }


def _freeze(monkeypatch: pytest.MonkeyPatch, today: date) -> None:
    monkeypatch.setattr(validators, "_today", lambda: today)


def _codes(issues: list[dict[str, Any]]) -> list[str]:
    return [issue["code"] for issue in issues]


def _age_issues(dob: str) -> list[dict[str, Any]]:
    return [
        issue
        for issue in validators.validate_values({"dob.date": dob})
        if issue["code"].startswith("AGE_")
    ]


# 1. Qualifying-date boundaries.
@pytest.mark.parametrize(
    ("today", "dob", "expected"),
    [
        # Turns 18 the day after a qualifying date.
        (date(2026, 3, 31), "2008-04-02", "AGE_ELIGIBLE_FROM_LATER_DATE"),
        (date(2026, 4, 1), "2008-04-02", "AGE_ELIGIBLE_FROM_LATER_DATE"),
        (date(2026, 4, 2), "2008-04-02", None),
        # Turns 18 on a qualifying date.
        (date(2026, 3, 31), "2008-04-01", None),
        (date(2026, 4, 1), "2008-04-01", None),
        (date(2026, 4, 2), "2008-04-01", None),
        # Turns 18 the day before a qualifying date.
        (date(2026, 6, 30), "2008-06-30", None),
        (date(2026, 7, 1), "2008-06-30", None),
        # More than 12 months from any qualifying date: a warning.
        (date(2026, 3, 31), "2010-01-01", "AGE_BELOW_MINIMUM"),
        (date(2026, 3, 31), "2030-01-01", "AGE_BELOW_MINIMUM"),
    ],
)
def test_qualifying_date_boundaries(
    monkeypatch: pytest.MonkeyPatch,
    today: date,
    dob: str,
    expected: str | None,
) -> None:
    _freeze(monkeypatch, today)
    issues = _age_issues(dob)
    assert _codes(issues) == ([expected] if expected else [])


def test_age_issues_are_never_blocking_and_carry_a_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _freeze(monkeypatch, date(2026, 3, 31))
    (warning,) = _age_issues("2012-01-01")
    assert warning["level"] == "warning"
    assert warning["needs_official_verification"] is True
    assert warning["source"]["url"]
    (info,) = _age_issues("2008-04-02")
    assert info["level"] == "info"
    assert "2026-07-01" in info["message"]
    assert "official verification applies" in info["message"]


def test_qualifying_dates_file_is_sourced() -> None:
    config = validators.qualifying_config()
    assert config["qualifying_dates"] == ["01-01", "04-01", "07-01", "10-01"]
    assert config["minimum_age"] == 18
    assert config["source"]["url"] and config["source"]["checked"]
    assert "advance_application_min_age" not in config


# 2. required_if.
def test_other_proof_without_a_name_blocks_and_with_a_name_clears() -> None:
    values = _required_values()
    values["dob.age_proof_type"] = "other"
    values["residence.proof_type"] = "other"
    blocking = {
        issue["field_id"]: issue["code"]
        for issue in validators.validate_values(values)
        if issue["level"] == "blocking"
    }
    assert blocking == {
        "dob.other_proof_name": "OTHER_PROOF_DETAILS_MISSING",
        "residence.other_proof_name": "OTHER_PROOF_DETAILS_MISSING",
    }
    values["dob.other_proof_name"] = "Ration card"
    values["residence.other_proof_name"] = "Hostel letter"
    assert not [
        issue
        for issue in validators.validate_values(values)
        if issue["level"] == "blocking"
    ]


def test_other_proof_name_is_not_asked_for_a_listed_proof() -> None:
    values = _required_values()
    required = validators.required_field_ids(values)
    assert "dob.other_proof_name" not in required
    values["dob.age_proof_type"] = "other"
    assert "dob.other_proof_name" in validators.required_field_ids(values)


def test_contact_ownership_is_required_only_with_a_contact() -> None:
    values = _required_values()
    assert "contact.phone_belongs_to" not in validators.required_field_ids(
        values
    )
    values["contact.phone"] = "9876543210"
    values["contact.email"] = "a@b.co"
    issues = validators.validate_values(values)
    missing = {
        issue["field_id"]
        for issue in issues
        if issue["code"] == "REQUIRED_MISSING"
    }
    assert missing == {"contact.phone_belongs_to", "contact.email_belongs_to"}


def test_required_if_ignores_unconfirmed_references() -> None:
    values = {"contact.phone": "9876543210"}
    statuses = {"contact.phone": "requires_confirmation"}
    assert "contact.phone_belongs_to" not in validators.required_field_ids(
        values, statuses
    )


# 3. Disability opt-out.
def test_disability_opt_out_asks_no_dependants() -> None:
    values = _required_values()
    values["family_member.present"] = "no"
    assert validators.next_field(values) == "disability.declared"
    values["disability.declared"] = "no"
    assert validators.next_field(values) is None
    required = validators.required_field_ids(values)
    assert not [f for f in required if f.startswith("disability.")]
    assert not [
        issue
        for issue in validators.validate_values(values)
        if issue["level"] == "blocking"
    ]


def test_skipped_opt_in_questions_are_not_asked_again() -> None:
    values = _required_values()
    values["disability.declared"] = None
    values["family_member.present"] = None
    assert validators.next_field(values) is None
    statuses = {key: "confirmed" for key in values}
    statuses["disability.declared"] = "not_applicable"
    statuses["family_member.present"] = "not_applicable"
    assert validators.next_field(values, statuses) is None


def test_disability_yes_asks_category_then_other_description() -> None:
    values = _required_values()
    values["family_member.present"] = "no"
    values["disability.declared"] = "yes"
    assert validators.next_field(values) == "disability.category"
    values["disability.category"] = "other"
    assert validators.next_field(values) == "disability.other_description"
    values["disability.other_description"] = "Low vision"
    assert validators.next_field(values) is None


def test_family_member_yes_asks_name_and_relationship() -> None:
    values = _required_values()
    values["disability.declared"] = "no"
    values["family_member.present"] = "yes"
    assert validators.next_field(values) == "family_member.name"
    values["family_member.name"] = "Asha Kiran"
    assert validators.next_field(values) == "family_member.relationship"


# 4. EPIC is never asked.
def test_family_member_epic_is_manual_and_never_asked() -> None:
    epic = domain.FIELD_MAP["family_member.epic_reference"]
    assert epic.manual_only and not epic.required
    values = _required_values()
    values["disability.declared"] = "no"
    values["family_member.present"] = "yes"
    values["family_member.name"] = "Asha Kiran"
    values["family_member.relationship"] = "mother"
    assert validators.next_field(values) is None
    assert "family_member.epic_reference" not in (
        validators.required_field_ids(values)
    )
    manual = [
        issue["field_id"]
        for issue in validators.validate_values(values)
        if issue["level"] == "manual"
    ]
    assert "family_member.epic_reference" in manual
    session_id = create_session()["session_id"]
    assert "family_member.epic_reference" in (
        engine.get_missing_requirements(session_id)["manual_actions"]
    )


# 5. Prior registration blocks review.
def test_prior_registration_conflict_blocks() -> None:
    values = _required_values()
    issues = validators.validate_values(values, {"previously_enrolled": True})
    assert "PRIOR_REGISTRATION_CONFLICT" in _codes(issues)
    clear = validators.validate_values(values, {"previously_enrolled": False})
    assert "PRIOR_REGISTRATION_CONFLICT" not in _codes(clear)


def _reviewed_session() -> tuple[str, int]:
    session_id = create_session()["session_id"]
    start_application(
        session_id,
        turn_id="start",
        idempotency_key="start",
        expected_revision=0,
        consent=True,
    )
    engine.propose_updates(
        session_id,
        [
            {"field_id": key, "value": value}
            for key, value in _required_values().items()
        ],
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
    return session_id, get_state(session_id)["revision"]


def test_prior_registration_conflict_blocks_review_in_the_engine() -> None:
    session_id, revision = _reviewed_session()
    with connect() as db:
        db.execute(
            "UPDATE sessions SET triage_json=? WHERE id=?",
            ('{"previously_enrolled": true}', session_id),
        )
    review = engine.prepare_review(
        session_id,
        turn_id="r",
        idempotency_key="review",
        expected_revision=revision,
    )
    assert review["can_approve"] is False
    assert "PRIOR_REGISTRATION_CONFLICT" in _codes(review["issues"])
    assert get_state(session_id)["mode"] == "FILL"
    engine.delete_session(session_id)


def test_review_catches_missing_fields_and_lists_manual_tasks() -> None:
    session_id = create_session()["session_id"]
    start_application(
        session_id,
        turn_id="start",
        idempotency_key="start",
        expected_revision=0,
        consent=True,
    )
    review = engine.prepare_review(
        session_id,
        turn_id="r",
        idempotency_key="review",
        expected_revision=get_state(session_id)["revision"],
    )
    codes = _codes(review["issues"])
    (event,) = review["ui_events"]
    assert event["type"] == "validation_issue"
    assert event["issues"] == review["issues"]
    assert set(event) == {"type", "issues"}
    assert all(
        {"level", "field_id", "message"} <= set(issue)
        for issue in event["issues"]
    )
    assert review["can_approve"] is False
    assert "REQUIRED_MISSING" in codes
    assert {"AADHAAR_MANUAL", "SIGNATURE_MANUAL", "ATTACHMENTS_REQUIRED"} <= (
        set(codes)
    )
    engine.delete_session(session_id)


# 6. Schema metadata.
def test_every_field_has_group_kind_risk_and_source_page() -> None:
    for field in domain.FIELDS:
        assert field.group, field.field_id
        assert field.kind, field.field_id
        assert field.risk in ("high", "low"), field.field_id
        assert field.source_page in (1, 2), field.field_id
        assert field.source_section, field.field_id
        public = field.public()
        for key in ("group", "kind", "risk", "source_page", "source_section"):
            assert public[key], (field.field_id, key)


def test_new_form_6_fields_exist_with_the_specified_shape() -> None:
    fields = domain.FIELD_MAP
    assert fields["declaration.ordinary_resident_since_month"].kind == (
        "month_year"
    )
    assert fields["contact.phone_belongs_to"].options == ("self", "relative")
    assert fields["contact.phone_belongs_to"].required_if == "contact.phone"
    assert fields["dob.other_proof_name"].required_if == (
        "dob.age_proof_type == other"
    )
    assert fields["disability.declared"].options == ("yes", "no", "prefer_not")
    assert fields["family_member.name"].risk == "high"
    assert fields["name.local_surname"].kind == "name"
    assert fields["relative.name_local"].kind == "name"
    assert not fields["constituency.assembly_constituency_number"].required
    assert not fields["attestation.date"].required
    # An option that is not in the official list is never invented.
    assert fields["disability.category"].options[:2] == (
        "locomotive",
        "visual",
    )


def test_required_if_with_an_unknown_reference_fails() -> None:
    with pytest.raises(ValueError, match="unknown field"):
        domain.parse_required_if("no.such_field")
    with pytest.raises(ValueError, match="unknown field"):
        domain.parse_required_if("no.such_field == yes")
    with pytest.raises(ValueError, match="not valid"):
        domain.parse_required_if("contact.phone_belongs_to == cousin")
    assert domain.parse_required_if("contact.phone") == ("contact.phone", None)
    assert domain.parse_required_if("dob.age_proof_type == other") == (
        "dob.age_proof_type",
        "other",
    )
    for field in domain.FIELDS:
        if field.required_if:
            domain.parse_required_if(field.required_if)


def test_fields_are_in_official_form_order() -> None:
    ids = [f.field_id for f in domain.FIELDS]
    order = [
        "constituency.state_ut",
        "name.local_first_middle",
        "name.english_first_middle",
        "relative.relationship_type",
        "relative.name_english",
        "contact.phone",
        "contact.email",
        "aadhaar.choice",
        "gender.official_choice",
        "dob.date",
        "dob.age_proof_type",
        "residence.house",
        "residence.pin",
        "residence.proof_type",
        "disability.declared",
        "family_member.present",
        "declaration.birthplace_town",
        "attestation.place",
        "attestation.requires_manual_signature",
    ]
    assert [ids.index(field_id) for field_id in order] == sorted(
        ids.index(field_id) for field_id in order
    )
    groups: list[str] = []
    for field in domain.FIELDS:
        if not groups or groups[-1] != field.group:
            groups.append(field.group)
    assert len(groups) == len(set(groups))


# 7. next_field follows the official order and stays short.
def test_next_field_follows_the_official_order() -> None:
    values: dict[str, Any] = {}
    asked: list[str] = []
    while (field_id := validators.next_field(values)) is not None:
        assert field_id not in asked
        asked.append(field_id)
        field = domain.FIELD_MAP[field_id]
        values[field_id] = "no" if field_id in validators.OPT_IN_FIELDS else (
            _sample(field)
        )
    ids = [f.field_id for f in domain.FIELDS]
    assert [ids.index(field_id) for field_id in asked[:-2]] == sorted(
        ids.index(field_id) for field_id in asked[:-2]
    )
    assert asked[-2:] == ["disability.declared", "family_member.present"]
    assert len(asked) <= 25


def test_next_field_without_optional_questions_stops_at_required() -> None:
    values = _required_values()
    assert validators.next_field(values, include_optional=False) is None
    assert validators.next_field(values) == "disability.declared"


# 8. Declaration text.
def test_form_definition_includes_the_declaration_text() -> None:
    definition = domain.form_definition()
    declaration = definition["declaration_text"]
    assert declaration["text"].startswith("I HEREBY DECLARE")
    assert "Section 31" in declaration["text"]
    assert declaration["source_page"] == 2
    assert declaration["source_url"] == domain.OFFICIAL_FORM_URL
    assert {"group", "required_if", "source_section"} <= set(
        definition["fields"][0]
    )


# States.
def test_states_and_uts_list_and_variants() -> None:
    assert len(domain.STATES_AND_UTS) == 36
    assert len(set(domain.STATES_AND_UTS)) == 36
    assert domain.canonical_state("UP") == "Uttar Pradesh"
    assert domain.canonical_state("tamilnadu") == "Tamil Nadu"
    assert domain.canonical_state("Orissa") == "Odisha"
    assert domain.canonical_state("J&K") == "Jammu and Kashmir"
    assert domain.canonical_state("Bengaluru") is None


def test_state_fields_reject_a_city_and_accept_variants() -> None:
    assert normalize_value("residence.state_ut", "UP") == "Uttar Pradesh"
    assert normalize_value("constituency.state_ut", "I live in Kerala") == (
        "Kerala"
    )
    with pytest.raises(ValueError):
        normalize_value("residence.state_ut", "Bengaluru")


def test_state_mismatch_uses_canonical_names() -> None:
    same = validators.validate_values(
        {"constituency.state_ut": "UP", "residence.state_ut": "Uttar Pradesh"}
    )
    assert "STATE_MISMATCH" not in _codes(same)
    different = validators.validate_values(
        {"constituency.state_ut": "Goa", "residence.state_ut": "Kerala"}
    )
    assert "STATE_MISMATCH" in _codes(different)


def test_birthplace_state_unknown_is_a_warning() -> None:
    issues = validators.validate_values(
        {"declaration.birthplace_state": "Atlantis"}
    )
    (issue,) = [i for i in issues if i["code"] == "BIRTHPLACE_STATE_UNKNOWN"]
    assert issue["level"] == "warning"
    ok = validators.validate_values(
        {"declaration.birthplace_state": "Karnataka"}
    )
    assert "BIRTHPLACE_STATE_UNKNOWN" not in _codes(ok)


def test_local_name_unconfirmed_warns_until_confirmed_or_skipped() -> None:
    values = {"name.english_first_middle": "Ravi"}
    assert "LOCAL_NAME_UNCONFIRMED" in _codes(
        validators.validate_values(values)
    )
    values["name.local_first_middle"] = "रवि"
    assert "LOCAL_NAME_UNCONFIRMED" not in _codes(
        validators.validate_values(values)
    )


# Normalizers and prompts for the new kinds.
def test_new_enum_and_percent_answers_normalize() -> None:
    assert normalize_value("disability.category", "deaf and dumb") == (
        "hearing_speech"
    )
    assert normalize_value("disability.declared", "prefer not to say") == (
        "prefer_not"
    )
    assert normalize_value("contact.phone_belongs_to", "myself") == "self"
    assert normalize_value("disability.percent", "40 percent") == "40"
    with pytest.raises(ValueError):
        normalize_value("disability.percent", "140")


def test_every_field_has_a_hinglish_prompt() -> None:
    for field in domain.FIELDS:
        assert field.field_id in replies.FIELD_PROMPTS_HI, field.field_id
        assert replies.field_prompt(field.field_id, "hinglish")
    assert replies.field_prompt("disability.declared", "hinglish") != (
        replies.field_prompt("disability.declared")
    )
    for field in domain.FIELDS:
        for style in ("english", "hinglish"):
            assert "submit" not in replies.field_prompt(
                field.field_id, style
            ).casefold()


# Missing-requirements groups and rendering.
def test_missing_requirements_lists_the_attachment_checklist() -> None:
    session_id = create_session()["session_id"]
    missing = engine.get_missing_requirements(session_id)
    assert [item["field_id"] for item in missing["attachment_checklist"]] == [
        "dob.age_proof_type",
        "residence.proof_type",
        "photo.availability",
    ]
    assert "dob.other_proof_name" not in missing["optional_missing"]
    assert "disability.percent" not in missing["optional_missing"]
    assert "constituency.assembly_constituency_number" in (
        missing["optional_missing"]
    )


def test_export_renders_groups_declaration_and_checklist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id, revision = _reviewed_session()
    review = engine.prepare_review(
        session_id,
        turn_id="r",
        idempotency_key="review",
        expected_revision=revision,
    )
    assert review["can_approve"] is True
    engine.approve_export(
        session_id,
        turn_id="a",
        idempotency_key="approve",
        expected_revision=revision,
        approved=True,
    )
    from pypdf import PdfReader

    pdf = PdfReader(engine.document_path(session_id, "pdf"))
    assert len(pdf.pages) == 2  # Only the filled official form.
    assert "DECLARATION" in pdf.pages[1].extract_text()
    exported = json.loads(
        Path(engine.document_path(session_id, "json")).read_text("utf-8")
    )
    assert exported["declaration_text"]["text"].startswith("I HEREBY")
    assert len(exported["attachment_checklist"]) == 3
    assert "ATTACHMENTS_REQUIRED" in _codes(exported["validation_issues"])
    engine.delete_session(session_id)


def test_state_exposes_group_and_required_if_for_the_frontend() -> None:
    session_id = create_session()["session_id"]
    fields = {f["key"]: f for f in get_state(session_id)["form"]["fields"]}
    assert fields["dob.other_proof_name"]["group"] == "Birth"
    assert fields["dob.other_proof_name"]["required_if"] == (
        "dob.age_proof_type == other"
    )
    assert fields["dob.other_proof_name"]["required"] is False
    assert fields["dob.date"]["required"] is True
    assert fields["dob.date"]["official_item"] == "7(a)"
    engine.delete_session(session_id)
