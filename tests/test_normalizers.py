"""Table-driven tests for the stream 02 normalizers and self-corrections."""

from __future__ import annotations

from typing import Any

import pytest

from backend.app import domain
from backend.app.extraction import resolve_self_corrections
from backend.app.normalizers import NORMALIZERS, normalize_field, normalize_value


def _norm(field_id: str, text: str, heard: dict[str, Any] | None = None):
    return normalize_field(domain.FIELD_MAP[field_id], text, heard)


@pytest.mark.parametrize(
    "text",
    [
        "8 June 2007",
        "8th of June 2007",
        "June 8 2007",
        "eight June two thousand seven",
        "aath June do hazaar saat",
        "08/06/2007",
        "2007-06-08",
        "eight June two thousand and seven",
        "8 Jun 2007",
    ],
)
def test_date_accepts_spoken_and_written_forms(text: str) -> None:
    result = _norm("dob.date", text)
    assert result.value == "2007-06-08", result
    assert result.ambiguity is None and result.error is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("twenty five june nineteen ninety five", "1995-06-25"),
        ("1 January 2000", "2000-01-01"),
        ("eight June twenty fifteen", "2015-06-08"),
        ("12/01/2001", "2001-01-12"),
    ],
)
def test_date_year_grammar_and_dd_mm_convention(
    text: str, expected: str
) -> None:
    assert _norm("dob.date", text).value == expected


@pytest.mark.parametrize(
    "text", ["31 February 2000", "30/02/2001", "32 June 2001", "banana"]
)
def test_invalid_dates_are_errors_never_values(text: str) -> None:
    result = _norm("dob.date", text)
    assert result.value is None
    assert result.error or result.ambiguity


@pytest.mark.parametrize(
    ("text", "heard"),
    [
        ("eight June", {"day": 8, "month": 6}),
        ("June 2007", {"month": 6, "year": 2007}),
        ("2007", {"year": 2007}),
    ],
)
def test_date_missing_part_is_an_ambiguity_with_heard(
    text: str, heard: dict[str, int]
) -> None:
    result = _norm("dob.date", text)
    assert result.value is None
    assert result.ambiguity["kind"] == "missing_part"
    assert result.ambiguity["heard"] == heard
    assert result.ambiguity["field_id"] == "dob.date"


def test_date_two_years_without_correction_is_conflicting() -> None:
    for text in (
        "8 June 2015 or 2016",
        "eight June twenty fifteen sixteen",
    ):
        result = _norm("dob.date", text)
        assert result.value is None
        assert result.ambiguity["kind"] == "conflicting_values"
        assert result.ambiguity["options"] == [2015, 2016]


def test_date_merges_with_heard_parts() -> None:
    result = _norm("dob.date", "2015", {"day": 8, "month": 6})
    assert result.value == "2015-06-08"


@pytest.mark.parametrize(
    "text",
    ["March 2020", "since March twenty twenty", "03/2020", "2020-03"],
)
def test_month_year(text: str) -> None:
    result = NORMALIZERS["month_year"](text)
    assert result.value == "2020-03"


def test_month_year_missing_month() -> None:
    result = NORMALIZERS["month_year"]("2020")
    assert result.ambiguity["kind"] == "missing_part"


@pytest.mark.parametrize(
    "text",
    [
        "560068",
        "560 068",
        "five six zero zero six eight",
        "560 zero 68",
        "five six oh oh six eight",
        "paanch chhe shunya shunya chhe aath",
        "my pin code is 560068",
    ],
)
def test_pin_digit_grammar(text: str) -> None:
    assert _norm("residence.pin", text).value == "560068"


def test_pin_double_digits() -> None:
    assert _norm("residence.pin", "double six oh one two three").value == (
        "660123"
    )
    assert _norm("residence.pin", "triple five one two three").value == (
        "555123"
    )


@pytest.mark.parametrize("digits", ["56006", "5600688", "5600"])
def test_pin_digit_count_off_by_one_or_two_is_an_ambiguity(
    digits: str,
) -> None:
    result = _norm("residence.pin", digits)
    assert result.value is None
    assert result.ambiguity["kind"] == "digit_count"
    assert result.ambiguity["heard"]["digits"] == digits


def test_pin_far_off_or_leading_zero_is_an_error() -> None:
    assert _norm("residence.pin", "12").error
    assert _norm("residence.pin", "056006").error


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("9876543210", "9876543210"),
        ("+91 98765 43210", "9876543210"),
        ("09876543210", "9876543210"),
        ("nine eight seven six five four three two one zero", "9876543210"),
        ("nau aath saat chhe paanch char teen do ek shunya", "9876543210"),
    ],
)
def test_phone(text: str, expected: str) -> None:
    assert _norm("contact.phone", text).value == expected


def test_phone_errors_and_ambiguity() -> None:
    assert _norm("contact.phone", "1234567890").error  # must start 6-9
    short = _norm("contact.phone", "987654321")
    assert short.ambiguity["kind"] == "digit_count"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("my name is ravi kiran", "Ravi Kiran"),
        ("mera naam Ravi Kiran hai", "Ravi Kiran"),
        ("R. K. Rao", "R. K. Rao"),
        ("  ravi   kiran ", "Ravi Kiran"),
        ("D'Souza", "D'Souza"),
    ],
)
def test_name(text: str, expected: str) -> None:
    assert _norm("name.english_first_middle", text).value == expected


def test_name_rejects_digits_and_blank() -> None:
    assert _norm("name.english_first_middle", "Ravi 2").error
    assert _norm("name.english_first_middle", "my name is").error


@pytest.mark.parametrize(
    ("field_id", "text", "expected"),
    [
        ("relative.relationship_type", "papa", "father"),
        ("relative.relationship_type", "pita ji", "father"),
        ("relative.relationship_type", "mummy", "mother"),
        ("relative.relationship_type", "maa", "mother"),
        ("relative.relationship_type", "legal guardian", "legal_guardian"),
        ("gender.official_choice", "transgender", "third_gender"),
        ("gender.official_choice", "third gender", "third_gender"),
        ("photo.availability", "haan", "yes"),
        ("photo.availability", "yes", "yes"),
        ("photo.availability", "nahi", "no"),
        ("dob.age_proof_type", "my passport", "indian_passport"),
        ("residence.proof_type", "rent agreement", "registered_rent_lease"),
    ],
)
def test_enum_synonyms(field_id: str, text: str, expected: str) -> None:
    assert _norm(field_id, text).value == expected


def test_enum_unknown_is_an_error_and_two_matches_conflict() -> None:
    assert _norm("gender.official_choice", "purple").error
    both = _norm("relative.relationship_type", "father or mother")
    assert both.ambiguity["kind"] == "conflicting_values"
    assert both.ambiguity["options"] == ["father", "mother"]


def test_email() -> None:
    assert _norm("contact.email", "ravi dot kiran at gmail dot com").value == (
        "ravi.kiran@gmail.com"
    )
    assert _norm("contact.email", "Ravi@Example.com").value == (
        "ravi@example.com"
    )
    assert _norm("contact.email", "not an email").error


@pytest.mark.parametrize(
    "text", ["560[noise]68", "Ravi …", "Ravi [unclear] Kiran"]
)
def test_unclear_audio_marker_is_an_ambiguity(text: str) -> None:
    for field_id in ("residence.pin", "name.english_first_middle"):
        result = _norm(field_id, text)
        assert result.value is None
        assert result.ambiguity["kind"] == "unclear_audio"


def test_text_kind_and_legacy_normalize_value() -> None:
    assert normalize_value("residence.house", "  42  B ") == "42 B"
    assert normalize_value("residence.pin", "560 068") == "560068"
    with pytest.raises(ValueError):
        normalize_value("residence.pin", "12")
    with pytest.raises(ValueError):
        normalize_value("dob.date", "8 June")  # ambiguity is not a value
    with pytest.raises(ValueError):
        normalize_value("nope.field", "x")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Ravi Kumar, no, Ravi Kiran", "Ravi Kiran"),
        ("2015 — sorry — 2016", "2016"),
        (
            "eight June twenty sixteen, sorry, fifteen",
            "eight June twenty fifteen",
        ),
        ("Ravi Kumar, actually Ravi Kiran", "Ravi Kiran"),
        ("Ravi Kumar, matlab Ravi Kiran", "Ravi Kiran"),
        ("I live at Matlab Nagar", "I live at Matlab Nagar"),
        ("Rather", "Rather"),
        ("Ravi Rather", "Ravi Rather"),
        ("Actually Street", "Actually Street"),
        ("Ravi Kumar, nahi, Ravi Kiran", "Ravi Kiran"),
        ("I have no surname", "I have no surname"),
        ("Ravi Kiran", "Ravi Kiran"),
    ],
)
def test_resolve_self_corrections(text: str, expected: str) -> None:
    assert resolve_self_corrections(text) == expected
