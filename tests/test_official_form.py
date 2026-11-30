"""Tests for filling the official Form 6 PDF."""

from __future__ import annotations

import io

import pytest
from pypdf import PdfReader

from backend.app import official_form

VALUES = {
    "constituency.assembly_constituency_number": "12",
    "constituency.assembly_constituency_name": "Manavelly",
    "name.local_first_middle": "\u0baa\u0bcd\u0bb0\u0bbf\u0baf",
    "name.english_first_middle": "Priaranjan V",
    "relative.relationship_type": "father",
    "relative.name_english": "Vethanayagam",
    "contact.email": "priya@example.com",
    "gender.official_choice": "male",
    "dob.date": "2005-03-05",
    "dob.age_proof_type": "aadhaar_card",
    "residence.street": "Hospital Street",
    "residence.pin": "605007",
    "declaration.birthplace_town": "Puducherry",
    "declaration.ordinary_resident_since_month": "2006-04",
    "attestation.place": "Nearest Public Service Center",
}


def _pages(data: bytes) -> list[str]:
    return [page.extract_text() or "" for page in PdfReader(io.BytesIO(data)).pages]


def test_values_are_printed_on_the_official_pages() -> None:
    first, second = _pages(official_form.render_official_form(VALUES, 7))
    assert "Application Form for New Voters" in first
    for text in ("Manavelly", "priya@example.com", "Hospital Street", "605007"):
        assert text in first
    assert "DRAFT r7 - NOT OFFICIALLY SUBMITTED" in first
    assert all("DRAFT - NOT OFFICIALLY SUBMITTED" not in page for page in (first, second))
    assert "April 2006" in second
    assert "Nearest Public Service Center" in second
    # Indic names are left to the applicant: never drawn unshaped.
    assert VALUES["name.local_first_middle"] not in first


def test_a_changed_official_form_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(official_form, "template_sha256", lambda: "0" * 64)
    with pytest.raises(RuntimeError):
        official_form.render_official_form(VALUES, 1)


def test_left_for_applicant_lists_the_epic_only_with_a_family_member() -> None:
    assert not any("EPIC" in item for item in official_form.left_for_applicant({}))
    assert any(
        "EPIC" in item
        for item in official_form.left_for_applicant({"family_member.present": "yes"})
    )
