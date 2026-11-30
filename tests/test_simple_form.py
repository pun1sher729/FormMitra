"""Tests for the 11-question demo form template."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from pypdf import PdfReader

from backend.app import domain, simple_form

VALUES = {
    "name.english_first_middle": "Priya Ranjan",
    "gender.official_choice": "male",
    "dob.date": "2005-03-05",
    "relative.relationship_type": "father",
    "relative.name_english": "Vethanayagam",
    "residence.house": "42 Hospital Street",
    "residence.town_village": "Thavalakuppam",
    "residence.pin": "605007",
    "constituency.state_ut": "Puducherry",
    "constituency.assembly_constituency_name": "Manavelly",
    "declaration.truthful_first_time_confirmation": "confirmed",
}


def test_demo_form_has_eleven_numbered_questions_from_form_6() -> None:
    fields = domain.fields_for("simple")
    assert [field.item for field in fields] == [str(n) for n in range(1, 12)]
    assert {field.field_id for field in fields} == set(VALUES)
    assert all(field.field_id in {f.field_id for f in domain.ECI_FIELDS} for field in fields)
    with pytest.raises(ValueError):
        domain.fields_for("long")


def test_demo_form_pdf_is_one_page_with_the_answers() -> None:
    pages = PdfReader(io.BytesIO(simple_form.render(
        {**VALUES, "contact.phone": "9876543210"}, 3
    ))).pages
    assert len(pages) == 1
    text = pages[0].extract_text()
    for expected in ("PRIYA RANJAN", "05 / 03 / 2005", "MANAVELLY",
                     "Voter Registration", "DRAFT r3 - NOT OFFICIALLY SUBMITTED"):
        assert expected in text
    assert "Mobile" not in text
    assert "9876543210" not in text
    assert "98765 43210" not in text
    assert "DRAFT - NOT OFFICIALLY SUBMITTED" not in text
    assert "Paste a recent" not in text
    assert "passport-size" not in text


def test_demo_form_preview_has_no_photo_placeholder() -> None:
    background = simple_form.preview({}, {})["background"]
    assert not any(
        item["kind"] == "text" and "photograph" in item["text"]
        for item in background
    )
    assert not any(
        item["kind"] == "rect"
        and item["x"] == 470.0
        and item["y"] == 134.0
        for item in background
    )


def test_demo_form_preview_marks_unconfirmed_values() -> None:
    preview = simple_form.preview(
        {"residence.pin": "605007", "contact.phone": "9876543210"},
        {"gender.official_choice": "female", "contact.phone": "9123456780"},
    )
    assert preview["pages"] == [None] and preview["background"]
    statuses = {(m["field_id"], m["kind"], m["status"]) for m in preview["marks"]}
    assert statuses == {
        ("residence.pin", "text", "confirmed"),
        ("gender.official_choice", "tick", "candidate"),
    }
    regions = {r["field_id"]: r for r in preview["field_regions"]}
    assert set(regions) == set(VALUES)
    for mark in preview["marks"]:
        region = regions[mark["field_id"]]
        points = [(mark["x"], mark["y"])] if mark["kind"] == "text" else mark["points"]
        assert all(
            region["x"] <= x <= region["x"] + region["width"]
            and region["y"] <= y <= region["y"] + region["height"]
            for x, y in points
        )


def test_demo_form_spacing_has_no_large_gap_before_footer() -> None:
    preview = simple_form.preview({}, {})
    background = preview["background"]
    signature = next(
        item for item in background
        if item["kind"] == "text"
        and item["text"] == "Signature or left thumb impression"
    )
    footer_rule = max(
        item["y"] for item in background if item["kind"] == "line"
    )
    assert 0 < footer_rule - signature["y"] <= 72
    regions = sorted(preview["field_regions"], key=lambda region: region["y"])
    assert all(
        current["y"] + current["height"] < following["y"]
        for current, following in zip(regions, regions[1:])
    )


_FLOW = textwrap.dedent(
    """
    import io, json, sys
    from fastapi.testclient import TestClient
    from pypdf import PdfReader
    from backend.app.main import app

    values = json.loads(sys.argv[1])
    def body(revision, key, **extra):
        return {"turn_id": key, "idempotency_key": key, "expected_revision": revision, **extra}
    with TestClient(app) as client:
        sid = client.post("/api/sessions").json()["session_id"]
        client.post(f"/api/sessions/{sid}/consent-start", json=body(0, "s", consent=True))
        def revision():
            return client.get(f"/api/sessions/{sid}").json()["revision"]
        def highlights():
            response = client.get(f"/api/sessions/{sid}/form-preview")
            assert response.status_code == 200
            return [r["field_id"] for r in response.json()["highlights"]]
        focus = [highlights()]
        name = values.pop("name.english_first_middle")
        client.post(f"/api/sessions/{sid}/messages", json=body(revision(), "name", message=f"name.english_first_middle={name}"))
        focus.append(highlights())
        focus.append(highlights())
        client.post(f"/api/sessions/{sid}/messages", json=body(revision(), "name-yes", message="yes"))
        focus.append(highlights())
        text = "; ".join(f"{k}={v}" for k, v in values.items())
        client.post(f"/api/sessions/{sid}/messages", json=body(revision(), "fill", message=text))
        client.post(f"/api/sessions/{sid}/messages", json=body(revision(), "yes", message="yes"))
        state = client.get(f"/api/sessions/{sid}").json()
        review = client.post(f"/api/sessions/{sid}/review", json=body(revision(), "r")).json()
        focus.append(highlights())
        client.post(f"/api/sessions/{sid}/approve-export", json=body(revision(), "a", approved=True))
        pdf = client.get(f"/api/sessions/{sid}/draft.pdf")
        print(json.dumps({
            "fields": len(state["form"]["fields"]),
            "progress": state["progress"],
            "can_approve": review["can_approve"],
            "issues": [i["code"] for i in review["issues"]],
            "pages": len(PdfReader(io.BytesIO(pdf.content)).pages),
            "text": PdfReader(io.BytesIO(pdf.content)).pages[0].extract_text(),
            "focus": focus,
        }))
    """
)


def test_demo_form_end_to_end(tmp_path: Path) -> None:
    env = {
        **os.environ,
        "FORM_TEMPLATE": "simple",
        "DATABASE_URL": f"sqlite:///{(tmp_path / 'demo.sqlite3').as_posix()}",
    }
    root = Path(__file__).resolve().parents[1]
    run = subprocess.run(
        [sys.executable, "-c", _FLOW, json.dumps(VALUES)],
        capture_output=True, text=True, env=env, cwd=root, timeout=120, check=True,
    )
    result = json.loads(run.stdout.strip().splitlines()[-1])
    assert result["fields"] == 11
    assert result["progress"]["complete"] == result["progress"]["required"] == 11
    assert result["can_approve"] is True
    assert "AADHAAR_MANUAL" not in result["issues"]
    assert result["pages"] == 1
    assert "VETHANAYAGAM" in result["text"]
    assert result["focus"] == [
        ["name.english_first_middle"],
        ["name.english_first_middle"],
        ["name.english_first_middle"],
        ["gender.official_choice"],
        [],
    ]
