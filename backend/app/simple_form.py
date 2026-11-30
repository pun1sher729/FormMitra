"""The one-page demo form: eleven questions, simplified from ECI Form 6.

The form is drawn from code: `_template()` lists its boxes and labels, and
`layout()` places the answers in those boxes. The PDF and the browser
preview both draw the same items, so they always match. Coordinates are in
PDF points from the top left of the page.
"""

from __future__ import annotations

import io
from typing import Any

from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas

from .domain import SIMPLE_DECLARATION_TEXT
from .official_form import (
    PAGE_HEIGHT,
    PAGE_WIDTH,
    _date_parts,
    _Marks,
    _present,
    draft_marks,
    draw_items,
)

LEFT, RIGHT = 40.0, 572.0
BOX_X = 196.0
BOX_HEIGHT = 22.0
ABOUT_RIGHT = 456.0
VALUE_SIZE = 10.5
FOREST, INK_TEXT, MUTED, RULE = "#174D3C", "#1D2A25", "#667069", "#B9BDB4"
REGULAR, BOLD = "Helvetica", "Helvetica-Bold"

# Text boxes: field id to (top, right edge, number, label).
_BOXES = {
    "name.english_first_middle": (156.0, ABOUT_RIGHT, "1", "Full name"),
    "dob.date": (216.0, 330.0, "3", "Date of birth"),
    "relative.name_english": (316.0, RIGHT, "5", "Relative's full name"),
    "residence.house": (372.0, RIGHT, "6", "House and street"),
    "residence.town_village": (416.0, RIGHT, "7", "Town or city"),
    "residence.pin": (460.0, 300.0, "8", "PIN code"),
    "constituency.state_ut": (504.0, RIGHT, "9", "State or Union Territory"),
    "constituency.assembly_constituency_name": (
        548.0, RIGHT, "10", "Assembly constituency",
    ),
}
# Tick-box rows: field id to (top, number, label, [(option, x, caption)]).
_CHOICES = {
    "gender.official_choice": (186.0, "2", "Gender", (
        ("male", BOX_X, "Male"),
        ("female", 266.0, "Female"),
        ("third_gender", 344.0, "Third gender"),
    )),
    "relative.relationship_type": (286.0, "4", "Relative", (
        ("father", BOX_X, "Father"),
        ("mother", 262.0, "Mother"),
        ("husband", 330.0, "Husband"),
        ("wife", 404.0, "Wife"),
        ("legal_guardian", 460.0, "Guardian / Guru"),
    )),
}
_SECTIONS = (
    (146.0, "About you", ABOUT_RIGHT),
    (276.0, "Relative", RIGHT),
    (362.0, "Address", RIGHT),
    (594.0, "Declaration", RIGHT),
)
_TICK = 12.0
_DECLARATION_BOX = (LEFT, 606.0)
_SIGNATURE_LINE_Y = 704.0


def _item(kind: str, **item: Any) -> dict[str, Any]:
    return {"kind": kind, "page": 0, **item}


def _text(x: float, y: float, text: str, size: float = 9.5, **style: Any) -> dict[str, Any]:
    return _item(
        "text", x=x, y=y, text=text, size=size,
        font=style.get("font", REGULAR), color=style.get("color", INK_TEXT),
        anchor=style.get("anchor", "start"),
    )


def _rect(x: float, y: float, width: float, height: float, **style: Any) -> dict[str, Any]:
    return _item("rect", x=x, y=y, width=width, height=height, **style)


def _row_label(top: float, number: str, label: str) -> list[dict[str, Any]]:
    baseline = top + 15
    return [
        _text(LEFT, baseline, number, font=BOLD, color=FOREST),
        _text(LEFT + 18, baseline, label),
    ]


def _template() -> list[dict[str, Any]]:
    """The blank form: header, sections, boxes, declaration and signature."""
    items = [
        _rect(LEFT, 36.0, RIGHT - LEFT, 62.0, fill=FOREST),
        _text(LEFT + 16, 62.0, "Voter Registration - New Voter", 18.0, font=BOLD, color="#FFFFFF"),
        _text(LEFT + 16, 82.0, "Simplified demo form based on ECI Form 6", 9.5, color="#DCE9DC"),
        _text(RIGHT - 16, 62.0, "FormMitra", 11.0, font=BOLD, color="#FFFFFF", anchor="end"),
        _text(RIGHT - 16, 82.0, "Not an official form - not submitted", 8.5, color="#DCE9DC", anchor="end"),
        _text(LEFT, 120.0, "Write in capital letters. Tick one box where options are given.", 9.0, color=MUTED),
    ]
    for baseline, title, right in _SECTIONS:
        items.append(_text(LEFT, baseline, title.upper(), 10.0, font=BOLD, color=FOREST))
        items.append(_item("line", x0=LEFT, x1=right, y=baseline + 5, color=RULE, line_width=0.8))
    for top, right, number, label in _BOXES.values():
        items += _row_label(top, number, label)
        items.append(_rect(BOX_X, top, right - BOX_X, BOX_HEIGHT, stroke=RULE))
    items.append(_text(340.0, 231.0, "DD / MM / YYYY", 8.0, color=MUTED))
    for top, number, label, options in _CHOICES.values():
        items += _row_label(top, number, label)
        for _, x, caption in options:
            items.append(_rect(x, top + 5, _TICK, _TICK, stroke=INK_TEXT))
            items.append(_text(x + _TICK + 5, top + 15, caption))
    x, top = _DECLARATION_BOX
    items.append(_rect(x, top, _TICK, _TICK, stroke=INK_TEXT))
    items.append(_text(x + 18, top + 10, "11", font=BOLD, color=FOREST))
    lines = simpleSplit(SIMPLE_DECLARATION_TEXT, REGULAR, 9.5, RIGHT - LEFT - 36)
    for index, line in enumerate(lines):
        items.append(_text(LEFT + 36, top + 10 + index * 13, line))
    for x0, x1, caption in (
        (LEFT, 200.0, "Place"),
        (220.0, 340.0, "Date"),
        (372.0, RIGHT, "Signature or left thumb impression"),
    ):
        items.append(_item("line", x0=x0, x1=x1, y=_SIGNATURE_LINE_Y, color=INK_TEXT, line_width=0.7))
        items.append(_text(x0, _SIGNATURE_LINE_Y + 13, caption, 8.5, color=MUTED))
    items.append(_item("line", x0=LEFT, x1=RIGHT, y=778.0, color=RULE, line_width=0.6))
    items.append(_text(
        PAGE_WIDTH / 2, 794.0,
        "Demo draft prepared with FormMitra. This is not an Election Commission of India form.",
        8.0, color=MUTED, anchor="middle",
    ))
    items.append(_text(
        PAGE_WIDTH / 2, 806.0,
        "To register, apply on the official portal: voters.eci.gov.in",
        8.0, color=MUTED, anchor="middle",
    ))
    return items


def _display(field_id: str, value: str) -> str:
    if field_id == "dob.date" and (parts := _date_parts(value)):
        return " / ".join(parts)
    return value.upper()


def _place(marks: _Marks, values: dict[str, Any], field_id: str) -> None:
    value = _present(values, field_id)
    if value is None:
        return
    if field_id in _BOXES:
        top, right, _, _ = _BOXES[field_id]
        marks.text(_display(field_id, value), (BOX_X + 7, top + 15.5, right - 6), VALUE_SIZE)
    elif field_id in _CHOICES:
        top, _, _, options = _CHOICES[field_id]
        chosen = "legal_guardian" if value == "guru" else value
        for option, x, _ in options:
            if option == chosen:
                marks.tick((0, x, top + 5, x + _TICK, top + 5 + _TICK))
    elif field_id == "declaration.truthful_first_time_confirmation" and value == "confirmed":
        x, top = _DECLARATION_BOX
        marks.tick((0, x, top, x + _TICK, top + _TICK))


def layout(
    values: dict[str, Any], candidates: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Marks for the answers; candidates are values awaiting the user's yes."""
    marks = _Marks()
    merged = {**values, **(candidates or {})}
    for field_id in merged:
        marks.field_id = field_id
        marks.status = "candidate" if field_id in (candidates or {}) else "confirmed"
        marks.page = 0
        _place(marks, merged, field_id)
    return marks.items


def left_for_applicant(_values: dict[str, Any]) -> list[str]:
    """What the printed demo form still needs from the applicant."""
    return [
        "Provide a recent passport-size colour photograph when applying on the official portal.",
        "Write the place and date, then sign or give a left thumb impression.",
        "Register on the official portal (voters.eci.gov.in) with your documents.",
    ]


def render(values: dict[str, Any], revision: int) -> bytes:
    """Returns the one-page demo form filled with confirmed `values`."""
    buffer = io.BytesIO()
    canvas = Canvas(buffer, pagesize=(PAGE_WIDTH, PAGE_HEIGHT))
    canvas.setTitle(f"Voter registration demo draft r{revision} - not submitted")
    canvas.setProducer("FormMitra")
    draw_items(canvas, 0, [*_template(), *layout(values)])
    draft_marks(canvas, revision)
    canvas.showPage()
    canvas.save()
    return buffer.getvalue()


def preview(
    values: dict[str, Any], candidates: dict[str, Any]
) -> dict[str, Any]:
    """What the UI draws: the blank form as items, plus the marks."""
    return {
        "title": "Voter registration demo form",
        "page_size": {"width": PAGE_WIDTH, "height": PAGE_HEIGHT},
        "pages": [None],
        "background": _template(),
        "marks": layout(values, candidates),
        "field_regions": [
            {
                "field_id": field_id, "page": 0, "x": LEFT - 4,
                "y": top - 3, "width": right - LEFT + 8,
                "height": BOX_HEIGHT + 6,
            }
            for field_id, (top, right, _, _) in _BOXES.items()
        ] + [
            {
                "field_id": field_id, "page": 0, "x": LEFT - 4,
                "y": top - 3, "width": (ABOUT_RIGHT if field_id == "gender.official_choice" else RIGHT) - LEFT + 8,
                "height": BOX_HEIGHT + 6,
            }
            for field_id, (top, _, _, _) in _CHOICES.items()
        ] + [{
            "field_id": "declaration.truthful_first_time_confirmation",
            "page": 0, "x": LEFT - 4, "y": _DECLARATION_BOX[1] - 4,
            "width": RIGHT - LEFT + 8, "height": 42,
        }],
        "left_for_applicant": left_for_applicant(values),
    }
