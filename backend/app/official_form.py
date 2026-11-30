"""Fills the reviewed official ECI Form 6 PDF with a draft's values.

The official PDF has no form fields, so values are drawn onto an overlay
and merged onto the original pages. Coordinates were measured from the
reviewed copy (`knowledge/sources/Form_6_English.pdf`, checked against its
SHA-256 in the source manifest) and use a top-left origin, as measured;
`_y` converts them for reportlab.

Left blank on purpose, for the applicant to complete: names in the State's
official language (reportlab cannot shape Indic scripts correctly), the
Aadhaar choice, the family member's EPIC number, the photograph and the
signature or thumb impression.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas

KNOWLEDGE = Path(__file__).resolve().parent / "knowledge"
TEMPLATE_PATH = KNOWLEDGE / "sources" / "Form_6_English.pdf"
# The two pages of TEMPLATE_PATH rendered at 150 dpi, for the live UI.
PAGE_IMAGES = (
    KNOWLEDGE / "form6_pages" / "page-1.png",
    KNOWLEDGE / "form6_pages" / "page-2.png",
)
PAGE_WIDTH = 612.0
PAGE_HEIGHT = 841.68

INK = colors.Color(0.05, 0.16, 0.48)
FONT = "Helvetica-Bold"
CELL_FONT_SIZE = 9.5
LINE_FONT_SIZE = 9.0
MIN_FONT_SIZE = 5.5

# Character grids: cell boundaries (x) and the row's top and bottom (y).
# A grid spanning two rows fills the first row, then the second.
_NAME_1B_FIRST = (
    ((243.2, 260.8, 278.2, 295.8, 313.4, 330.9, 348.4, 365.9, 383.6, 401.1,
      418.7, 436.2, 453.8, 472.4), 307.1, 321.0),
    ((30.2, 49.2, 67.7, 85.2, 102.8, 120.3, 137.8, 155.3, 172.8, 190.3,
      207.9, 225.7, 243.2, 260.8, 278.2, 295.8, 313.4, 330.9, 348.4, 365.9,
      383.6, 400.9, 418.7, 436.4, 453.8, 472.4), 321.0, 335.0),
)
_NAME_1B_SURNAME = (
    ((115.2, 133.9, 152.7, 171.4, 190.2, 208.8, 227.7, 246.3, 265.1, 284.1,
      302.6, 321.4, 339.9, 358.9, 377.6, 396.4, 415.1, 433.9, 452.6, 472.4),
     340.0, 354.0),
)
_RELATIVE_CELLS = (
    31.4, 50.9, 70.8, 90.0, 109.2, 129.2, 148.2, 167.3, 186.6, 205.8, 224.9,
    244.2, 263.4, 282.6, 301.8, 321.0, 340.4, 359.9, 379.1, 398.6, 417.9,
    437.2, 456.9, 476.1, 495.6, 514.8, 534.2, 553.6, 580.5,
)
_RELATIVE_2B = ((_RELATIVE_CELLS, 461.0, 475.0),)
_MOBILE_CELLS = (
    301.8, 321.0, 340.4, 359.9, 379.1, 398.6, 417.9, 437.2, 456.9, 476.1, 495.6,
)
_MOBILE_ROWS = {"self": (490.0, 503.0), "relative": (503.0, 517.0)}
_DOB_CELLS = (
    167.3, 186.6, 205.8, 224.9, 244.2, 263.4, 282.6, 301.8, 321.0, 340.4, 359.9,
)
_DOB_ROW = (624.0, 638.0)
# Tick boxes: (page, x0, top, x1, bottom).
_RELATIONSHIP_BOXES = {
    "father": (0, 32.5, 387.0, 53.5, 400.0),
    "mother": (0, 130.2, 387.0, 149.4, 400.0),
    "husband": (0, 245.5, 387.0, 265.0, 400.0),
    "wife": (0, 361.0, 387.0, 380.1, 400.0),
    "legal_guardian": (0, 32.5, 409.0, 53.5, 423.0),
    "guru": (0, 32.5, 409.0, 53.5, 423.0),
}
_GENDER_BOXES = {
    "male": (0, 129.2, 605.0, 148.2, 618.0),
    "female": (0, 224.9, 605.0, 244.2, 618.0),
    "third_gender": (0, 321.0, 605.0, 340.4, 618.0),
}
_AGE_PROOF_BOXES = {
    "birth_certificate": (0, 50.9, 666.0, 70.8, 679.0),
    "aadhaar_card": (0, 50.9, 680.0, 70.8, 694.0),
    "pan_card": (0, 224.9, 680.0, 244.2, 694.0),
    "driving_licence": (0, 379.1, 680.0, 398.6, 694.0),
    "class_x_or_xii_certificate": (0, 50.9, 694.0, 70.8, 708.0),
    "indian_passport": (0, 379.1, 694.0, 398.6, 708.0),
}
_RESIDENCE_PROOF_BOXES = {
    "utility_bill": (1, 50.4, 94.0, 69.8, 110.0),
    "aadhaar_card": (1, 457.4, 94.0, 476.6, 110.0),
    "bank_or_post_passbook": (1, 50.4, 111.0, 69.8, 126.0),
    "indian_passport": (1, 457.4, 111.0, 476.6, 126.0),
    "land_record": (1, 50.4, 127.0, 69.8, 143.0),
    "registered_rent_lease": (1, 50.4, 144.0, 69.8, 159.0),
    "registered_sale_deed": (1, 391.4, 144.0, 409.4, 159.0),
}
_DISABILITY_BOXES = {
    "locomotive": (1, 262.9, 217.0, 282.4, 230.0),
    "visual": (1, 391.4, 217.0, 409.4, 230.0),
    "hearing_speech": (1, 457.4, 217.0, 476.6, 230.0),
}
_CERTIFICATE_BOXES = {
    "yes": (1, 363.0, 250.0, 380.2, 264.0),
    "no": (1, 417.8, 250.0, 435.0, 264.0),
}
_DISABILITY_PERCENT_BOX = (1, 126.0, 250.0, 143.2, 264.0)
_AC_NUMBER_BOX = (0, 307.1, 129.0, 329.9, 142.0)
# Free text on a line or in a cell: (x, baseline, right edge).
_TEXT_SPOTS = {
    "constituency.assembly_constituency_name": (394.0, 140.5, 590.0),
    "contact.email.self": (252.0, 529.0, 495.0),
    "contact.email.relative": (252.0, 543.0, 495.0),
    "dob.other_proof_name": (502.0, 731.0, 583.0),
    "residence.house": (94.0, 759.0, 318.0),
    "residence.street": (327.0, 759.0, 578.0),
    "residence.town_village": (160.0, 774.0, 318.0),
    "residence.post_office": (382.0, 774.0, 578.0),
    "residence.pin": (143.0, 790.0, 318.0),
    "residence.tehsil": (432.0, 790.0, 578.0),
    "residence.district": (133.0, 806.0, 318.0),
    "residence.state_ut": (374.0, 806.0, 578.0),
    "residence.other_proof_name": (275.0, 198.0, 574.0),
    "disability.other_description": (153.0, 240.5, 457.0),
    "family_member.name": (138.0, 308.5, 320.0),
    "family_member.relationship": (457.0, 308.5, 590.0),
    "declaration.birthplace_town": (307.0, 385.5, 470.0),
    "declaration.birthplace_district": (54.0, 402.0, 260.0),
    "declaration.birthplace_state": (350.0, 402.0, 485.0),
    "declaration.ordinary_resident_since_month": (405.0, 418.5, 490.0),
    "declaration.age_document_name": (19.0, 491.5, 176.0),
    "attestation.date": (43.0, 548.5, 124.0),
    # The printed blank is short; the space up to the signature label is free.
    "attestation.place": (46.0, 562.0, 298.0),
}
# Declaration (iv), struck off when a listed age proof is attached.
_DECLARATION_IV_LINES = ((17.3, 518.5, 477.0), (17.3, 530.2, 489.6))
_ADDRESS_FIELDS = (
    "residence.house",
    "residence.street",
    "residence.town_village",
    "residence.post_office",
    "residence.pin",
    "residence.tehsil",
    "residence.district",
    "residence.state_ut",
)
_MONTHS = (
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
)


def template_sha256() -> str:
    """The SHA-256 the source manifest records for the official form."""
    manifest = json.loads(
        (KNOWLEDGE / "source_manifest.json").read_text(encoding="utf-8")
    )
    return next(
        source["sha256"]
        for source in manifest["sources"]
        if source["id"] == "eci-form6"
    )


def _y(top: float) -> float:
    return PAGE_HEIGHT - top


def _fit(text: str, size: float, width: float) -> float:
    """Shrinks the font size until `text` fits in `width` points."""
    while size > MIN_FONT_SIZE and stringWidth(text, FONT, size) > width:
        size -= 0.25
    return size


class _Marks:
    """Collects the marks for one value: text, ticks, white-outs, lines.

    Marks use the measured top-left coordinates, so the browser overlay can
    draw them directly; `draw_items` converts them for the PDF.
    """

    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []
        self.field_id = ""
        self.status = "confirmed"
        self.page = 0

    def _add(self, kind: str, **mark: Any) -> None:
        self.items.append(
            {
                "kind": kind,
                "page": self.page,
                "field_id": self.field_id,
                "status": self.status,
                **mark,
            }
        )

    def text(
        self,
        text: str,
        spot: tuple[float, float, float],
        size: float = LINE_FONT_SIZE,
    ) -> None:
        x, baseline, right = spot
        size = _fit(text, size, right - x)
        if stringWidth(text, FONT, size) > right - x:
            # Still too long at the smallest size: cut and mark the cut.
            while text and stringWidth(f"{text}...", FONT, size) > right - x:
                text = text[:-1]
            text = f"{text.rstrip()}..."
        self._add("text", x=x, y=baseline, size=size, text=text, anchor="start")

    def centered(
        self,
        text: str,
        x0: float,
        x1: float,
        top: float,
        bottom: float,
        size: float = CELL_FONT_SIZE,
    ) -> None:
        size = _fit(text, size, x1 - x0 - 2)
        baseline = top + (bottom - top + size * 0.7) / 2
        self._add(
            "text", x=(x0 + x1) / 2, y=baseline, size=size, text=text, anchor="middle"
        )

    def tick(self, box: tuple[int, float, float, float, float]) -> None:
        page, x0, top, x1, bottom = box
        self.page = page
        width, height = x1 - x0, bottom - top
        self._add(
            "tick",
            points=[
                [x0 + 0.22 * width, top + 0.52 * height],
                [x0 + 0.42 * width, top + 0.78 * height],
                [x0 + 0.80 * width, top + 0.20 * height],
            ],
        )

    def line(self, x0: float, x1: float, y: float) -> None:
        self._add("line", x0=x0, x1=x1, y=y)

    def blank(self, x0: float, top: float, x1: float, bottom: float) -> None:
        """Covers printed placeholder letters inside a cell."""
        self._add("blank", x=x0 + 1, y=top + 1, width=x1 - x0 - 2, height=bottom - top - 2)

    def grid(
        self, text: str, rows: Sequence[tuple[Sequence[float], float, float]]
    ) -> None:
        """Writes one character per cell, row after row.

        Text longer than the grid is written across the last row instead, in
        a font small enough to fit.
        """
        capacity = sum(len(cells) - 1 for cells, _, _ in rows)
        if len(text) > capacity:
            cells, top, bottom = rows[-1]
            size = _fit(text, CELL_FONT_SIZE, cells[-1] - cells[0] - 4)
            self._add(
                "text",
                x=cells[0] + 2,
                y=top + (bottom - top + size * 0.7) / 2,
                size=size,
                text=text,
                anchor="start",
            )
            return
        position = 0
        for cells, top, bottom in rows:
            for left, right in zip(cells, cells[1:]):
                if position >= len(text):
                    return
                if not text[position].isspace():
                    self.centered(text[position], left, right, top, bottom)
                position += 1


def _date_parts(value: str) -> tuple[str, str, str] | None:
    """Splits an ISO date into (day, month, year)."""
    match = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", value.strip())
    return (match[3], match[2], match[1]) if match else None


def _month_year(value: str) -> str:
    match = re.fullmatch(r"(\d{4})-(\d{2})", value.strip())
    if match and 1 <= int(match[2]) <= 12:
        return f"{_MONTHS[int(match[2]) - 1]} {match[1]}"
    return value


def _present(values: dict[str, Any], field_id: str) -> str | None:
    """The value as one line of text, or None when absent or not applicable."""
    value = values.get(field_id)
    if value is None:
        return None
    return " ".join(str(value).split()) or None


def _owner(values: dict[str, Any], field_id: str) -> str:
    return "relative" if _present(values, field_id) == "relative" else "self"


def _place(marks: _Marks, values: dict[str, Any], field_id: str) -> None:
    """Adds the marks for one field, given every value it depends on."""
    get = lambda other: _present(values, other)  # noqa: E731
    value = get(field_id)
    if value is None:
        return
    spot = _TEXT_SPOTS.get(field_id)
    match field_id:
        case "constituency.assembly_constituency_number":
            _, x0, top, x1, bottom = _AC_NUMBER_BOX
            marks.centered(value, x0, x1, top, bottom)
        case "name.english_first_middle":
            marks.grid(value.upper(), _NAME_1B_FIRST)
        case "name.english_surname":
            marks.grid(value.upper(), _NAME_1B_SURNAME)
        case "relative.name_english":
            marks.grid(value.upper(), _RELATIVE_2B)
        case "relative.relationship_type" if value in _RELATIONSHIP_BOXES:
            marks.tick(_RELATIONSHIP_BOXES[value])
        case "gender.official_choice" if value in _GENDER_BOXES:
            marks.tick(_GENDER_BOXES[value])
        case "contact.phone":
            top, bottom = _MOBILE_ROWS[_owner(values, "contact.phone_belongs_to")]
            digits = re.sub(r"\D", "", value)[-10:]
            marks.grid(digits, ((_MOBILE_CELLS, top, bottom),))
        case "contact.email":
            owner = _owner(values, "contact.email_belongs_to")
            marks.text(value, _TEXT_SPOTS[f"contact.email.{owner}"])
        case "dob.date" if (parts := _date_parts(value)):
            # Cells: d d / m m / y y y y; the slashes are printed on the form.
            top, bottom = _DOB_ROW
            digit_cells = (0, 1, 3, 4, 6, 7, 8, 9)
            for index, digit in zip(digit_cells, "".join(parts)):
                left, right = _DOB_CELLS[index], _DOB_CELLS[index + 1]
                marks.blank(left, top, right, bottom)
                marks.centered(digit, left, right, top, bottom)
        case "dob.age_proof_type" if value in _AGE_PROOF_BOXES:
            marks.tick(_AGE_PROOF_BOXES[value])
            marks.page = 1
            for x0, x1, y in _DECLARATION_IV_LINES:
                marks.line(x0, x1, y)
        case "dob.other_proof_name" if get("dob.age_proof_type") == "other":
            marks.text(value, _TEXT_SPOTS["dob.other_proof_name"])
            marks.page = 1
            marks.text(value, _TEXT_SPOTS["declaration.age_document_name"])
        case "residence.proof_type" if value in _RESIDENCE_PROOF_BOXES:
            marks.tick(_RESIDENCE_PROOF_BOXES[value])
        case "residence.other_proof_name" if get("residence.proof_type") == "other":
            marks.text(value, spot)
        case "disability.category" if (
            get("disability.declared") == "yes" and value in _DISABILITY_BOXES
        ):
            marks.tick(_DISABILITY_BOXES[value])
        case "disability.other_description" if (
            get("disability.declared") == "yes" and get("disability.category") == "other"
        ):
            marks.text(value, spot)
        case "disability.percent" if get("disability.declared") == "yes":
            _, x0, top, x1, bottom = _DISABILITY_PERCENT_BOX
            marks.centered(value.rstrip("%"), x0, x1, top, bottom, 8.0)
        case "disability.certificate_attached" if (
            get("disability.declared") == "yes" and value in _CERTIFICATE_BOXES
        ):
            marks.tick(_CERTIFICATE_BOXES[value])
        case "family_member.name" | "family_member.relationship" if (
            get("family_member.present") == "yes"
        ):
            marks.text(value, spot)
        case "declaration.ordinary_resident_since_month":
            marks.text(_month_year(value), spot)
        case "attestation.date" if (parts := _date_parts(value)):
            marks.text("/".join(parts), spot)
        case _ if field_id in _PLAIN_TEXT_FIELDS:
            marks.text(value, spot)


# Fields written as-is on their line or cell, and the page each is on.
_PLAIN_TEXT_FIELDS = {
    "constituency.assembly_constituency_name": 0,
    **{field_id: 0 for field_id in _ADDRESS_FIELDS},
    "declaration.birthplace_town": 1,
    "declaration.birthplace_district": 1,
    "declaration.birthplace_state": 1,
    "attestation.place": 1,
}
# Page of every field whose marks are not tick boxes (ticks carry a page).
_FIELD_PAGES = {
    **_PLAIN_TEXT_FIELDS,
    "constituency.assembly_constituency_number": 0,
    "name.english_first_middle": 0,
    "name.english_surname": 0,
    "relative.name_english": 0,
    "contact.phone": 0,
    "contact.email": 0,
    "dob.date": 0,
    "dob.other_proof_name": 0,
    "residence.other_proof_name": 1,
    "disability.other_description": 1,
    "disability.percent": 1,
    "family_member.name": 1,
    "family_member.relationship": 1,
    "declaration.ordinary_resident_since_month": 1,
    "attestation.date": 1,
}


def layout(
    values: dict[str, Any], candidates: dict[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Returns every mark to draw on the official pages.

    Args:
        values: Confirmed, applicable field values by field id.
        candidates: Values heard but not yet confirmed (field id to value).
            Their marks have status "candidate"; the PDF never uses them.

    Returns:
        Marks with kind (text, tick, line, blank), page index, field id,
        status and measured top-left coordinates in PDF points.
    """
    marks = _Marks()
    merged = {**values, **(candidates or {})}
    for field_id in merged:
        marks.field_id = field_id
        marks.status = "candidate" if field_id in (candidates or {}) else "confirmed"
        marks.page = _FIELD_PAGES.get(field_id, 0)
        _place(marks, merged, field_id)
    return marks.items


def _color(item: dict[str, Any]) -> Any:
    return colors.HexColor(item["color"]) if "color" in item else INK


def draw_items(canvas: Canvas, page: int, items: Iterable[dict[str, Any]]) -> None:
    """Draws marks and template items (rect, text, line) on one page.

    Items without a status are part of the template; they may carry a font,
    colour, stroke, fill and line width.
    """
    for item in items:
        if item["page"] != page:
            continue
        kind = item["kind"]
        canvas.saveState()
        if kind == "rect":
            stroke, fill = item.get("stroke"), item.get("fill")
            if stroke:
                canvas.setStrokeColor(colors.HexColor(stroke))
                canvas.setLineWidth(item.get("line_width", 0.8))
            if fill:
                canvas.setFillColor(colors.HexColor(fill))
            canvas.rect(
                item["x"], _y(item["y"] + item["height"]), item["width"], item["height"],
                stroke=1 if stroke else 0, fill=1 if fill else 0,
            )
        elif kind == "blank":
            canvas.setFillColor(colors.white)
            canvas.rect(
                item["x"], _y(item["y"] + item["height"]), item["width"], item["height"],
                stroke=0, fill=1,
            )
        elif kind == "text":
            canvas.setFillColor(_color(item))
            canvas.setFont(item.get("font", FONT), item["size"])
            draw = {
                "middle": canvas.drawCentredString,
                "end": canvas.drawRightString,
            }.get(item["anchor"], canvas.drawString)
            draw(item["x"], _y(item["y"]), item["text"])
        elif kind == "tick":
            canvas.setStrokeColor(INK)
            canvas.setLineWidth(1.8)
            canvas.setLineCap(1)
            canvas.setLineJoin(1)
            path = canvas.beginPath()
            (x, y), *rest = item["points"]
            path.moveTo(x, _y(y))
            for x, y in rest:
                path.lineTo(x, _y(y))
            canvas.drawPath(path, stroke=1, fill=0)
        elif kind == "line":
            canvas.setStrokeColor(_color(item))
            canvas.setLineWidth(item.get("line_width", 0.9))
            canvas.line(item["x0"], _y(item["y"]), item["x1"], _y(item["y"]))
        canvas.restoreState()


def draft_marks(canvas: Canvas, revision: int) -> None:
    canvas.saveState()
    canvas.setFillColor(colors.Color(0.64, 0.23, 0.17))
    canvas.setFont("Helvetica-Bold", 7.5)
    canvas.drawString(
        14,
        _y(10),
        f"FORMMITRA DRAFT r{revision} - NOT OFFICIALLY SUBMITTED - "
        "verify, sign and submit through an official ECI channel",
    )
    canvas.restoreState()


def _overlay(values: dict[str, Any], revision: int) -> bytes:
    items = layout(values)
    # White-outs first, so they never cover a mark drawn before them.
    items.sort(key=lambda item: item["kind"] != "blank")
    buffer = io.BytesIO()
    canvas = Canvas(buffer, pagesize=(PAGE_WIDTH, PAGE_HEIGHT))
    for page in (0, 1):
        draw_items(canvas, page, items)
        draft_marks(canvas, revision)
        canvas.showPage()
    canvas.save()
    return buffer.getvalue()


def left_for_applicant(values: dict[str, Any]) -> list[str]:
    """Official items the filled form leaves for the applicant."""
    left = [
        "Items 1(a) and 2(a): write the names in the official language of the State.",
        "Item 5: tick the Aadhaar choice.",
        "Paste a recent unsigned colour photograph in the space provided.",
        "Sign or give a left hand thumb impression under the declaration.",
    ]
    if _present(values, "family_member.present") == "yes":
        left.append("Item 10: write the family member's EPIC number.")
    return left


def _verified_template() -> bytes:
    data = TEMPLATE_PATH.read_bytes()
    if hashlib.sha256(data).hexdigest() != template_sha256():
        raise RuntimeError("The official Form 6 copy does not match its review")
    return data


def render_official_form(values: dict[str, Any], revision: int) -> bytes:
    """Returns the official Form 6 pages filled with `values`.

    Args:
        values: Confirmed, applicable field values by field id.
        revision: The draft revision, printed in the draft marking.

    Returns:
        A two-page PDF.

    Raises:
        RuntimeError: The bundled official form does not match the reviewed
            copy the positions were measured on.
    """
    writer = PdfWriter(clone_from=io.BytesIO(_verified_template()))
    overlay = PdfReader(io.BytesIO(_overlay(values, revision)))
    for page, marks in zip(writer.pages, overlay.pages):
        page.merge_page(marks)
    writer.add_metadata(
        {
            "/Title": f"Form 6 draft r{revision} - not officially submitted",
            "/Producer": "FormMitra",
        }
    )
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def render(values: dict[str, Any], revision: int) -> bytes:
    """The exported draft for this template: the filled official form."""
    return render_official_form(values, revision)


def preview(
    values: dict[str, Any], candidates: dict[str, Any]
) -> dict[str, Any]:
    """What the UI draws: the official page images and the marks."""
    return {
        "title": "Official ECI Form 6",
        "page_size": {"width": PAGE_WIDTH, "height": PAGE_HEIGHT},
        "pages": [
            f"/api/official-form/pages/{number}.png"
            for number in range(1, len(PAGE_IMAGES) + 1)
        ],
        "background": [],
        "marks": layout(values, candidates),
        "left_for_applicant": left_for_applicant({**values, **candidates}),
    }
