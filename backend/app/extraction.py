"""Rule-based extraction of field updates from a user message."""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from .domain import FIELD_MAP
from .normalizers import normalize_field
from .normalizers import normalize_value

_CORRECTION_MARKER = re.compile(
    r"\s*(?:[—–]|--"
    r"|[,;.]?\s*\b(?:sorry|i\s+mean|galti\s+se)\b\s*[,:]?"
    # Words that are also ordinary name or address words ("Matlab Nagar",
    # the surname "Rather") count only after a pause.
    r"|[,;.]\s*\b(?:actually|rather|matlab)\b\s*[,:]?"
    # Plain "no" and "nahi" only count between punctuation, so that
    # "I have no surname" is not read as a correction.
    r"|[,;]\s*(?:no|nahi|nahin)\s*[,;.])\s*",
    re.IGNORECASE,
)


def resolve_self_corrections(text: str) -> str:
    """Keeps the corrected wording when the speaker corrects themselves.

    The segment after the last correction marker replaces the same number of
    words at the end of what came before, so "Ravi Kumar, no, Ravi Kiran"
    becomes "Ravi Kiran" and "8 June 2016 - sorry - 2015" becomes
    "8 June 2015". A marker with nothing before or after it is ignored.

    Args:
        text: The raw utterance or value.

    Returns:
        The text with corrections applied.
    """
    segments = [
        segment.strip(" .,;:") for segment in _CORRECTION_MARKER.split(text)
    ]
    segments = [segment for segment in segments if segment]
    if len(segments) < 2:
        return text.strip()
    words = segments[0].split()
    for segment in segments[1:]:
        replacement = segment.split()
        if len(replacement) >= len(words):
            words = replacement
        else:
            words = words[: -len(replacement)] + replacement
    return " ".join(words)


def _parse_iso_date(message: str) -> str | None:
    match = re.search(
        r"\b(20\d{2}|19\d{2})-(0[1-9]|1[0-2])-([0-2]\d|3[01])\b", message
    )
    if not match:
        return None
    try:
        return date.fromisoformat(match.group(0)).isoformat()
    except ValueError:
        return None


_BARE_ANSWERS = frozenset(
    "yes no ok okay yeah yep haan han ha nahi nahin ji correct right "
    "galat sahi wrong sure हाँ हां हा जी नहीं नही गलत सही ठीक".split()
)
_QUESTION_START = (
    "what", "why", "which", "who", "how", "is ", "are ", "can ", "do ",
    "does ", "kya", "kaun", "kaise", "batao",
)


def is_option_answer(field_id: str | None, message: str) -> bool:
    """True when the message is just one of the active field's options.

    "aadhaar card" for the age proof or "relative" for whose phone it is are
    answers, not questions, even though they contain FAQ words. A message
    with a question mark or a question opener is never an option answer.

    Args:
        field_id: The field being asked, if any.
        message: The user's message.

    Returns:
        Whether `message` normalizes to exactly one option of the field.
    """
    field = FIELD_MAP.get(field_id or "")
    if field is None or not field.options:
        return False
    lowered = message.casefold().strip()
    if not lowered or "?" in message or lowered.startswith(_QUESTION_START):
        return False
    result = normalize_field(field, message)
    return (
        result.value is not None
        and result.error is None
        and result.ambiguity is None
    )


def is_bare_answer(lowered: str) -> bool:
    """True for a lone yes/no, which is never a value for a text field."""
    words = re.findall(r"[\wऀ-ॣ०-ॿ]+", lowered.replace("_", " "))
    return bool(words) and all(word in _BARE_ANSWERS for word in words)


_NO_SURNAME = re.compile(
    r"\b(?:no|without|nahi|nahin)\s+(?:a\s+)?surname\b"
    r"|\bsurname\s+(?:nahi|nahin|none|no)\b"
    r"|\b(?:don'?t|do\s+not|doesn'?t)\s+have\s+(?:a\s+)?surname\b"
    r"|\bkoi\s+surname\s+nahi",
    re.IGNORECASE,
)
_SKIP_WORDS = frozenset("no none nahi nahin nothing na".split())


def _extract_updates(
    message: str, active_field: str | None
) -> list[dict[str, Any]]:
    lowered = message.casefold().strip()
    updates: list[dict[str, Any]] = []
    explicit = re.findall(
        r"\b([a-z_]+(?:\.[a-z_]+)+)\s*=\s*([^,;]+)", message, re.I
    )
    for field_id, value in explicit:
        if field_id in FIELD_MAP:
            updates.append({"field_id": field_id, "value": value.strip()})
    skip_surname = _NO_SURNAME.search(message) or (
        active_field == "name.english_surname"
        and lowered.strip(" .!") in _SKIP_WORDS
    )
    name_match = re.search(
        r"(?:my\s+name\s+is|name\s+is|name)\s+([A-Za-z][A-Za-z .'-]{1,60}?)"
        r"(?=\s+(?:and|born|dob|date of birth)\b|[,;.]|$)",
        message,
        re.I,
    )
    if name_match:
        parts = name_match.group(1).strip().split()
        if skip_surname:
            updates.append(
                {
                    "field_id": "name.english_first_middle",
                    "value": " ".join(parts),
                }
            )
        elif len(parts) > 1:
            updates.extend(
                [
                    {
                        "field_id": "name.english_first_middle",
                        "value": " ".join(parts[:-1]),
                    },
                    {"field_id": "name.english_surname", "value": parts[-1]},
                ]
            )
        else:
            updates.append(
                {"field_id": "name.english_first_middle", "value": parts[0]}
            )
    if email := re.search(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", message):
        updates.append(
            {"field_id": "contact.email", "value": email.group(0)}
        )
    if skip_surname:
        updates.append({"field_id": "name.english_surname", "value": None})
    if parsed_date := _parse_iso_date(message):
        updates.append({"field_id": "dob.date", "value": parsed_date})
    pin_match = re.search(
        r"\b(?:pin(?:\s*code)?(?:\s+is)?\s*)?([1-9]\d{5})\b", message, re.I
    )
    if pin_match and ("pin" in lowered or active_field == "residence.pin"):
        updates.append(
            {"field_id": "residence.pin", "value": pin_match.group(1)}
        )
    if "pin" in re.findall(r"[a-z]+", lowered) and not any(
        update["field_id"] == "residence.pin" for update in updates
    ):
        # Wrong digit count: let the normalizer ask a clarifying question.
        updates.append({"field_id": "residence.pin", "value": message})
    option_fields = {
        "relative.relationship_type": (
            "father",
            "mother",
            "husband",
            "wife",
            "legal guardian",
            "guru",
        ),
        "gender.official_choice": ("male", "female", "third gender"),
        "photo.availability": ("yes", "no"),
    }
    if active_field in option_fields and not updates:
        for option in option_fields[active_field]:
            if re.search(rf"\b{re.escape(option)}\b", lowered):
                updates.append({"field_id": active_field, "value": option})
                break
    if (
        not updates
        and "=" not in message
        and is_option_answer(active_field, message)
    ):
        updates.append({"field_id": active_field, "value": message.strip()})
    if (
        active_field
        and active_field in FIELD_MAP
        and not updates
        and "=" not in message
        and not (
            is_bare_answer(lowered) and not FIELD_MAP[active_field].options
        )
    ):
        if not any(
            mark in lowered
            for mark in (
                "why",
                "what",
                "how",
                "?",
                "document",
                "aadhaar",
                "form",
            )
        ):
            updates.append({"field_id": active_field, "value": message.strip()})
    deduped: dict[str, dict[str, Any]] = {}
    for update in updates:
        deduped[update["field_id"]] = update
    return list(deduped.values())


def preview_updates(
    message: str, active_field: str | None
) -> list[dict[str, Any]]:
    """Previews the updates a message would produce without committing them.

    Args:
        message: The (possibly partial) user transcript.
        active_field: The field currently being asked, if any.

    Returns:
        One preview dict per extracted update, with `committed` always False.
    """
    previews: list[dict[str, Any]] = []
    for update in _extract_updates(message, active_field):
        field_id = update["field_id"]
        field = FIELD_MAP.get(field_id)
        if field is None:
            continue  # Not on the active form template.
        if update["value"] is None:
            previews.append({
                "field_id": field_id,
                "label": field.label,
                "value": None,
                "valid": not field.required,
                "needs_confirmation": False,
                "committed": False,
            })
            continue
        try:
            value = normalize_value(field_id, update["value"])
            valid = True
        except ValueError:
            value = str(update["value"]).strip()
            valid = False
        previews.append(
            {
                "field_id": field_id,
                "label": field.label,
                "value": value,
                "valid": valid,
                "needs_confirmation": field.confirmation != "none",
                "committed": False,
            }
        )
    return previews
