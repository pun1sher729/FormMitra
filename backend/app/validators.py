"""Form-level validation and next-field selection."""

from __future__ import annotations

import functools
import json
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any

_FILLED_STATUSES = frozenset({"confirmed", "not_applicable"})
_QUALIFYING_DATES_PATH = (
    Path(__file__).parent / "knowledge" / "qualifying_dates.json"
)

# Optional groups, each asked once as a single opt-in question.
OPT_IN_FIELDS = ("disability.declared", "family_member.present")
_GROUP_OPT_IN = {
    "Disability": "disability.declared",
    "Family member": "family_member.present",
}

# Public view of the group-to-opt-in mapping.
OPT_IN_BY_GROUP = _GROUP_OPT_IN

_OTHER_PROOF_FIELDS = {
    "dob.other_proof_name": "dob.age_proof_type",
    "residence.other_proof_name": "residence.proof_type",
}
_ATTACHMENT_ITEMS = (
    ("dob.age_proof_type", "Proof of age"),
    ("residence.proof_type", "Proof of residence"),
    ("photo.availability", "Recent photograph"),
)


def _today() -> date:
    """Returns today's date. Tests replace this to freeze the clock."""
    return date.today()


@functools.cache
def qualifying_config() -> dict[str, Any]:
    """Loads the sourced qualifying dates and minimum age."""
    return json.loads(_QUALIFYING_DATES_PATH.read_text(encoding="utf-8"))


def _has_value(
    field_id: str,
    values: Mapping[str, Any],
    statuses: Mapping[str, str] | None,
) -> bool:
    if values.get(field_id) is None:
        return False
    return statuses is None or (
        statuses.get(field_id, "confirmed") == "confirmed"
    )


def is_required(
    field: Any,
    values: Mapping[str, Any],
    statuses: Mapping[str, str] | None = None,
) -> bool:
    """Tells whether a field must be filled given the other answers.

    Args:
        field: A `domain.Field`.
        values: Authoritative field values keyed by field id.
        statuses: Optional field statuses; a `required_if` reference only
            counts when its field is confirmed.

    Returns:
        True when the field is required, or its `required_if` holds. Manual
        fields are never required.
    """
    # Local import: domain imports this module at load time (circular).
    from .domain import parse_required_if

    if field.manual_only:
        return False
    if field.required:
        return True
    if field.required_if is None:
        return False
    ref_id, option = parse_required_if(field.required_if)
    if not _has_value(ref_id, values, statuses):
        return False
    return option is None or values.get(ref_id) == option


def next_field(
    values: Mapping[str, Any],
    statuses: Mapping[str, str] | None = None,
    include_optional: bool = True,
) -> str | None:
    """Returns the first field that still needs an answer, in form order.

    Args:
        values: Authoritative field values keyed by field id.
        statuses: Optional field statuses. When given, a field only counts as
            filled if its status is "confirmed" or "not_applicable".
        include_optional: When True, once every required field is filled the
            opt-in questions (disability, family member) are asked once.

    Returns:
        The field id to ask next, or None when nothing is left to ask.
    """
    # Local import: domain imports this module at load time (circular).
    from .domain import FIELD_MAP, FIELDS

    def filled(field_id: str) -> bool:
        if field_id not in values:
            return False
        if values[field_id] is None and is_required(
            FIELD_MAP[field_id], values, statuses
        ):
            # A skipped optional field is done; a required one is not.
            return False
        return statuses is None or (
            statuses.get(field_id, "confirmed") in _FILLED_STATUSES
        )

    for field in FIELDS:
        if is_required(field, values, statuses) and not filled(field.field_id):
            return field.field_id
    if include_optional:
        for field_id in OPT_IN_FIELDS:
            if field_id in FIELD_MAP and not filled(field_id):
                return field_id
    return None


def is_applicable(field: Any, values: Mapping[str, Any]) -> bool:
    """Tells whether a field is relevant given the other answers.

    Args:
        field: A `domain.Field`.
        values: Authoritative field values keyed by field id.

    Returns:
        False when the field's opt-in group was declined, or its
        `required_if` condition does not hold. Plain fields always apply.
    """
    if not group_applies(field, values):
        return False
    if field.required_if is None:
        return True
    return is_required(field, values)


def group_applies(field: Any, values: Mapping[str, Any]) -> bool:
    """Tells whether an optional group's details apply to the applicant.

    Args:
        field: A `domain.Field`.
        values: Authoritative field values keyed by field id.

    Returns:
        False for disability or family-member fields unless the user opted
        in with "yes"; True for every other field.
    """
    opt_in = _GROUP_OPT_IN.get(field.group)
    if opt_in is None or field.field_id == opt_in:
        return True
    return values.get(opt_in) == "yes"


def required_field_ids(
    values: Mapping[str, Any],
    statuses: Mapping[str, str] | None = None,
) -> list[str]:
    """Lists the fields that are required given the current answers."""
    # Local import: domain imports this module at load time (circular).
    from .domain import FIELDS

    return [
        field.field_id
        for field in FIELDS
        if is_required(field, values, statuses)
    ]


def attachment_checklist(values: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Lists the documents to attach on the official portal.

    Args:
        values: Authoritative field values keyed by field id.

    Returns:
        One entry per document with `field_id`, `label` and the chosen
        `document` (None until the user picks one).
    """
    return [
        {"field_id": field_id, "label": label, "document": values.get(field_id)}
        for field_id, label in _ATTACHMENT_ITEMS
    ]


def _issue(
    level: str, field_id: str, code: str, message: str, **extra: Any
) -> dict[str, Any]:
    return {
        "level": level,
        "field_id": field_id,
        "code": code,
        "message": message,
        **extra,
    }


def _age_on(born: date, on: date) -> int:
    return on.year - born.year - ((on.month, on.day) < (born.month, born.day))


def _plus_months(day: date, months: int) -> date:
    total = day.year * 12 + day.month - 1 + months
    year, month = divmod(total, 12)
    for day_of_month in (day.day, 28):
        try:
            return date(year, month + 1, day_of_month)
        except ValueError:
            continue
    raise AssertionError("unreachable")


def _age_issues(dob: Any, today: date) -> list[dict[str, Any]]:
    """Applies the age rule on the sourced qualifying dates (never blocks)."""
    try:
        born = date.fromisoformat(str(dob))
    except ValueError:
        return []
    config = qualifying_config()
    minimum = int(config["minimum_age"])
    source = {
        key: config["source"][key] for key in ("url", "page", "checked")
    }
    candidates = sorted(
        date(year, int(item[:2]), int(item[3:]))
        for year in (today.year, today.year + 1, today.year + 2)
        for item in config["qualifying_dates"]
    )
    upcoming = [item for item in candidates if item >= today]
    if _age_on(born, upcoming[0]) >= minimum:
        return []
    horizon = _plus_months(today, 12)
    for item in upcoming:
        if _age_on(born, item) >= minimum and item <= horizon:
            return [
                _issue(
                    "info",
                    "dob.date",
                    "AGE_ELIGIBLE_FROM_LATER_DATE",
                    f"You may be eligible from {item.isoformat()}; "
                    "official verification applies.",
                    source=source,
                )
            ]
    return [
        _issue(
            "warning",
            "dob.date",
            "AGE_BELOW_MINIMUM",
            f"Age appears below {minimum} on the next qualifying date "
            f"{upcoming[0].isoformat()}; official verification is required.",
            source=source,
            needs_official_verification=True,
        )
    ]


def validate_values(
    values: dict[str, Any], triage: Mapping[str, Any] | None = None
) -> list[dict[str, Any]]:
    """Validates the form values and lists the issues found.

    Args:
        values: Authoritative field values keyed by field id.
        triage: The session's triage answers, for the prior-registration
            check.

    Returns:
        Issues with `level` (blocking, warning, manual or info), `field_id`,
        `code` and `message`, and sometimes `source`. Age checks never
        block.
    """
    # Local import: domain imports this module at load time (circular).
    from .domain import FIELD_MAP, FIELDS, canonical_state

    issues: list[dict[str, Any]] = []
    for field in FIELDS:
        if (
            not is_required(field, values)
            or values.get(field.field_id) is not None
        ):
            continue
        if field.field_id in _OTHER_PROOF_FIELDS:
            proof = FIELD_MAP[_OTHER_PROOF_FIELDS[field.field_id]]
            issues.append(
                _issue(
                    "blocking",
                    field.field_id,
                    "OTHER_PROOF_DETAILS_MISSING",
                    f"Name the other document for {proof.label.lower()}.",
                )
            )
            continue
        issues.append(
            _issue(
                "blocking",
                field.field_id,
                "REQUIRED_MISSING",
                f"{field.label} is required.",
            )
        )
    for name_id, type_id in _OTHER_PROOF_FIELDS.items():
        if (
            values.get(name_id) is not None
            and values.get(type_id) == "other"
            and not str(values[name_id] or "").strip()
        ):
            issues.append(
                _issue(
                    "blocking",
                    name_id,
                    "OTHER_PROOF_DETAILS_MISSING",
                    f"{FIELD_MAP[name_id].label} is required.",
                )
            )
    if (triage or {}).get("previously_enrolled") is True and values:
        issues.append(
            _issue(
                "blocking",
                "",
                "PRIOR_REGISTRATION_CONFLICT",
                "You said you are already on the electoral roll, so a new "
                "Form 6 draft may not apply. Check with the ERO.",
            )
        )
    if values.get("dob.date"):
        issues.extend(_age_issues(values["dob.date"], _today()))
    constituency_state = values.get("constituency.state_ut")
    residence_state = values.get("residence.state_ut")
    if constituency_state and residence_state:
        first = canonical_state(constituency_state) or str(constituency_state)
        second = canonical_state(residence_state) or str(residence_state)
        if first.casefold() != second.casefold():
            issues.append(
                _issue(
                    "warning",
                    "residence.state_ut",
                    "STATE_MISMATCH",
                    "Residence state differs from constituency state; "
                    "verify with the ERO.",
                )
            )
    for english_id, local_id in (
        ("name.english_first_middle", "name.local_first_middle"),
        ("name.english_surname", "name.local_surname"),
    ):
        if (
            values.get(english_id)
            and local_id in FIELD_MAP
            and local_id not in values
        ):
            issues.append(
                _issue(
                    "warning",
                    local_id,
                    "LOCAL_NAME_UNCONFIRMED",
                    f"{FIELD_MAP[local_id].label} is not confirmed yet; "
                    "write it by hand if it stays blank.",
                )
            )
    birthplace = values.get("declaration.birthplace_state")
    if birthplace and canonical_state(birthplace) is None:
        issues.append(
            _issue(
                "warning",
                "declaration.birthplace_state",
                "BIRTHPLACE_STATE_UNKNOWN",
                "The birthplace state is not in the list of states and "
                "Union Territories; please check it.",
            )
        )
    # Manual steps only for items the active form template has.
    issues.extend(
        issue
        for issue in [
            _issue(
                "manual",
                "aadhaar.choice",
                "AADHAAR_MANUAL",
                "Resolve the exact official Aadhaar choice manually; this "
                "demo does not collect the number.",
            ),
            _issue(
                "manual",
                "attestation.requires_manual_signature",
                "SIGNATURE_MANUAL",
                "The official form requires a signature or left thumb "
                "impression outside this demo.",
            ),
        ]
        if issue["field_id"] in FIELD_MAP
    )
    if values.get("family_member.present") == "yes" and (
        "family_member.epic_reference" in FIELD_MAP
    ):
        issues.append(
            _issue(
                "manual",
                "family_member.epic_reference",
                "EPIC_MANUAL",
                "Write the family member's EPIC number on the official "
                "form; this demo does not collect it.",
            )
        )
    issues.append(
        _issue(
            "manual",
            "attachments",
            "ATTACHMENTS_REQUIRED",
            "Attach the proof of age, the proof of residence and a recent "
            "photograph on the official portal. FormMitra does not verify "
            "documents.",
        )
    )
    return issues
