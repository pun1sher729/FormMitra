from __future__ import annotations

import dataclasses
import difflib
import functools
import json
import re
import shutil
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from loguru import logger

from . import agent
from . import confirmation
from . import language as language_module
from . import official_form
from . import simple_form
from .activity import Activity
from .activity import ActivityCallback
from .activity import Op
from .activity import TurnTimer
from .config import ROOT
from .config import settings
from .confirmation import TRANSLITERATION_TARGETS
from .contracts import Ambiguity
from .contracts import FieldUpdate
from .contracts import ToolResult
from .contracts import TurnContext
from .database import add_event
from .database import connect
from .database import decode_json
from .database import encode_json
from .database import write_transaction
from .domain import DECLARATION_TEXT
from .domain import FIELD_MAP
from .domain import FIELDS
from .domain import FORM_ID
from .domain import FORM_TEMPLATE
from .domain import FORM_VERSION
from .domain import OFFICIAL_FORM_URL
from .domain import PORTAL_URL
from .domain import parse_required_if
from .domain import validation_hash
from .extraction import _extract_updates  # noqa: F401
from .extraction import _parse_iso_date  # noqa: F401
from .extraction import is_bare_answer
from .extraction import preview_updates  # noqa: F401
from .extraction import resolve_self_corrections
from .normalizers import NormalizeResult
from .normalizers import normalize_field
from .normalizers import normalize_value  # noqa: F401
from .rag_agent import SYSTEM_PROMPT
from .rag_agent import RagAgentError
from .rag_agent import answer_form6_question
from .rag_agent import form_agent_active
from .rag_agent import looks_like_form6_question
from .replies import field_prompt
from .replies import reply
from .turn_control import detect_overlap
from .validators import attachment_checklist
from .validators import group_applies
from .validators import OPT_IN_BY_GROUP
from .validators import is_applicable
from .validators import is_required
from .validators import next_field  # noqa: F401
from .validators import required_field_ids
from .validators import validate_values  # noqa: F401
from .voice_hooks import TurnLanguage

# Backward-compatible aliases for symbols that moved out of this module.
_next_field = next_field

STAGE_BY_MODE = {
    "EXPLORE": "explore",
    "TRIAGE": "explore",
    "FILL": "collecting",
    "REVIEW": "review",
    "DRAFT_APPROVED": "approved",
    "DRAFT_READY": "approved",
    "ROUTED_ELSEWHERE": "explore",
}


class FormMitraError(Exception):

    def __init__(
        self,
        code: str,
        message: str,
        *,
        status_code: int = 400,
        field_id: str | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code
        self.field_id = field_id
        self.retryable = retryable


def create_session() -> dict[str, Any]:
    session_id = str(uuid.uuid4())
    with connect() as db:
        # A session starts in the configured language (the welcome uses it
        # too); a reply with a clear language signal switches it.
        hinglish = settings.default_reply_style == "hinglish"
        db.execute(
            "INSERT INTO sessions(id,response_language,response_style) "
            "VALUES(?,?,?)",
            (
                session_id,
                "hi-IN" if hinglish else "en-IN",
                "hinglish" if hinglish else "english",
            ),
        )
        event_id = add_event(
            db, session_id, "session_created", 0, {"mode": "EXPLORE"}
        )
    state = get_state(session_id)
    state["event_id"] = event_id
    return state


def _session_row(db: Any, session_id: str) -> Any:
    row = db.execute(
        "SELECT * FROM sessions WHERE id=?", (session_id,)
    ).fetchone()
    if row is None:
        raise FormMitraError(
            "SESSION_NOT_FOUND",
            reply("session_not_found"),
            status_code=404,
        )
    return row


def session_row(db: Any, session_id: str) -> Any:
    """Returns the session row, raising SESSION_NOT_FOUND when missing."""
    return _session_row(db, session_id)


def committed_values(db: Any, session_id: str) -> dict[str, Any]:
    """Returns the confirmed field values keyed by field id."""
    return _values(db, session_id)


def set_triage(session_id: str, triage: dict[str, Any]) -> None:
    """Stores the triage answer. Never writes field values.

    Args:
        session_id: The draft session.
        triage: For example {"previously_enrolled": False, "route":
            "form6_likely"}.
    """
    with connect() as db:
        _session_row(db, session_id)
        db.execute(
            "UPDATE sessions SET triage_json=?,updated_at=CURRENT_TIMESTAMP "
            "WHERE id=?",
            (encode_json(triage), session_id),
        )


def _values(db: Any, session_id: str) -> dict[str, Any]:
    return {
        row["field_id"]: decode_json(row["value_json"])
        for row in db.execute(
            "SELECT field_id,value_json FROM field_values WHERE session_id=?",
            (session_id,),
        ).fetchall()
    }


def _field_states(db: Any, session_id: str) -> dict[str, dict[str, Any]]:
    return {
        row["field_id"]: {
            "value": decode_json(row["value_json"]),
            "status": row["status"],
            "updated_revision": row["updated_revision"],
            "last_confirmed_at": row["last_confirmed_at"],
        }
        for row in db.execute(
            "SELECT * FROM field_values WHERE session_id=?", (session_id,)
        ).fetchall()
    }


def _display_status(
    field: Any, fields: dict[str, dict[str, Any]], candidate: Any
) -> str:
    """Returns the CONTRACTS section 2 status of a field for display."""
    if field.field_id in fields:
        return str(fields[field.field_id]["status"])
    if field.manual_only:
        return "manually_required"
    if candidate is None:
        return "unfilled"
    if candidate["status"] == "invalid":
        return (
            "manually_required" if _is_manual_marker(candidate) else "invalid"
        )
    return str(candidate["status"])


def get_state(session_id: str) -> dict[str, Any]:
    with connect() as db:
        session = _session_row(db, session_id)
        fields = _field_states(db, session_id)
        values = {
            field_id: field["value"] for field_id, field in fields.items()
        }
        pending_field = next_field(values)
        approval = db.execute(
            "SELECT revision FROM approvals WHERE session_id=?", (session_id,)
        ).fetchone()
        documents = [
            dict(row)
            for row in db.execute(
                "SELECT revision,stale,created_at FROM documents WHERE session_id=? ORDER BY revision",
                (session_id,),
            ).fetchall()
        ]
        candidate_rows = {
            row["field_id"]: row
            for row in db.execute(
                "SELECT * FROM field_candidates WHERE session_id=?",
                (session_id,),
            ).fetchall()
        }
        candidates = {
            field_id: {
                "value": decode_json(row["value_json"]),
                "status": row["status"],
                "spellback": (
                    confirmation.spellback(
                        field_id,
                        decode_json(row["value_json"]),
                        "hinglish"
                        if str(session["response_language"]).startswith("hi")
                        else "english",
                    )
                    if row["status"] == "requires_confirmation"
                    else None
                ),
                "ambiguity": decode_json(row["ambiguity_json"]),
                "source_turn_id": row["source_turn_id"],
            }
            for field_id, row in candidate_rows.items()
        }
        required_ids = required_field_ids(values)
        required_total = len(required_ids)
        completed = sum(
            values.get(field_id) is not None for field_id in required_ids
        )
        completion_percent = (
            round((completed / required_total) * 100) if required_total else 0
        )
        display_fields = [
            {
                "key": field.field_id,
                "label": field.label,
                "value": values.get(field.field_id),
                "status": _display_status(
                    field, fields, candidate_rows.get(field.field_id)
                ),
                "section": field.field_id.split(".", 1)[0]
                .replace("_", " ")
                .title(),
                "group": field.group,
                "official_item": field.item,
                "required": field.field_id in required_ids,
                "required_if": field.required_if,
                "manual_only": field.manual_only,
                "source_page": field.source_page,
                "source_section": field.source_section,
            }
            for field in FIELDS
        ]
        return {
            "ok": True,
            "session_id": session_id,
            "mode": session["mode"],
            "revision": session["revision"],
            "language": session["language"],
            "response_language": session["response_language"],
            "response_style": language_module.stored_style(session),
            "language_locked": bool(session["language_locked"]),
            "active_field": session["active_field"] or pending_field,
            "pending_field": session["pending_field"],
            "triage": decode_json(session["triage_json"], {}),
            "fields": fields,
            "values": values,
            "progress": {"complete": completed, "required": required_total},
            "approval_revision": approval["revision"] if approval else None,
            "completed_at": session["completed_at"],
            "ended_reason": session["ended_reason"],
            "documents": documents,
            "awaiting": session["awaiting"],
            "candidates": candidates,
            "stage": STAGE_BY_MODE.get(
                session["mode"], session["mode"].casefold()
            ),
            "status": session["mode"].casefold(),
            "export_approved": approval is not None
            and approval["revision"] == session["revision"],
            "completion_percent": completion_percent,
            "form": {
                "form_id": FORM_ID,
                "title": "ECI Form 6 assisted draft",
                "fields": display_fields,
                "completion_percent": completion_percent,
            },
            "next_question": (
                field_prompt(
                    pending_field,
                    language_module.stored_style(session),
                )
                if pending_field
                else None
            ),
            "disclaimer": reply("disclaimer"),
        }


def get_agent_config(session_id: str) -> dict[str, Any]:
    with connect() as db:
        _session_row(db, session_id)
        row = db.execute(
            "SELECT supervisor_prompt,updated_at FROM session_settings WHERE session_id=?",
            (session_id,),
        ).fetchone()
    return {
        "session_id": session_id,
        "supervisor_prompt": row["supervisor_prompt"] if row else SYSTEM_PROMPT,
        "default_prompt": SYSTEM_PROMPT,
        "is_custom": row is not None,
        "updated_at": row["updated_at"] if row else None,
        "fixed_boundaries": reply(
            "agent_fixed_boundaries_form_agent"
            if form_agent_active()
            else "agent_fixed_boundaries"
        ),
    }


def update_supervisor_prompt(
    session_id: str,
    *,
    supervisor_prompt: str,
    turn_id: str,
    idempotency_key: str,
    expected_revision: int,
) -> dict[str, Any]:
    prompt = supervisor_prompt.strip()
    if not prompt:
        raise FormMitraError(
            "EMPTY_SUPERVISOR_PROMPT", reply("empty_supervisor_prompt")
        )
    if len(prompt) > 6000:
        raise FormMitraError(
            "SUPERVISOR_PROMPT_TOO_LONG",
            reply("supervisor_prompt_too_long"),
        )
    with connect() as db:
        session = _session_row(db, session_id)
        if cached := _cached_operation(db, session_id, idempotency_key):
            return cached
        if expected_revision != session["revision"]:
            raise FormMitraError(
                "STALE_REVISION",
                reply("stale_revision"),
                status_code=409,
            )
        db.execute(
            """
            INSERT INTO session_settings(session_id,supervisor_prompt,updated_at)
            VALUES(?,?,CURRENT_TIMESTAMP)
            ON CONFLICT(session_id) DO UPDATE SET
                supervisor_prompt=excluded.supervisor_prompt,
                updated_at=CURRENT_TIMESTAMP
            """,
            (session_id, prompt),
        )
        add_event(
            db,
            session_id,
            "supervisor_prompt_updated",
            session["revision"],
            {"turn_id": turn_id, "custom": prompt != SYSTEM_PROMPT},
        )
        response = {
            "ok": True,
            "code": "SUPERVISOR_PROMPT_UPDATED",
            "session_id": session_id,
            "revision": session["revision"],
            "supervisor_prompt": prompt,
            "default_prompt": SYSTEM_PROMPT,
            "is_custom": prompt != SYSTEM_PROMPT,
        }
        _save_operation(db, session_id, idempotency_key, response)
    return response


def _cached_operation(
    db: Any, session_id: str, key: str
) -> dict[str, Any] | None:
    cached = db.execute(
        "SELECT response_json FROM operations WHERE session_id=? AND idempotency_key=?",
        (session_id, key),
    ).fetchone()
    return decode_json(cached["response_json"]) if cached else None


def _save_operation(
    db: Any, session_id: str, key: str, response: dict[str, Any]
) -> None:
    db.execute(
        "INSERT INTO operations(session_id,idempotency_key,response_json) VALUES(?,?,?)",
        (session_id, key, encode_json(response)),
    )


def start_application(
    session_id: str,
    *,
    turn_id: str,
    idempotency_key: str,
    expected_revision: int,
    consent: bool,
) -> dict[str, Any]:
    if not consent:
        raise FormMitraError("CONSENT_REQUIRED", reply("consent_required"))
    with connect() as db:
        session = _session_row(db, session_id)
        if cached := _cached_operation(db, session_id, idempotency_key):
            return cached
        if expected_revision != session["revision"]:
            raise FormMitraError(
                "STALE_REVISION",
                reply("stale_revision"),
                status_code=409,
            )
        triage = decode_json(session["triage_json"], {})
        if triage.get("previously_enrolled") is True:
            raise FormMitraError(
                "UNSUPPORTED_ROUTE", reply("unsupported_route_start")
            )
        db.execute(
            "UPDATE sessions SET mode='FILL',active_field=?,updated_at=CURRENT_TIMESTAMP WHERE id=?",
            (next_field({}), session_id),
        )
        event_id = add_event(
            db,
            session_id,
            "draft_started",
            session["revision"],
            {"turn_id": turn_id, "form_id": FORM_ID},
        )
        response = {
            "ok": True,
            "code": "DRAFT_STARTED",
            "session_id": session_id,
            "revision": session["revision"],
            "event_id": event_id,
            "ui_events": [],
        }
        _save_operation(db, session_id, idempotency_key, response)
    return {**response, **get_state(session_id)}


def _route_triage(message: str) -> dict[str, Any] | None:
    lowered = message.casefold()
    if any(
        phrase in lowered
        for phrase in (
            "already registered",
            "previously registered",
            "already enrolled",
            "shifted",
            "correction",
        )
    ):
        return {"previously_enrolled": True, "route": "form8_likely"}
    if any(
        phrase in lowered
        for phrase in (
            "first time",
            "new voter",
            "never registered",
            "pehli baar",
        )
    ):
        return {"previously_enrolled": False, "route": "form6_likely"}
    return None


def _is_explicit_draft_consent(message: str) -> bool:
    normalized = re.sub(r"\s+", " ", message.casefold()).strip()
    phrases = (
        "start my draft",
        "start the draft",
        "begin my draft",
        "begin the draft",
        "yes start",
        "haan shuru karo",
        "ha shuru karo",
        "draft shuru karo",
        "application shuru karo",
        "हाँ शुरू करो",
        "हां शुरू करो",
        "ड्राफ्ट शुरू करो",
        "आवेदन शुरू करो",
        "मेरा ड्राफ्ट शुरू करो",
        "ड्राफ्ट बनाओ",
    )
    return any(phrase in normalized for phrase in phrases)


_BARE_AFFIRMATIVES = frozenset(
    {
        "yes",
        "yeah",
        "yep",
        "yup",
        "ok",
        "okay",
        "sure",
        "go ahead",
        "yes please",
        "please start",
        "start",
        "start it",
        "do it",
        "haan",
        "han",
        "ha",
        "haa",
        "haan ji",
        "ji haan",
        "ji ha",
        "ji",
        "theek hai",
        "thik hai",
        "chalo",
        "shuru karo",
        "haan karo",
        "हाँ",
        "हां",
        "हा",
        "जी",
        "जी हाँ",
        "जी हां",
        "हाँ जी",
        "हां जी",
        "ठीक है",
        "चलो",
        "शुरू करो",
        "हाँ करो",
        "हां करो",
        "सही है",
        "ओके",
        "यस",
    }
)


def _is_bare_affirmative(message: str) -> bool:
    """Returns True when the whole utterance is a plain "yes".

    Only valid as consent when it answers the start-consent question that
    the bot asked on the previous turn (S§ explicit approval: an affirmative
    must follow a clear immediate question).
    """
    normalized = re.sub(r"[^\w\sऀ-ॣ०-ॿ]", " ", message.casefold())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized in _BARE_AFFIRMATIVES


def _triage_question(lang: str = "en") -> str:
    return reply("triage_question", lang)


def _start_consent_question(lang: str = "en") -> str:
    return reply("start_consent_question", lang)


def process_message(
    session_id: str,
    *,
    message: str,
    turn_id: str,
    idempotency_key: str,
    expected_revision: int,
    is_current: Callable[[], bool] | None = None,
    on_activity: ActivityCallback | None = None,
    language: TurnLanguage | None = None,
    on_reply_sentence: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    timer = TurnTimer(turn_id)
    resumed = resume_if_ended(session_id, turn_id=turn_id)
    with connect() as db:
        awaiting = _session_row(db, session_id)["awaiting"]
    if language is None:
        language = language_module.detect_text(
            session_id, message, settings.language_follow_turn
        )
    ctx = TurnContext(
        session_id=session_id,
        message=message,
        turn_id=turn_id,
        idempotency_key=idempotency_key,
        expected_revision=expected_revision,
        is_current=is_current,
        on_activity=on_activity,
        language=language,
        timer=timer,
        overlap_suspected=detect_overlap(message, awaiting),
        on_reply_sentence=on_reply_sentence,
    )
    outcome = "exception"
    try:
        handle_turn = getattr(agent, "handle_turn", None)
        if (
            settings.form_agent_enabled
            and handle_turn is not None
            and settings.llm_credentials_configured
        ):
            result = handle_turn(ctx)
            result.setdefault("ui_events", [])
        else:
            result = _process_message_deterministic(ctx)
        outcome = "ok"
        if resumed is not None:
            result["ui_events"] = [
                *resumed["ui_events"],
                *result.get("ui_events", []),
            ]
        language_events = language_module.persist(session_id, turn_id, language)
        if language_events:
            result["ui_events"] = [
                *language_events,
                *result.get("ui_events", []),
            ]
            _refresh_language_state(result, session_id)
        return result
    except FormMitraError as error:
        outcome = error.code
        raise
    finally:
        timer.log(outcome)


_LANGUAGE_STATE_KEYS = (
    "next_question",
    "response_language",
    "response_style",
    "language_locked",
    "candidates",
)


def _refresh_language_state(result: dict[str, Any], session_id: str) -> None:
    """Re-reads state after the language was persisted.

    The state built during the turn used the previous language, so the
    language-dependent fields (next question, spellbacks) are replaced, both
    in `state` and in the copies spread at the top level of the result.
    """
    fresh = get_state(session_id)
    if isinstance(result.get("state"), dict):
        result["state"] = fresh
    for key in _LANGUAGE_STATE_KEYS:
        if key in result:
            result[key] = fresh[key]


def single_speaker_response(ctx: TurnContext) -> dict[str, Any]:
    """Asks for a single speaker and proposes nothing (stream 06).

    Args:
        ctx: The turn context; `overlap_suspected` is True.

    Returns:
        A turn response with no changes. The form is untouched.

    Raises:
        FormMitraError: The turn was superseded (GENERATION_CANCELLED).
    """
    if ctx.is_current is not None and not ctx.is_current():
        raise FormMitraError(
            "GENERATION_CANCELLED",
            reply("generation_cancelled"),
            status_code=409,
        )
    state = get_state(ctx.session_id)
    text = reply(
        "turn.single_speaker", confirmation.lang_for(_style(ctx.language))
    )
    return {
        "ok": True,
        "code": "OVERLAP_SUSPECTED",
        "session_id": ctx.session_id,
        "revision": state["revision"],
        "mode": state.get("mode"),
        "state": state,
        "reply": text,
        "message": text,
        "assistant_message": text,
        "changes": [],
        "errors": [],
        "source": None,
        "agent_mode": "turn_control",
        "retrieved_chunk_ids": [],
        "next_action": "none",
        "ui_events": [],
    }


def _rag_phase_emitter(
    turn_id: str, on_activity: ActivityCallback | None
) -> Callable[[str], None]:
    def emit(phase: str) -> None:
        if on_activity is None:
            return
        try:
            on_activity(Activity(turn_id, Op.RAG, phase))  # type: ignore[arg-type]
        except Exception:
            logger.debug("Activity callback failed for turn {}", turn_id)

    return emit


def _dependent_targets(field_ids: list[str]) -> list[str]:
    """Lists official-language fields derived from the given fields."""
    targets: list[str] = []
    for field_id in field_ids:
        if field_id == "constituency.state_ut":
            targets.extend(TRANSLITERATION_TARGETS.values())
        elif field_id in TRANSLITERATION_TARGETS:
            targets.append(TRANSLITERATION_TARGETS[field_id])
    return [t for t in dict.fromkeys(targets) if t in FIELD_MAP]


def _delete_stale_official_names(
    db: Any,
    session_id: str,
    changed_ids: list[str],
    committed_ids: list[str],
    fields: dict[str, Any],
) -> None:
    """Drops committed official-language names derived from changed fields.

    A new spelling is then planned from the corrected English name or state.
    Targets committed in the same batch are kept.
    """
    stale = [
        target
        for target in _dependent_targets(changed_ids)
        if target in fields and target not in committed_ids
    ]
    if not stale:
        return
    db.executemany(
        "DELETE FROM field_values WHERE session_id=? AND field_id=?",
        [(session_id, target) for target in stale],
    )
    for target in stale:
        fields.pop(target, None)


def _prune_inapplicable(
    db: Any, session_id: str, committed_ids: list[str], fields: dict[str, Any]
) -> None:
    """Removes everything held for fields a parent change made irrelevant.

    Deletes the committed values, candidates and pending clarification of
    dependent fields whose `required_if` or opt-in group no longer holds, and
    repoints `awaiting` when it referred to one of them. `fields` is updated
    in place.
    """
    changed = set(committed_ids)
    dropped: list[str] = []
    for field in FIELDS:
        parents = {OPT_IN_BY_GROUP.get(field.group)}
        if field.required_if is not None:
            parents.add(parse_required_if(field.required_if)[0])
        if not (parents & changed) or field.field_id in changed:
            continue
        if not is_applicable(field, fields):
            dropped.append(field.field_id)
    if not dropped:
        return
    db.executemany(
        "DELETE FROM field_values WHERE session_id=? AND field_id=?",
        [(session_id, field_id) for field_id in dropped],
    )
    for field_id in dropped:
        fields.pop(field_id, None)
    _delete_candidates(db, session_id, dropped)
    _clear_pending_clarification(db, session_id, dropped)
    awaiting = db.execute(
        "SELECT awaiting FROM sessions WHERE id=?", (session_id,)
    ).fetchone()["awaiting"] or ""
    if awaiting.startswith("confirm:"):
        _set_awaiting_db(db, session_id, _confirm_awaiting(db, session_id))
    elif awaiting.startswith("field:") and awaiting[6:] in dropped:
        pending = next_field(fields)
        _set_awaiting_db(
            db, session_id, f"field:{pending}" if pending else None
        )


def _commit_updates(
    db: Any,
    session_id: str,
    updates: list[FieldUpdate] | list[dict[str, Any]],
    *,
    fields: dict[str, Any],
    revision: int,
    turn_id: str,
    timer: TurnTimer | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], int]:
    """Commits updates inside the caller's transaction.

    Normalizes each update, writes it as confirmed, bumps the revision, revokes
    approvals, stales documents and records a field_committed event. `fields`
    is updated in place.

    Returns:
        The committed entries, the per-field errors, and the new revision.
    """

    def lap(stage: str) -> None:
        if timer is not None:
            timer.lap(stage)

    committed: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    before = dict(fields)
    session_mode = db.execute(
        "SELECT mode FROM sessions WHERE id=?", (session_id,)
    ).fetchone()
    if session_mode is not None and session_mode["mode"] == "PAUSED":
        # Never silently un-pause: the caller must resume the session.
        return (
            [],
            [
                {
                    "field_id": update["field_id"],
                    "code": "SESSION_PAUSED",
                    "message": reply("paused_no_edit"),
                }
                for update in updates
            ],
            revision,
        )
    for update in updates:
        field_id = update["field_id"]
        field = FIELD_MAP.get(field_id)
        if field is None:
            errors.append(
                {
                    "field_id": field_id,
                    "code": "UNKNOWN_FIELD",
                    "message": "Unknown field",
                }
            )
            continue
        if field.manual_only:
            errors.append(
                {
                    "field_id": field_id,
                    "code": "MANUAL_FIELD",
                    "message": reply("manual_field"),
                }
            )
            continue
        status = "confirmed"
        if update["value"] is None:
            if field.required or is_required(field, fields):
                errors.append(
                    {
                        "field_id": field_id,
                        "code": "FIELD_REQUIRED",
                        "message": reply("field_required", label=field.label),
                    }
                )
                continue
            normalized = None
            status = "not_applicable"
        else:
            try:
                normalized = normalize_value(field_id, update["value"])
            except ValueError as error:
                errors.append(
                    {
                        "field_id": field_id,
                        "code": "INVALID_VALUE",
                        "message": str(error),
                    }
                )
                lap("field_normalize")
                continue
        lap("field_normalize")
        revision += 1
        db.execute(
            """
            INSERT INTO field_values(
                session_id,field_id,value_json,status,source_turn_id,
                updated_revision)
            VALUES(?,?,?,?,?,?)
            ON CONFLICT(session_id,field_id) DO UPDATE SET
                value_json=excluded.value_json,status=excluded.status,
                source_turn_id=excluded.source_turn_id,
                updated_revision=excluded.updated_revision,
                last_confirmed_at=CURRENT_TIMESTAMP
            """,
            (
                session_id,
                field_id,
                encode_json(normalized),
                status,
                turn_id,
                revision,
            ),
        )
        fields[field_id] = normalized
        committed.append(
            {"field_id": field_id, "value": normalized, "status": status}
        )
        lap("field_commit")
    if committed:
        db.execute("DELETE FROM approvals WHERE session_id=?", (session_id,))
        db.execute(
            "UPDATE documents SET stale=1 WHERE session_id=?", (session_id,)
        )
        db.execute(
            "UPDATE sessions SET revision=?,mode='FILL',active_field=?,"
            "completed_at=NULL,ended_reason=CASE WHEN ended_reason="
            "'completed' THEN NULL ELSE ended_reason END,"
            "updated_at=CURRENT_TIMESTAMP WHERE id=?",
            (revision, next_field(fields), session_id),
        )
        add_event(
            db,
            session_id,
            "field_committed",
            revision,
            {"turn_id": turn_id, "updates": committed},
        )
        committed_ids = [item["field_id"] for item in committed]
        # A committed field has no live candidate and nothing left to clarify.
        _delete_candidates(db, session_id, committed_ids)
        _clear_pending_clarification(db, session_id, committed_ids)
        # An official-language spelling (or manual marker) derived from a
        # name or state that just changed is out of date.
        _delete_candidates(db, session_id, _dependent_targets(committed_ids))
        changed_ids = [
            field_id
            for field_id in committed_ids
            if field_id not in before or before[field_id] != fields[field_id]
        ]
        _delete_stale_official_names(
            db, session_id, changed_ids, committed_ids, fields
        )
        _prune_inapplicable(db, session_id, changed_ids, fields)
        # Another field's commit does not change what a candidate says, so
        # the remaining live candidates stay confirmable.
        db.execute(
            "UPDATE field_candidates SET created_revision=? WHERE "
            "session_id=? AND status IN ('candidate','requires_confirmation')",
            (revision, session_id),
        )
    lap("field_commit")
    return committed, errors, revision


def _tool_result(
    db: Any,
    session_id: str,
    *,
    ok: bool,
    code: str,
    message: str,
    committed: list[dict[str, Any]] | None = None,
    needs_confirmation: list[dict[str, Any]] | None = None,
    clarifications: list[Ambiguity] | None = None,
    invalid: list[dict[str, Any]] | None = None,
    ui_events: list[dict[str, Any]] | None = None,
    next_action: str | None = None,
) -> ToolResult:
    session = _session_row(db, session_id)
    pending = next_field(_values(db, session_id))
    clarifications = clarifications or []
    needs_confirmation = needs_confirmation or []
    if next_action is None:
        if clarifications:
            next_action = "clarify"
        elif needs_confirmation:
            next_action = "confirm"
        else:
            next_action = "ask_field" if pending else "review"
    return {
        "ok": ok,
        "code": code,
        "message": message,
        "session_id": session_id,
        "revision": int(session["revision"]),
        "committed": committed or [],
        "needs_confirmation": needs_confirmation,
        "clarifications": clarifications,
        "invalid": invalid or [],
        "all_required_confirmed": next_field(
            _values(db, session_id), include_optional=False
        )
        is None,
        "next_action": next_action,
        "ui_events": ui_events or [],
    }


def _tool_key(tool: str, idempotency_key: str) -> str:
    """Namespaces a tool call's key so it cannot collide with a turn key."""
    return f"tool:{tool}:{idempotency_key}"


def _stale_result(db: Any, session_id: str) -> ToolResult:
    return _tool_result(
        db,
        session_id,
        ok=False,
        code="STALE_REVISION",
        message=reply("stale_revision"),
    )


def _check_current(is_current: Callable[[], bool] | None) -> None:
    if is_current is not None and not is_current():
        raise FormMitraError(
            "GENERATION_CANCELLED",
            reply("generation_cancelled"),
            status_code=409,
        )


_PENDING_STATUSES = ("candidate", "requires_confirmation")
_MANUAL_KIND = "manually_required"


@dataclasses.dataclass
class _Staged:
    """What a proposal, confirmation or rejection did inside one transaction.

    Attributes:
        revision: Revision after any commits.
        committed: Entries committed to field_values.
        errors: Per-field validation errors.
        needs_confirmation: Candidates the user must confirm.
        clarifications: Ambiguities the user must clear up.
        ui_events: Events for the client (CONTRACTS section 7).
        confirmed_ids: Fields committed from a confirmed candidate.
        rejected_ids: Candidates discarded at the user's request.
        stale_ids: Candidates that were not confirmed because they were stale.
        same_turn_ids: Candidates not confirmed because they were proposed
            in this same turn, so the user has not heard them read back.
        notices: Extra sentences to speak, e.g. a manual-field instruction.
        retry: True when the user's answer was not a clear yes or no.
    """

    revision: int
    committed: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    errors: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    needs_confirmation: list[dict[str, Any]] = dataclasses.field(
        default_factory=list
    )
    clarifications: list[Ambiguity] = dataclasses.field(default_factory=list)
    ui_events: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    confirmed_ids: list[str] = dataclasses.field(default_factory=list)
    rejected_ids: list[str] = dataclasses.field(default_factory=list)
    stale_ids: list[str] = dataclasses.field(default_factory=list)
    same_turn_ids: list[str] = dataclasses.field(default_factory=list)
    notices: list[str] = dataclasses.field(default_factory=list)
    retry: bool = False


def _style(language: TurnLanguage | None) -> str:
    return language.style if language is not None else "english"


def _candidate_rows(
    db: Any,
    session_id: str,
    field_ids: list[str],
    statuses: tuple[str, ...] = _PENDING_STATUSES,
) -> list[Any]:
    return [
        row
        for row in db.execute(
            "SELECT * FROM field_candidates WHERE session_id=?", (session_id,)
        ).fetchall()
        if row["field_id"] in field_ids and row["status"] in statuses
    ]


def _live_candidate_ids(db: Any, session_id: str) -> set[str]:
    return {
        row["field_id"]
        for row in db.execute(
            "SELECT field_id,status FROM field_candidates WHERE session_id=?",
            (session_id,),
        ).fetchall()
        if row["status"] in _PENDING_STATUSES
    }


def _pending_confirm_ids(db: Any, session_id: str) -> list[str]:
    """Fields awaiting confirmation, in form order."""
    waiting = {
        row["field_id"]
        for row in db.execute(
            "SELECT field_id FROM field_candidates "
            "WHERE session_id=? AND status='requires_confirmation'",
            (session_id,),
        ).fetchall()
    }
    return [field.field_id for field in FIELDS if field.field_id in waiting]


def _delete_candidates(db: Any, session_id: str, field_ids: list[str]) -> None:
    db.executemany(
        "DELETE FROM field_candidates WHERE session_id=? AND field_id=?",
        [(session_id, field_id) for field_id in field_ids],
    )


def _write_candidate(
    db: Any,
    session_id: str,
    field_id: str,
    value: Any,
    status: str,
    *,
    turn_id: str,
    revision: int,
    ambiguity: dict[str, Any] | None = None,
) -> None:
    """Writes the one live candidate for a field, replacing any older one."""
    db.execute(
        "INSERT OR REPLACE INTO field_candidates(session_id,field_id,"
        "value_json,status,source_turn_id,created_revision,ambiguity_json) "
        "VALUES(?,?,?,?,?,?,?)",
        (
            session_id,
            field_id,
            encode_json(value),
            status,
            turn_id,
            revision,
            encode_json(ambiguity) if ambiguity is not None else None,
        ),
    )


def _mark_manual(
    db: Any, session_id: str, field_id: str, *, turn_id: str, revision: int
) -> None:
    """Marks a field as one the user fills in by hand on the official form."""
    _write_candidate(
        db,
        session_id,
        field_id,
        None,
        "invalid",
        turn_id=turn_id,
        revision=revision,
        ambiguity={
            "field_id": field_id,
            "kind": _MANUAL_KIND,
            "heard": {},
            "options": [],
        },
    )


def _set_pending_clarification(
    db: Any, session_id: str, ambiguity: Ambiguity
) -> None:
    db.execute(
        "UPDATE sessions SET pending_clarification_json=? WHERE id=?",
        (encode_json(ambiguity), session_id),
    )


def _clear_pending_clarification(
    db: Any, session_id: str, field_ids: list[str]
) -> None:
    """Clears the stored clarification when one of `field_ids` resolved it."""
    row = db.execute(
        "SELECT pending_clarification_json FROM sessions WHERE id=?",
        (session_id,),
    ).fetchone()
    pending = decode_json(row["pending_clarification_json"]) if row else None
    if pending and pending.get("field_id") in field_ids:
        db.execute(
            "UPDATE sessions SET pending_clarification_json=NULL WHERE id=?",
            (session_id,),
        )


def _stage_updates(
    db: Any,
    session_id: str,
    updates: list[FieldUpdate] | list[dict[str, Any]],
    *,
    fields: dict[str, Any],
    revision: int,
    turn_id: str,
    style: str = "english",
    source: str = "user",
    precomputed: dict[str, NormalizeResult] | None = None,
    timer: TurnTimer | None = None,
) -> _Staged:
    """Applies the confirmation policy to proposed values.

    Runs inside the caller's transaction. Self-corrections are resolved and
    each value is normalized. Low-risk valid values commit; high-risk valid
    values become requires_confirmation candidates; ambiguous values become
    candidates plus a clarification; invalid values are reported and never
    written (validate before write). Nothing high-risk reaches field_values.

    Args:
        db: The open connection (the caller's transaction).
        session_id: The draft session.
        updates: Proposed values. A value of None skips an optional field.
        fields: Confirmed values; updated in place when values commit.
        revision: Current revision.
        turn_id: The proposing turn.
        style: Reply style for spellbacks.
        source: "user" or "transliteration".
        precomputed: Normalization results to use instead of normalizing the
            raw value (used when merging a clarification answer).
        timer: Optional turn timer.

    Returns:
        What happened. `revision` is the revision after commits.
    """
    staged = _Staged(revision=revision)
    live_before = _live_candidate_ids(db, session_id)
    to_commit: list[dict[str, Any]] = []
    writes: list[tuple[str, Any, str, dict[str, Any] | None]] = []
    for update in updates:
        field_id = update["field_id"]
        field = FIELD_MAP.get(field_id)
        value = update["value"]
        if field is None or field.manual_only or value is None:
            to_commit.append({"field_id": field_id, "value": value})
            continue
        raw = resolve_self_corrections(str(value))
        if precomputed and field_id in precomputed:
            result = precomputed[field_id]
        else:
            result = normalize_field(field, raw)
        if result.ambiguity is not None:
            ambiguity = result.ambiguity
            writes.append((field_id, raw, "candidate", dict(ambiguity)))
            staged.clarifications.append(ambiguity)
        elif result.error is not None:
            # Validate before write: a failing value touches nothing in the
            # form. The reason goes back to the caller, which re-asks.
            staged.errors.append(
                {
                    "field_id": field_id,
                    "code": result.code or "INVALID_VALUE",
                    "message": result.error,
                    "heard": raw,
                }
            )
        elif confirmation.needs_confirmation(field, result, source):
            writes.append(
                (field_id, result.value, "requires_confirmation", None)
            )
            staged.needs_confirmation.append(
                {
                    "field_id": field_id,
                    "value": result.value,
                    "spellback": confirmation.spellback(
                        field_id, result.value, style
                    ),
                    "transliteration": source == "transliteration",
                }
            )
        else:
            to_commit.append({"field_id": field_id, "value": result.value})
    if to_commit:
        committed, errors, revision = _commit_updates(
            db,
            session_id,
            to_commit,
            fields=fields,
            revision=revision,
            turn_id=turn_id,
            timer=timer,
        )
        staged.committed = committed
        staged.errors.extend(errors)
    staged.revision = revision
    for field_id, value, status, ambiguity in writes:
        _write_candidate(
            db,
            session_id,
            field_id,
            value,
            status,
            turn_id=turn_id,
            revision=revision,
            ambiguity=ambiguity,
        )
    replaced = [
        field_id
        for field_id in dict.fromkeys(
            [w[0] for w in writes]
            + [item["field_id"] for item in staged.committed]
        )
        if field_id in live_before
    ]
    if replaced:
        staged.ui_events.append(
            {
                "type": "candidate_cleared",
                "field_ids": replaced,
                "reason": "superseded",
            }
        )
    for item in staged.needs_confirmation:
        staged.ui_events.append(
            {
                "type": "field_confirmation_needed",
                "turn_id": turn_id,
                "field_id": item["field_id"],
                "value": item["value"],
                "spellback": item["spellback"],
                "reason": (
                    "transliteration"
                    if item["transliteration"]
                    else "high_risk"
                ),
            }
        )
    _clear_pending_clarification(
        db, session_id, [item["field_id"] for item in staged.needs_confirmation]
    )
    for ambiguity in staged.clarifications:
        _set_pending_clarification(db, session_id, ambiguity)
        staged.ui_events.append(
            {
                "type": "clarification_needed",
                "turn_id": turn_id,
                "field_id": ambiguity["field_id"],
                "kind": ambiguity["kind"],
                "heard": ambiguity["heard"],
                "options": ambiguity["options"],
            }
        )
    return staged


@dataclasses.dataclass(frozen=True)
class _TranslitPlan:
    """The official-language spelling worked out before the transaction.

    All fields None means the field is filled in by hand.
    """

    script: str | None
    lang: str | None
    text: str | None


_STATE_FIELD = "constituency.state_ut"


def _plan_transliterations(
    session_id: str, field_ids: list[str]
) -> dict[str, _TranslitPlan]:
    """Looks up official-language spellings for names being confirmed.

    Runs before the write transaction opens, because it may call the network.
    A plan is made when an English name is confirmed and the state is known,
    or when the state is confirmed and a name is already confirmed.

    Args:
        session_id: The draft session.
        field_ids: Fields about to be confirmed.

    Returns:
        For each source field, the plan. Empty when the state is unknown.
    """
    all_sources = [
        source
        for source, target in TRANSLITERATION_TARGETS.items()
        if target in FIELD_MAP
    ]
    if not any(f in all_sources or f == _STATE_FIELD for f in field_ids):
        return {}
    with connect() as db:
        values = _values(db, session_id)
        rows = {
            row["field_id"]: row
            for row in _candidate_rows(
                db,
                session_id,
                [*field_ids, *all_sources, *TRANSLITERATION_TARGETS.values()],
                _PENDING_STATUSES + ("invalid",),
            )
        }
    state_row = rows.get(_STATE_FIELD) if _STATE_FIELD in field_ids else None
    state = (
        decode_json(state_row["value_json"])
        if state_row is not None
        and state_row["status"] == "requires_confirmation"
        else values.get(_STATE_FIELD)
    )
    if not state:
        return {}
    script = confirmation.official_script(state)
    plan: dict[str, _TranslitPlan] = {}
    for source in all_sources:
        target = TRANSLITERATION_TARGETS[source]
        row = rows.get(source)
        # A committed official-language name is kept unless its source name
        # or the state is being changed, which makes it stale.
        source_changing = (
            source in field_ids
            and row is not None
            and row["status"] == "requires_confirmation"
            and decode_json(row["value_json"]) != values.get(source)
        ) or (_STATE_FIELD in field_ids and state != values.get(_STATE_FIELD))
        if target in values and not source_changing:
            continue
        if source in field_ids and row is not None:
            if row["status"] != "requires_confirmation":
                continue
            name = decode_json(row["value_json"])
        elif _STATE_FIELD in field_ids and source in values:
            name = values[source]
        else:
            continue
        if script is None:
            plan[source] = _TranslitPlan(None, None, None)
            continue
        plan[source] = _TranslitPlan(
            script[1],
            script[0],
            confirmation.transliterate_name(str(name), script[0]),
        )
    return plan


def _apply_transliterations(
    db: Any,
    session_id: str,
    plan: dict[str, _TranslitPlan],
    staged: _Staged,
    *,
    requested: list[str],
    turn_id: str,
    style: str,
) -> None:
    """Turns planned spellings into confirmation candidates or manual fields."""
    for source_id, item_plan in plan.items():
        # A name confirmed in this call, or a name confirmed earlier when the
        # state is confirmed now.
        allowed = source_id in staged.confirmed_ids or (
            _STATE_FIELD in staged.confirmed_ids and source_id not in requested
        )
        if not allowed:
            continue
        target = TRANSLITERATION_TARGETS[source_id]
        text = item_plan.text
        if item_plan.script is None or not text:
            _mark_manual(
                db,
                session_id,
                target,
                turn_id=turn_id,
                revision=staged.revision,
            )
            staged.notices.append(
                reply("translit.manual", confirmation.lang_for(style))
            )
            staged.ui_events.append(_manual_event(turn_id, target, source_id))
            continue
        _write_candidate(
            db,
            session_id,
            target,
            text,
            "requires_confirmation",
            turn_id=turn_id,
            revision=staged.revision,
        )
        item = {
            "field_id": target,
            "value": text,
            "spellback": confirmation.spellback(target, text, style),
            "transliteration": True,
        }
        staged.needs_confirmation.append(item)
        staged.ui_events.append(
            {
                "type": "transliteration_proposed",
                "turn_id": turn_id,
                "field_id": target,
                "source_field_id": source_id,
                "script": item_plan.script,
                "lang": item_plan.lang,
                "value": text,
            }
        )
        staged.ui_events.append(
            {
                "type": "field_confirmation_needed",
                "turn_id": turn_id,
                "field_id": target,
                "value": text,
                "spellback": item["spellback"],
                "reason": "transliteration",
            }
        )


def _confirm_in_tx(
    db: Any,
    session_id: str,
    field_ids: list[str],
    *,
    fields: dict[str, Any],
    revision: int,
    turn_id: str,
    style: str,
    plan: dict[str, _TranslitPlan],
    timer: TurnTimer | None = None,
) -> _Staged:
    """Commits live candidates that are not stale, in the caller's transaction.

    Args:
        db: The open connection.
        session_id: The draft session.
        field_ids: Fields to confirm.
        fields: Confirmed values; updated in place.
        revision: Current revision. A candidate made at another revision is
            stale and is not committed.
        turn_id: The confirming turn.
        style: Reply style.
        plan: Output of `_plan_transliterations`.
        timer: Optional turn timer.

    Returns:
        What was committed, which candidates were stale, and any follow-up
        proposals (official-language spelling).
    """
    staged = _Staged(revision=revision)
    rows = _candidate_rows(
        db, session_id, field_ids, ("requires_confirmation",)
    )
    # A candidate proposed in this very turn has not been read back to the
    # user yet, so it can never be confirmed in the same turn.
    staged.same_turn_ids = [
        row["field_id"] for row in rows if row["source_turn_id"] == turn_id
    ]
    eligible = [
        row for row in rows if row["field_id"] not in staged.same_turn_ids
    ]
    fresh = [row for row in eligible if row["created_revision"] == revision]
    staged.stale_ids = [
        row["field_id"]
        for row in eligible
        if row["created_revision"] != revision
    ]
    if staged.stale_ids:
        _delete_candidates(db, session_id, staged.stale_ids)
        staged.ui_events.append(
            {
                "type": "candidate_cleared",
                "field_ids": list(staged.stale_ids),
                "reason": "stale",
            }
        )
    fresh_ids = [row["field_id"] for row in fresh]
    outdated = [
        row["field_id"]
        for row in _candidate_rows(
            db,
            session_id,
            _dependent_targets(fresh_ids),
            _PENDING_STATUSES + ("invalid",),
        )
        if row["field_id"] not in fresh_ids
    ]
    if fresh:
        committed, errors, new_revision = _commit_updates(
            db,
            session_id,
            [
                {
                    "field_id": row["field_id"],
                    "value": decode_json(row["value_json"]),
                }
                for row in fresh
            ],
            fields=fields,
            revision=revision,
            turn_id=turn_id,
            timer=timer,
        )
        staged.committed = committed
        staged.errors = errors
        staged.revision = new_revision
        if outdated:
            staged.ui_events.append(
                {
                    "type": "candidate_cleared",
                    "field_ids": outdated,
                    "reason": "stale",
                }
            )
        staged.confirmed_ids = [item["field_id"] for item in committed]
    if staged.confirmed_ids:
        staged.ui_events.append(
            {
                "type": "candidate_cleared",
                "field_ids": list(staged.confirmed_ids),
                "reason": "confirmed",
            }
        )
        _apply_transliterations(
            db,
            session_id,
            plan,
            staged,
            requested=field_ids,
            turn_id=turn_id,
            style=style,
        )
    return staged


def _reject_in_tx(
    db: Any,
    session_id: str,
    field_ids: list[str],
    *,
    turn_id: str,
    style: str = "english",
) -> _Staged:
    """Discards candidates in the caller's transaction.

    A rejected official-language spelling turns the field into a manual one.
    """
    revision = int(_session_row(db, session_id)["revision"])
    staged = _Staged(revision=revision)
    rows = _candidate_rows(
        db, session_id, field_ids, _PENDING_STATUSES + ("invalid",)
    )
    removed = [row["field_id"] for row in rows if not _is_manual_marker(row)]
    _delete_candidates(db, session_id, removed)
    _clear_pending_clarification(db, session_id, removed)
    staged.rejected_ids = removed
    if removed:
        staged.ui_events.append(
            {
                "type": "candidate_cleared",
                "field_ids": removed,
                "reason": "rejected",
            }
        )
    for field_id in removed:
        if field_id in TRANSLITERATION_TARGETS.values():
            _mark_manual(
                db, session_id, field_id, turn_id=turn_id, revision=revision
            )
            staged.notices.append(
                reply("translit.manual", confirmation.lang_for(style))
            )
            source = next(
                (
                    k
                    for k, v in TRANSLITERATION_TARGETS.items()
                    if v == field_id
                ),
                None,
            )
            staged.ui_events.append(_manual_event(turn_id, field_id, source))
    return staged


def _manual_event(
    turn_id: str, field_id: str, source_field_id: str | None
) -> dict[str, Any]:
    return {
        "type": "field_manual_required",
        "turn_id": turn_id,
        "field_id": field_id,
        "source_field_id": source_field_id,
        "reason": "transliteration_unavailable",
    }


def _is_manual_marker(row: Any) -> bool:
    ambiguity = decode_json(row["ambiguity_json"])
    return bool(ambiguity) and ambiguity.get("kind") == _MANUAL_KIND


def _set_awaiting_db(db: Any, session_id: str, awaiting: str | None) -> None:
    db.execute(
        "UPDATE sessions SET awaiting=? WHERE id=?", (awaiting, session_id)
    )


def _confirm_awaiting(db: Any, session_id: str) -> str | None:
    ids = _pending_confirm_ids(db, session_id)
    return "confirm:" + ",".join(ids) if ids else None


def _commit_result(
    db: Any,
    session_id: str,
    committed: list[dict[str, Any]],
    errors: list[dict[str, str]],
    ui_events: list[dict[str, Any]] | None = None,
) -> ToolResult:
    if committed:
        code, message = "COMMITTED", "Committed field values."
    elif errors:
        code, message = "INVALID", errors[0]["message"]
        if errors[0].get("code") == "SESSION_PAUSED":
            code = "SESSION_PAUSED"
    else:
        code, message = "NO_CHANGES", "No field values changed."
    return _tool_result(
        db,
        session_id,
        ok=bool(committed) or not errors,
        code=code,
        message=message,
        committed=committed,
        invalid=list(errors),
        ui_events=ui_events,
    )


def _staged_result(db: Any, session_id: str, staged: _Staged) -> ToolResult:
    """Builds the ToolResult for a proposal."""
    if staged.needs_confirmation:
        code, message = (
            "FIELD_REQUIRES_CONFIRMATION",
            "Read the value back and wait for the user to confirm it.",
        )
    elif staged.clarifications:
        code, message = (
            "CLARIFICATION_NEEDED",
            "Ask the user a short clarifying question.",
        )
    elif staged.committed:
        code, message = "COMMITTED", "Committed field values."
    elif staged.errors:
        code, message = "INVALID", staged.errors[0]["message"]
        if staged.errors[0].get("code") == "SESSION_PAUSED":
            code = "SESSION_PAUSED"
    else:
        code, message = "NO_CHANGES", "No field values changed."
    return _tool_result(
        db,
        session_id,
        ok=bool(
            staged.committed
            or staged.needs_confirmation
            or staged.clarifications
        )
        or not staged.errors,
        code=code,
        message=message,
        committed=staged.committed,
        needs_confirmation=[
            {k: v for k, v in item.items() if k != "transliteration"}
            for item in staged.needs_confirmation
        ],
        clarifications=staged.clarifications,
        invalid=list(staged.errors),
        ui_events=staged.ui_events,
    )


def propose_updates(
    session_id: str,
    updates: list[FieldUpdate],
    *,
    turn_id: str,
    expected_revision: int,
    idempotency_key: str,
    is_current: Callable[[], bool] | None = None,
    style: str = "english",
) -> ToolResult:
    """Normalizes proposed values and applies the confirmation policy.

    Self-corrections inside a value are resolved first. Low-risk valid values
    commit. High-risk valid values become `requires_confirmation` candidates
    (and `awaiting` becomes `confirm:<ids>`). Ambiguous values return
    clarifications. A value of None skips an optional field.

    Args:
        session_id: The draft session.
        updates: Proposed field values.
        turn_id: The turn making the proposal.
        expected_revision: Revision the caller last saw.
        idempotency_key: Replays return the first result.
        is_current: Returns False when a newer turn replaced this one.
        style: Reply style used for spellbacks.

    Returns:
        A ToolResult. Stale revisions return ok=False, code STALE_REVISION.
        code is FIELD_REQUIRES_CONFIRMATION when any value needs confirming.

    Raises:
        FormMitraError: The session is unknown or the turn was superseded.
    """
    with connect() as db:
        session = _session_row(db, session_id)
        key = _tool_key("propose_updates", idempotency_key)
        if cached := _cached_operation(db, session_id, key):
            return cached
        if expected_revision != session["revision"]:
            return _stale_result(db, session_id)
        fields = _values(db, session_id)
        staged = _stage_updates(
            db,
            session_id,
            updates,
            fields=fields,
            revision=int(session["revision"]),
            turn_id=turn_id,
            style=style,
        )
        _check_current(is_current)
        if staged.needs_confirmation:
            _set_awaiting_db(db, session_id, _confirm_awaiting(db, session_id))
        result = _staged_result(db, session_id, staged)
        _save_operation(db, session_id, key, result)
    return result


def confirm_candidates(
    session_id: str,
    field_ids: list[str],
    *,
    turn_id: str,
    expected_revision: int,
    idempotency_key: str,
    is_current: Callable[[], bool] | None = None,
    style: str = "english",
) -> ToolResult:
    """Commits the live `requires_confirmation` candidates for the fields.

    A candidate made at an older revision is stale and is not committed.
    After a name is confirmed, its official-language spelling may be proposed
    as a new candidate (see `confirmation.STATE_OFFICIAL_SCRIPT`).

    Args:
        session_id: The draft session.
        field_ids: Fields whose candidates to confirm.
        turn_id: The confirming turn.
        expected_revision: Revision the caller last saw.
        idempotency_key: Replays return the first result.
        is_current: Returns False when a newer turn replaced this one.
        style: Reply style used for spellbacks.

    Returns:
        A ToolResult. code is NO_CANDIDATES when nothing was pending,
        STALE_CANDIDATE when the candidate's revision no longer matches, and
        FIELD_REQUIRES_CONFIRMATION when a follow-up proposal was made.
    """
    key = _tool_key("confirm_candidates", idempotency_key)
    with connect() as db:
        session = _session_row(db, session_id)
        if cached := _cached_operation(db, session_id, key):
            return cached
        if expected_revision != session["revision"]:
            return _stale_result(db, session_id)
        read_back = [
            row["field_id"]
            for row in _candidate_rows(
                db, session_id, field_ids, ("requires_confirmation",)
            )
            if row["source_turn_id"] != turn_id
        ]
    # The plan may call the network, so it runs after the cheap checks.
    plan = _plan_transliterations(session_id, read_back)
    with connect() as db:
        session = _session_row(db, session_id)
        if cached := _cached_operation(db, session_id, key):
            return cached
        if expected_revision != session["revision"]:
            return _stale_result(db, session_id)
        staged = _confirm_in_tx(
            db,
            session_id,
            field_ids,
            fields=_values(db, session_id),
            revision=int(session["revision"]),
            turn_id=turn_id,
            style=style,
            plan=plan,
        )
        _check_current(is_current)
        if staged.same_turn_ids and not staged.committed:
            result = _tool_result(
                db,
                session_id,
                ok=False,
                code="NOT_READ_BACK",
                message=(
                    "These values were proposed this turn. Read them back "
                    "and wait for the user to confirm on the next turn."
                ),
                invalid=[
                    {"field_id": field_id, "message": "NOT_READ_BACK"}
                    for field_id in staged.same_turn_ids
                ],
            )
        elif staged.stale_ids and not staged.committed:
            result = _tool_result(
                db,
                session_id,
                ok=False,
                code="STALE_CANDIDATE",
                message="The candidate is out of date; propose it again.",
                invalid=[
                    {"field_id": field_id, "message": "STALE_CANDIDATE"}
                    for field_id in staged.stale_ids
                ],
                ui_events=staged.ui_events,
            )
            _set_awaiting_db(db, session_id, _confirm_awaiting(db, session_id))
        elif not staged.committed and not staged.errors:
            result = _tool_result(
                db,
                session_id,
                ok=True,
                code="NO_CANDIDATES",
                message="There are no pending candidates to confirm.",
            )
        else:
            if staged.committed:
                _set_awaiting_db(
                    db, session_id, _confirm_awaiting(db, session_id)
                )
            result = _staged_result(db, session_id, staged)
        _save_operation(db, session_id, key, result)
    return result


def reject_candidates(
    session_id: str,
    field_ids: list[str],
    *,
    turn_id: str,
    style: str = "english",
) -> ToolResult:
    """Discards the live candidates for the given fields.

    A rejected official-language spelling makes that field manual.

    Args:
        session_id: The draft session.
        field_ids: Fields whose candidates to discard.
        turn_id: The rejecting turn.
        style: Reply style for any notice.

    Returns:
        A ToolResult listing a candidate_cleared event for removed fields.
    """
    with connect() as db:
        staged = _reject_in_tx(
            db, session_id, field_ids, turn_id=turn_id, style=style
        )
        if staged.rejected_ids:
            _set_awaiting_db(db, session_id, _confirm_awaiting(db, session_id))
        return _tool_result(
            db,
            session_id,
            ok=True,
            code="REJECTED" if staged.rejected_ids else "NO_CANDIDATES",
            message=(
                "Discarded pending candidates."
                if staged.rejected_ids
                else "There are no pending candidates to reject."
            ),
            ui_events=staged.ui_events,
        )


def clarify_pending(
    session_id: str, ambiguity: Ambiguity, *, turn_id: str
) -> ToolResult:
    """Records an unresolved ambiguity. Never writes a field value.

    Args:
        session_id: The draft session.
        ambiguity: What was heard and why it cannot be trusted.
        turn_id: The turn that found the ambiguity.

    Returns:
        A ToolResult with next_action "clarify".
    """
    with connect() as db:
        _session_row(db, session_id)
        db.execute(
            "UPDATE sessions SET pending_clarification_json=?,"
            "updated_at=CURRENT_TIMESTAMP WHERE id=?",
            (encode_json(ambiguity), session_id),
        )
        return _tool_result(
            db,
            session_id,
            ok=True,
            code="CLARIFICATION_PENDING",
            message="Waiting for the user to clarify.",
            clarifications=[ambiguity],
            ui_events=[
                {
                    "type": "clarification_needed",
                    "turn_id": turn_id,
                    "field_id": ambiguity["field_id"],
                    "kind": ambiguity["kind"],
                    "heard": ambiguity["heard"],
                    "options": ambiguity["options"],
                }
            ],
        )


def skip_field(
    session_id: str,
    field_id: str,
    *,
    turn_id: str,
    expected_revision: int,
    idempotency_key: str,
) -> ToolResult:
    """Marks an optional field not_applicable.

    Args:
        session_id: The draft session.
        field_id: The field to skip. Required fields are rejected.
        turn_id: The skipping turn.
        expected_revision: Revision the caller last saw.
        idempotency_key: Replays return the first result.

    Returns:
        A ToolResult. Required or unknown fields return ok=False.
    """
    with connect() as db:
        session = _session_row(db, session_id)
        key = _tool_key("skip_field", idempotency_key)
        if cached := _cached_operation(db, session_id, key):
            return cached
        if expected_revision != session["revision"]:
            return _stale_result(db, session_id)
        field = FIELD_MAP.get(field_id)
        fields = _values(db, session_id)
        if (
            field is None
            or field.manual_only
            or field.required
            or is_required(field, fields)
        ):
            label = field.label if field else field_id
            message = (
                reply("field_required", label=label)
                if field
                else reply("unknown_field", field_id=field_id)
            )
            return _tool_result(
                db,
                session_id,
                ok=False,
                code="FIELD_REQUIRED" if field else "UNKNOWN_FIELD",
                message=message,
                invalid=[{"field_id": field_id, "message": message}],
            )
        committed, errors, _ = _commit_updates(
            db,
            session_id,
            [{"field_id": field_id, "value": None}],
            fields=fields,
            revision=int(session["revision"]),
            turn_id=turn_id,
        )
        result = _commit_result(db, session_id, committed, errors)
        _save_operation(db, session_id, key, result)
    return result


_ATTACHMENT_FIELDS = (
    "dob.age_proof_type",
    "residence.proof_type",
    "photo.availability",
)


def get_missing_requirements(session_id: str) -> dict[str, Any]:
    """Lists what is still needed for a complete draft.

    Args:
        session_id: The draft session.

    Returns:
        A dict with `required_missing` and `optional_missing` field ids,
        `manual_actions` field ids, and `attachments` the user chose to attach.
    """
    with connect() as db:
        _session_row(db, session_id)
        values = _values(db, session_id)
    required_ids = required_field_ids(values)
    return {
        "required_missing": [
            field_id
            for field_id in required_ids
            if values.get(field_id) is None
        ],
        "optional_missing": [
            field.field_id
            for field in FIELDS
            if field.field_id not in required_ids
            and field.required_if is None
            and not field.manual_only
            and field.field_id not in values
            and group_applies(field, values)
        ],
        "manual_actions": [
            field.field_id for field in FIELDS if field.manual_only
        ],
        "attachment_checklist": attachment_checklist(values),
        "attachments": [
            {
                "field_id": field_id,
                "label": FIELD_MAP[field_id].label,
                "value": values[field_id],
            }
            for field_id in _ATTACHMENT_FIELDS
            if field_id in values
        ],
    }


def set_awaiting(session_id: str, awaiting: str | None) -> None:
    """Records what the bot's last question expects.

    Args:
        session_id: The draft session.
        awaiting: "field:<id>", "confirm:<ids>", "draft_consent",
            "export_approval", "reset_confirmation", or None.
    """
    with connect() as db:
        _session_row(db, session_id)
        db.execute(
            "UPDATE sessions SET awaiting=? WHERE id=?", (awaiting, session_id)
        )


_MODES = frozenset(STAGE_BY_MODE) | {"PAUSED"}


def set_mode(
    session_id: str, mode: str, *, turn_id: str, reason: str
) -> ToolResult:
    """Changes the session mode, supporting pause and resume.

    Moving to PAUSED stores the previous mode; from PAUSED only the stored mode
    may be resumed.

    Args:
        session_id: The draft session.
        mode: Target mode.
        turn_id: The turn requesting the change.
        reason: Why, for the event log.

    Returns:
        A ToolResult with a mode_changed event, or ok=False when the target is
        unknown or not allowed from the current mode.
    """
    with write_transaction() as db:
        return set_mode_in(db, session_id, mode, turn_id, reason)


def set_mode_in(
    db: Any, session_id: str, mode: str, turn_id: str, reason: str
) -> ToolResult:
    """Runs `set_mode` on an open write transaction."""
    session = _session_row(db, session_id)
    previous = session["mode"]
    if mode not in _MODES:
        message = reply("invalid_mode", mode=mode)
        return _tool_result(
            db, session_id, ok=False, code="INVALID_MODE", message=message
        )
    if mode == previous:
        return _tool_result(
            db,
            session_id,
            ok=True,
            code="MODE_UNCHANGED",
            message=f"Already in {mode}.",
        )
    paused_from = session["paused_from_mode"]
    if previous == "PAUSED" and paused_from and mode != paused_from:
        return _tool_result(
            db,
            session_id,
            ok=False,
            code="INVALID_MODE_TRANSITION",
            message=reply(
                "invalid_mode_transition", previous=previous, mode=mode
            ),
        )
    new_paused_from = previous if mode == "PAUSED" else None
    db.execute(
        "UPDATE sessions SET mode=?,paused_from_mode=?,"
        "updated_at=CURRENT_TIMESTAMP WHERE id=?",
        (mode, new_paused_from, session_id),
    )
    add_event(
        db,
        session_id,
        "mode_changed",
        session["revision"],
        {
            "turn_id": turn_id,
            "mode": mode,
            "previous_mode": previous,
            "reason": reason,
        },
    )
    return _tool_result(
        db,
        session_id,
        ok=True,
        code="MODE_CHANGED",
        message=f"Mode changed from {previous} to {mode}.",
        ui_events=[
            {
                "type": "mode_changed",
                "mode": mode,
                "previous_mode": previous,
                "reason": reason,
            }
        ],
    )


_RESUMABLE_END_REASONS = ("user_ended", "silence")


def resume_if_ended(session_id: str, *, turn_id: str) -> ToolResult | None:
    """Resumes a session that ended by the user or by silence.

    A pause the user asked for through the agent (no `ended_reason`) is left
    alone: it needs an explicit resume. The mode change and the clearing of
    `ended_reason` happen in one transaction.

    Args:
        session_id: The draft session.
        turn_id: The turn (or connection) that brought the user back.

    Returns:
        The `set_mode` result carrying the `mode_changed` event when the
        session was resumed, otherwise None.
    """
    with write_transaction() as db:
        session = _session_row(db, session_id)
        if (
            session["mode"] != "PAUSED"
            or session["ended_reason"] not in _RESUMABLE_END_REASONS
            or not session["paused_from_mode"]
        ):
            return None
        result = set_mode_in(
            db,
            session_id,
            session["paused_from_mode"],
            turn_id,
            "user_returned",
        )
        if result["ok"]:
            db.execute(
                "UPDATE sessions SET ended_reason=NULL WHERE id=?",
                (session_id,),
            )
        return result if result["ok"] else None


def _correction_updates(
    rows: list[Any], text: str
) -> list[dict[str, Any]] | None:
    """Maps a corrected value onto the candidates being confirmed.

    Returns:
        The updates, or None when it is unclear which candidate the user
        means (the caller asks again).
    """
    live = [row["field_id"] for row in rows]
    first, surname = "name.english_first_middle", "name.english_surname"
    words = text.split()
    if {first, surname} <= set(live) and len(words) > 1:
        return [
            {"field_id": first, "value": " ".join(words[:-1])},
            {"field_id": surname, "value": words[-1]},
        ]
    if len(live) == 1:
        return [{"field_id": live[0], "value": text}]
    if len(words) == 1:
        # One word for several candidates: it fixes the closest old value.
        scores = {
            row["field_id"]: difflib.SequenceMatcher(
                None,
                text.casefold(),
                str(decode_json(row["value_json"])).casefold(),
            ).ratio()
            for row in rows
        }
        best = max(scores, key=lambda field_id: scores[field_id])
        if scores[best] >= 0.4:
            return [{"field_id": best, "value": text}]
    return None


def _retry_staged(rows: list[Any], revision: int, style: str) -> _Staged:
    """Re-asks the open confirmation after an unclear answer."""
    staged = _Staged(revision=revision, retry=True)
    staged.needs_confirmation = [
        {
            "field_id": row["field_id"],
            "value": decode_json(row["value_json"]),
            "spellback": confirmation.spellback(
                row["field_id"], decode_json(row["value_json"]), style
            ),
            "transliteration": row["field_id"]
            in TRANSLITERATION_TARGETS.values(),
        }
        for row in rows
    ]
    return staged


def _answer_confirmation(
    db: Any,
    session_id: str,
    message: str,
    rows: list[Any],
    *,
    fields: dict[str, Any],
    revision: int,
    turn_id: str,
    style: str,
    plan: dict[str, _TranslitPlan],
    timer: TurnTimer | None,
) -> _Staged:
    """Handles the user's reply to "Is that correct?"."""
    live = [row["field_id"] for row in rows]
    verdict = confirmation.interpret_confirmation(message)
    if verdict == "yes":
        return _confirm_in_tx(
            db,
            session_id,
            live,
            fields=fields,
            revision=revision,
            turn_id=turn_id,
            style=style,
            plan=plan,
            timer=timer,
        )
    stage = functools.partial(
        _stage_updates,
        db,
        session_id,
        fields=fields,
        revision=revision,
        turn_id=turn_id,
        style=style,
        timer=timer,
    )
    if verdict == "no":
        _, rest = confirmation.split_negation(message)
        if rest and not is_bare_answer(rest.casefold()):
            updates = _correction_updates(rows, rest)
            if updates is None:
                return _retry_staged(rows, revision, style)
            return stage(updates)
        return _reject_in_tx(
            db, session_id, live, turn_id=turn_id, style=style
        )
    if len(live) == 1 and FIELD_MAP[live[0]].kind not in ("name", "text"):
        # A clean structured value (a date, PIN, ...) is a correction.
        result = normalize_field(
            FIELD_MAP[live[0]], resolve_self_corrections(message)
        )
        if result.error is None:
            return stage([{"field_id": live[0], "value": message}])
    return _retry_staged(rows, revision, style)


def _followup_turn(
    db: Any,
    session: Any,
    message: str,
    *,
    fields: dict[str, Any],
    revision: int,
    turn_id: str,
    style: str,
    plan: dict[str, _TranslitPlan],
    timer: TurnTimer | None,
) -> _Staged | None:
    """Handles a turn that answers the bot's last confirmation or question.

    The awaiting state takes precedence over field extraction.

    Returns:
        What happened, or None when the message is not such an answer.
    """
    session_id = session["id"]
    awaiting = session["awaiting"] or ""
    if awaiting.startswith("confirm:"):
        ids = [
            field_id
            for field_id in awaiting[len("confirm:") :].split(",")
            if field_id in FIELD_MAP
        ]
        rows = _candidate_rows(db, session_id, ids, ("requires_confirmation",))
        if rows:
            return _answer_confirmation(
                db,
                session_id,
                message,
                rows,
                fields=fields,
                revision=revision,
                turn_id=turn_id,
                style=style,
                plan=plan,
                timer=timer,
            )
    pending = decode_json(session["pending_clarification_json"])
    if pending and pending.get("field_id") in FIELD_MAP:
        field = FIELD_MAP[pending["field_id"]]
        text = resolve_self_corrections(message)
        result = confirmation.merge_clarification(field, pending, text)
        if result.error is not None and result.ambiguity is None:
            return None  # Not an answer to the clarification.
        if result.value is None and not confirmation.adds_information(
            pending, result
        ):
            return None  # Nothing new heard: treat as a fresh utterance.
        return _stage_updates(
            db,
            session_id,
            [{"field_id": field.field_id, "value": text}],
            fields=fields,
            revision=revision,
            turn_id=turn_id,
            style=style,
            precomputed={field.field_id: result},
            timer=timer,
        )
    return None


def _turn_next_action(
    staged: _Staged, triage: dict[str, Any], active: str | None
) -> str:
    if triage.get("previously_enrolled"):
        return "route_official"
    if staged.clarifications:
        return "clarify"
    if staged.needs_confirmation:
        return "confirm"
    return "answer_field" if active else "review"


def _confirmation_text(staged: _Staged, style: str) -> str:
    lang = confirmation.lang_for(style)
    plain = [i for i in staged.needs_confirmation if not i["transliteration"]]
    parts = []
    if plain:
        parts.append(confirmation.confirmation_question(plain, style))
    parts.extend(
        reply("translit.ask", lang, value=item["value"])
        for item in staged.needs_confirmation
        if item["transliteration"]
    )
    ask = " ".join(parts)
    return reply("confirm.unclear", lang, ask=ask) if staged.retry else ask


def _saved_text(items: list[dict[str, Any]], lang: str) -> str:
    """Says "Saved X." for saved values and "Skipped Y." for skipped ones."""
    saved = [i for i in items if i.get("status") != "not_applicable"]
    skipped = [i for i in items if i.get("status") == "not_applicable"]
    parts = []
    if saved:
        parts.append(reply("saved", lang, labels=_labels(saved)))
    if skipped:
        parts.append(reply("skipped", lang, labels=_labels(skipped)))
    return " ".join(parts)


def _labels(items: list[dict[str, Any]]) -> str:
    return ", ".join(FIELD_MAP[item["field_id"]].label for item in items)


def _turn_text(staged: _Staged, style: str, active: str | None) -> str | None:
    """Words the reply for a confirmation, clarification or rejection turn.

    Returns:
        The reply, or None when the turn only committed or failed (the
        caller words those).
    """
    lang = confirmation.lang_for(style)
    next_prompt = (
        field_prompt(active, style)
        if active
        else reply("all_fields_present", lang)
    )
    notices = " ".join(staged.notices)
    lead = _saved_text(staged.committed, lang) if staged.committed else ""
    if staged.stale_ids and not staged.confirmed_ids:
        return reply("confirm.stale", lang, prompt=next_prompt)
    if staged.needs_confirmation:
        return " ".join(
            part
            for part in (lead, notices, _confirmation_text(staged, style))
            if part
        )
    if staged.clarifications:
        question = confirmation.clarification_question(
            staged.clarifications[0], style
        )
        return " ".join(part for part in (lead, question) if part)
    if staged.confirmed_ids:
        text = reply(
            "confirm.saved_next",
            lang,
            labels=_labels(staged.committed),
            next=next_prompt,
        )
        return " ".join(part for part in (text, notices) if part)
    if staged.rejected_ids:
        if all(
            field_id in TRANSLITERATION_TARGETS.values()
            for field_id in staged.rejected_ids
        ):
            return f"{notices} {next_prompt}".strip()
        return reply(
            "confirm.rejected",
            lang,
            prompt=field_prompt(staged.rejected_ids[0], style),
        )
    return None


def _pending_question(
    db: Any, session: Any, style: str
) -> tuple[str, str] | None:
    """Re-asks the open confirmation or clarification, if there is one.

    Returns:
        The question and the `awaiting` value it sets, or None.
    """
    session_id = session["id"]
    rows = _candidate_rows(
        db,
        session_id,
        _pending_confirm_ids(db, session_id),
        ("requires_confirmation",),
    )
    if rows:
        staged = _Staged(revision=int(session["revision"]))
        staged.needs_confirmation = [
            {
                "field_id": row["field_id"],
                "value": decode_json(row["value_json"]),
                "spellback": confirmation.spellback(
                    row["field_id"], decode_json(row["value_json"]), style
                ),
                "transliteration": row["field_id"]
                in TRANSLITERATION_TARGETS.values(),
            }
            for row in rows
        ]
        return (
            _confirmation_text(staged, style),
            _confirm_awaiting(db, session_id) or "",
        )
    pending = decode_json(session["pending_clarification_json"])
    if pending and pending.get("field_id") in FIELD_MAP:
        return (
            confirmation.clarification_question(pending, style),
            f"field:{pending['field_id']}",
        )
    return None


def _process_message_deterministic(ctx: TurnContext) -> dict[str, Any]:
    session_id = ctx.session_id
    turn_id = ctx.turn_id
    idempotency_key = ctx.idempotency_key
    expected_revision = ctx.expected_revision
    is_current = ctx.is_current
    on_activity = ctx.on_activity
    timer = ctx.timer or TurnTimer(turn_id)
    message = ctx.message.strip()
    if not message:
        raise FormMitraError("EMPTY_MESSAGE", reply("empty_message"))
    if ctx.overlap_suspected:
        return single_speaker_response(ctx)
    with connect() as db:
        preflight_session = _session_row(db, session_id)
        if cached := _cached_operation(db, session_id, idempotency_key):
            timer.outcome = "cached"
            return cached
        if expected_revision != preflight_session["revision"]:
            raise FormMitraError(
                "STALE_REVISION",
                reply("stale_revision"),
                status_code=409,
            )
        prompt_row = db.execute(
            "SELECT supervisor_prompt FROM session_settings WHERE session_id=?",
            (session_id,),
        ).fetchone()
        supervisor_prompt = (
            prompt_row["supervisor_prompt"] if prompt_row else SYSTEM_PROMPT
        )
        preflight_mode = preflight_session["mode"]
    timer.lap("session_check")
    route_hint = _route_triage(message)
    consent_was_asked = preflight_session["awaiting"] == "draft_consent"
    draft_consent = preflight_mode == "TRIAGE" and (
        _is_explicit_draft_consent(message)
        or (consent_was_asked and _is_bare_affirmative(message))
    )
    timer.lap("triage")
    rag_answer = None
    if not (
        route_hint and route_hint.get("previously_enrolled")
    ) and looks_like_form6_question(message, preflight_session["active_field"]):
        emit_rag = _rag_phase_emitter(turn_id, on_activity)
        emit_rag("started")
        try:
            rag_answer = answer_form6_question(
                message, supervisor_prompt, on_phase=emit_rag, timer=timer
            )
        except RagAgentError as error:
            emit_rag("failed")
            raise FormMitraError(
                "RAG_AGENT_FAILED",
                reply("rag_agent_failed"),
                status_code=503,
                retryable=True,
            ) from error
        except Exception:
            emit_rag("failed")
            raise
        finally:
            timer.lap("rag_lookup")
    style = _style(ctx.language)
    lang = confirmation.lang_for(style)
    plan: dict[str, _TranslitPlan] = {}
    awaiting_now = preflight_session["awaiting"] or ""
    if (
        rag_answer is None
        and awaiting_now.startswith("confirm:")
        and confirmation.interpret_confirmation(message) == "yes"
    ):
        # May call the network, so it runs before the write transaction.
        plan = _plan_transliterations(
            session_id, awaiting_now[len("confirm:") :].split(",")
        )
    with connect() as db:
        session = _session_row(db, session_id)
        if is_current is not None and not is_current():
            raise FormMitraError(
                "GENERATION_CANCELLED",
                reply("generation_cancelled"),
                status_code=409,
            )
        if cached := _cached_operation(db, session_id, idempotency_key):
            timer.outcome = "cached"
            return cached
        if expected_revision != session["revision"]:
            raise FormMitraError(
                "STALE_REVISION",
                reply("stale_revision"),
                status_code=409,
            )
        timer.lap("session_check")
        mode = session["mode"]
        triage = decode_json(session["triage_json"], {})
        if routed := route_hint:
            triage.update(routed)
            if mode != "PAUSED":
                # A paused session keeps its mode (and its resume state).
                mode = (
                    "ROUTED_ELSEWHERE"
                    if routed["previously_enrolled"]
                    else "TRIAGE"
                )
            db.execute(
                "UPDATE sessions SET mode=?,triage_json=?,updated_at=CURRENT_TIMESTAMP WHERE id=?",
                (mode, encode_json(triage), session_id),
            )
        draft_started = False
        # A first-time voter's draft starts at once; no consent question.
        if draft_consent or (
            mode == "TRIAGE" and not triage.get("previously_enrolled")
        ):
            if triage.get("previously_enrolled"):
                raise FormMitraError(
                    "UNSUPPORTED_ROUTE",
                    reply("unsupported_route"),
                )
            mode = "FILL"
            draft_started = True
            db.execute(
                "UPDATE sessions SET mode='FILL',active_field=?,updated_at=CURRENT_TIMESTAMP WHERE id=?",
                (next_field({}), session_id),
            )
            add_event(
                db,
                session_id,
                "draft_started",
                session["revision"],
                {
                    "turn_id": turn_id,
                    "form_id": FORM_ID,
                    "channel": "voice_or_text",
                },
            )
        timer.lap("triage")
        fields = _values(db, session_id)
        staged = _Staged(revision=int(session["revision"]))
        answered_followup = False
        can_fill = not draft_started and mode in {
            "FILL",
            "REVIEW",
            "DRAFT_APPROVED",
            "DRAFT_READY",
        }
        if can_fill and rag_answer is None and not route_hint:
            followup = _followup_turn(
                db,
                session,
                message,
                fields=fields,
                revision=int(session["revision"]),
                turn_id=turn_id,
                style=style,
                plan=plan,
                timer=timer,
            )
            if followup is not None:
                staged = followup
                answered_followup = True
        if can_fill and not answered_followup:
            staged = _stage_updates(
                db,
                session_id,
                _extract_updates(
                    resolve_self_corrections(message), session["active_field"]
                ),
                fields=fields,
                revision=int(session["revision"]),
                turn_id=turn_id,
                style=style,
                timer=timer,
            )
        timer.lap("field_normalize")
        committed, errors, revision = (
            staged.committed,
            staged.errors,
            staged.revision,
        )
        if committed:
            mode = "FILL"
        active = next_field(fields)
        turn_text = _turn_text(staged, style, active)
        # An answer to something else leaves a clarification open: ask it
        # again instead of moving on.
        open_question = None
        reask_awaiting = ""
        if (
            can_fill
            and rag_answer is None
            and not staged.clarifications
            and not staged.needs_confirmation
            and not turn_text
            and (asked := _pending_question(db, session, style))
            and asked[1].startswith("field:")
        ):
            open_question, reask_awaiting = asked
        asks_consent = False
        if triage.get("previously_enrolled"):
            text = reply("routed_form8", lang)
        elif draft_started:
            text = reply(
                "draft_started",
                lang,
                next=(
                    field_prompt(active, style)
                    if active
                    else reply("review_draft", lang)
                ),
            )
        elif mode == "TRIAGE":
            asks_consent = True
            text = (
                f"{rag_answer.answer} {_start_consent_question(lang)}"
                if rag_answer
                else _start_consent_question(lang)
            )
        elif rag_answer:
            text = rag_answer.answer
            if mode in {"FILL", "REVIEW"}:
                again = turn_text
                if not again and (
                    asked := _pending_question(db, session, style)
                ):
                    again, reask_awaiting = asked
                if again:
                    text += f" {again}"
                elif active:
                    text += " " + reply(
                        "continue_with",
                        lang,
                        prompt=field_prompt(active, style),
                    )
            elif mode == "EXPLORE":
                text += f" {_triage_question(lang)}"
        elif turn_text:
            text = turn_text
        elif errors:
            saved = f"{_saved_text(committed, lang)} " if committed else ""
            text = saved + errors[0]["message"] + (
                f" {open_question}"
                if open_question
                else (f" {field_prompt(active, style)}" if active else "")
            )
        elif committed:
            text = _saved_text(committed, lang)
            if open_question:
                text += f" {open_question}"
            elif active:
                text += f" {field_prompt(active, style)}"
            else:
                text += " " + reply("all_fields_present", lang)
        elif mode == "EXPLORE":
            text = _triage_question(lang)
        elif open_question:
            text = open_question
        else:
            text = (
                reply(
                    "could_not_map",
                    lang,
                    prompt=field_prompt(active, style),
                )
                if active
                else reply("ask_for_review", lang)
            )
        response = {
            "ok": True,
            "code": "TURN_PROCESSED",
            "session_id": session_id,
            "revision": revision,
            "mode": mode,
            "reply": text,
            "message": text,
            "assistant_message": text,
            "changes": committed,
            "errors": errors,
            "source": rag_answer.source if rag_answer else None,
            "agent_mode": rag_answer.mode
            if rag_answer
            else "deterministic_form_engine",
            "retrieved_chunk_ids": list(rag_answer.chunk_ids)
            if rag_answer
            else [],
            "next_action": _turn_next_action(staged, triage, active),
            "ui_events": staged.ui_events,
        }
        timer.lap("reply")
        if is_current is not None and not is_current():
            raise FormMitraError(
                "GENERATION_CANCELLED",
                reply("generation_cancelled"),
                status_code=409,
            )
        # A bare "yes" only counts as consent on the very next turn, and a
        # confirmation or clarification is only open until it is answered.
        previous = session["awaiting"] or ""
        managed = (
            not previous
            or previous == "draft_consent"
            or previous.startswith(("confirm:", "field:"))
        )
        new_awaiting = (
            "draft_consent"
            if asks_consent
            else (
                _confirm_awaiting(db, session_id)
                if staged.needs_confirmation
                else None
            )
            or (
                f"field:{staged.clarifications[-1]['field_id']}"
                if staged.clarifications
                else None
            )
            or reask_awaiting
            # Nothing else is pending: the reply asked the next field, so
            # overlap and background checks need `field:<id>`.
            or (
                f"field:{active}"
                if managed and mode == "FILL" and active
                else None
            )
        )
        if new_awaiting or managed or committed:
            _set_awaiting_db(db, session_id, new_awaiting)
        _save_operation(db, session_id, idempotency_key, response)
    timer.lap("sqlite_commit")
    state = get_state(session_id)
    timer.lap("state_load")
    return {**state, **response, "state": state}


_DRAFTING_MODES = frozenset(
    {"FILL", "REVIEW", "DRAFT_APPROVED", "DRAFT_READY"}
)


def _require_active_drafting(session: Any) -> None:
    """Rejects review/approval on a paused session or before consent.

    Raises:
        FormMitraError: SESSION_PAUSED, or CONSENT_REQUIRED when the draft
            was never started (409 both).
    """
    if session["mode"] == "PAUSED":
        raise FormMitraError(
            "SESSION_PAUSED", reply("session_paused"), status_code=409
        )
    if session["mode"] not in _DRAFTING_MODES:
        raise FormMitraError(
            "CONSENT_REQUIRED", reply("consent_required"), status_code=409
        )


def prepare_review(
    session_id: str,
    *,
    turn_id: str,
    idempotency_key: str,
    expected_revision: int,
) -> dict[str, Any]:
    with write_transaction() as db:
        session = _session_row(db, session_id)
        if cached := _cached_operation(db, session_id, idempotency_key):
            return cached
        if expected_revision != session["revision"]:
            raise FormMitraError(
                "STALE_REVISION",
                reply("stale_revision"),
                status_code=409,
            )
        _require_active_drafting(session)
        values = _values(db, session_id)
        issues = validate_values(
            values, decode_json(session["triage_json"], {})
        )
        db.execute(
            "UPDATE sessions SET mode=?,updated_at=CURRENT_TIMESTAMP WHERE id=?",
            (
                "FILL"
                if any(issue["level"] == "blocking" for issue in issues)
                else "REVIEW",
                session_id,
            ),
        )
        response = {
            "ok": True,
            "code": "REVIEW_PREPARED",
            "ui_events": [{"type": "validation_issue", "issues": issues}],
            "session_id": session_id,
            "revision": session["revision"],
            "issues": issues,
            "critical_fields": {
                key: values.get(key)
                for key in (
                    "name.english_first_middle",
                    "name.english_surname",
                    "dob.date",
                    "residence.pin",
                    "residence.state_ut",
                    "declaration.truthful_first_time_confirmation",
                )
                if key in FIELD_MAP
            },
            "can_approve": not any(
                issue["level"] == "blocking" for issue in issues
            ),
        }
        add_event(
            db,
            session_id,
            "review_prepared",
            session["revision"],
            {"turn_id": turn_id, "issues": issues},
        )
        _save_operation(db, session_id, idempotency_key, response)
    state = get_state(session_id)
    return {**state, **response, "state": state}


def approve_export(
    session_id: str,
    *,
    turn_id: str,
    idempotency_key: str,
    expected_revision: int,
    approved: bool,
) -> dict[str, Any]:
    if not approved:
        raise FormMitraError(
            "EXPLICIT_APPROVAL_REQUIRED", reply("explicit_approval_required")
        )
    with write_transaction() as db:
        session = _session_row(db, session_id)
        if cached := _cached_operation(db, session_id, idempotency_key):
            return cached
        if expected_revision != session["revision"]:
            raise FormMitraError(
                "STALE_REVISION",
                reply("stale_approval"),
                status_code=409,
            )
        _require_active_drafting(session)
        if session["mode"] != "REVIEW":
            raise FormMitraError("REVIEW_REQUIRED", reply("review_required"))
        values = _values(db, session_id)
        issues = validate_values(
            values, decode_json(session["triage_json"], {})
        )
        if any(issue["level"] == "blocking" for issue in issues):
            raise FormMitraError(
                "VALIDATION_BLOCKED", reply("validation_blocked")
            )
        digest = validation_hash(session["revision"], values, issues)
        db.execute(
            "INSERT OR REPLACE INTO approvals(session_id,revision,validation_hash,approved_at) VALUES(?,?,?,CURRENT_TIMESTAMP)",
            (session_id, session["revision"], digest),
        )
        db.execute(
            "UPDATE sessions SET mode='DRAFT_APPROVED',updated_at=CURRENT_TIMESTAMP WHERE id=?",
            (session_id,),
        )
        add_event(
            db,
            session_id,
            "export_approved",
            session["revision"],
            {"turn_id": turn_id, "scope": "draft_export_only"},
        )
        response = {
            "ok": True,
            "code": "EXPORT_APPROVED",
            "session_id": session_id,
            "revision": session["revision"],
            "scope": "draft_export_only",
            "ui_events": [],
        }
    # The operation is saved only once rendering and completion succeeded,
    # so a retry after a failure runs again instead of replaying a success
    # that has no documents.
    try:
        render_documents(session_id, expected_revision)
        # Local import: session_lifecycle imports this module at load time.
        from . import session_lifecycle

        done = session_lifecycle.complete_session(
            session_id, expected_revision
        )
    except Exception:
        _undo_approval(session_id, expected_revision)
        raise
    state = get_state(session_id)
    response = {
        **response,
        "reply": done["reply"],
        "message": done["reply"],
        "assistant_message": done["reply"],
        "ui_events": [done["event"]],
    }
    with write_transaction() as db:
        if not _cached_operation(db, session_id, idempotency_key):
            _save_operation(db, session_id, idempotency_key, response)
    return {**state, **response, "state": state}


def _undo_approval(session_id: str, revision: int) -> None:
    """Takes back an approval whose export failed, so the user can retry.

    Only acts while the session is still at the approved revision in
    DRAFT_APPROVED; anything else was changed by a newer write.
    """
    with write_transaction() as db:
        session = _session_row(db, session_id)
        if (
            session["mode"] != "DRAFT_APPROVED"
            or session["revision"] != revision
        ):
            return
        db.execute(
            "DELETE FROM approvals WHERE session_id=? AND revision=?",
            (session_id, revision),
        )
        db.execute(
            "UPDATE sessions SET mode='REVIEW',"
            "updated_at=CURRENT_TIMESTAMP WHERE id=?",
            (session_id,),
        )


def render_documents(session_id: str, revision: int) -> tuple[Path, Path]:
    with connect() as db:
        session = _session_row(db, session_id)
        approval = db.execute(
            "SELECT * FROM approvals WHERE session_id=?", (session_id,)
        ).fetchone()
        if (
            approval is None
            or approval["revision"] != revision
            or session["revision"] != revision
        ):
            raise FormMitraError(
                "APPROVAL_REQUIRED",
                reply("approval_required"),
                status_code=409,
            )
        stored = _values(db, session_id)
        # Safety net: never export answers the form no longer asks for.
        values = {
            field_id: value
            for field_id, value in stored.items()
            if field_id not in FIELD_MAP
            or is_applicable(FIELD_MAP[field_id], stored)
        }
        issues = validate_values(
            values, decode_json(session["triage_json"], {})
        )
    output_dir = ROOT / "data" / "drafts" / session_id
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"draft-r{revision}.json"
    pdf_path = output_dir / f"draft-r{revision}.pdf"
    exported = {
        "product": "FormMitra",
        "status": "DRAFT_NOT_OFFICIALLY_SUBMITTED",
        "form_id": FORM_ID,
        "form_version": FORM_VERSION,
        "session_id": session_id,
        "revision": revision,
        "values": values,
        "validation_issues": issues,
        "attachment_checklist": attachment_checklist(values),
        "declaration_text": {
            "text": DECLARATION_TEXT,
            "source_page": 2,
            "source_url": OFFICIAL_FORM_URL,
        },
        "remaining_actions": [
            "Verify all details against the current official Form 6 and ECI instructions.",
            "Attach applicable self-attested documents and photograph.",
            "Complete the exact official Aadhaar choice.",
            "Sign or provide a left thumb impression and submit through an official channel.",
        ],
        "left_for_applicant": _printed_form().left_for_applicant(values),
        "official_form_source": OFFICIAL_FORM_URL,
        "official_portal": PORTAL_URL,
    }
    json_path.write_text(
        json.dumps(exported, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pdf_path.write_bytes(_printed_form().render(values, revision))
    import hashlib

    checksum = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    with connect() as db:
        db.execute(
            "INSERT OR REPLACE INTO documents(session_id,revision,pdf_path,json_path,checksum,stale) VALUES(?,?,?,?,?,0)",
            (session_id, revision, str(pdf_path), str(json_path), checksum),
        )
        db.execute(
            "UPDATE sessions SET mode='DRAFT_READY',updated_at=CURRENT_TIMESTAMP WHERE id=?",
            (session_id,),
        )
        add_event(
            db, session_id, "draft_ready", revision, {"checksum": checksum}
        )
    return pdf_path, json_path


def _printed_form() -> Any:
    """The module that draws the active form template."""
    return simple_form if FORM_TEMPLATE == "simple" else official_form


def form_preview(session_id: str) -> dict[str, Any]:
    """The active form template and the marks to draw on it, for the live UI.

    Confirmed values are drawn as in the exported PDF; values awaiting the
    user's yes are included as candidates so the UI can show them apart.
    """
    state = get_state(session_id)
    stored = state["values"]
    candidates = {
        field_id: item["value"]
        for field_id, item in state["candidates"].items()
        if item.get("status") == "requires_confirmation"
        and item.get("value") is not None
    }
    merged = {**stored, **candidates}
    applicable = {
        field_id
        for field_id in merged
        if field_id not in FIELD_MAP or is_applicable(FIELD_MAP[field_id], merged)
    }
    preview = _printed_form().preview(
        {k: v for k, v in stored.items() if k in applicable},
        {k: v for k, v in candidates.items() if k in applicable},
    )
    awaiting = state["awaiting"] or ""
    if awaiting.startswith("confirm:"):
        focused = set(awaiting[len("confirm:"):].split(",")) & candidates.keys()
    elif awaiting.startswith("field:"):
        focused = {awaiting[len("field:"):]}
    elif not awaiting and state["mode"] == "FILL" and state["active_field"]:
        focused = {state["active_field"]}
    else:
        focused = set()
    regions = preview.pop("field_regions", [])
    return {
        "session_id": session_id,
        "revision": state["revision"],
        **preview,
        "highlights": [
            region for region in regions if region["field_id"] in focused
        ],
    }


def document_path(session_id: str, kind: str) -> Path:
    with connect() as db:
        session = _session_row(db, session_id)
        row = db.execute(
            "SELECT * FROM documents WHERE session_id=? AND revision=? AND stale=0",
            (session_id, session["revision"]),
        ).fetchone()
        if row is None:
            raise FormMitraError(
                "DRAFT_NOT_READY",
                reply("draft_not_ready"),
                status_code=404,
            )
        return Path(row[f"{kind}_path"])


def delete_session(session_id: str) -> None:
    with connect() as db:
        _session_row(db, session_id)
        db.execute("DELETE FROM sessions WHERE id=?", (session_id,))
    shutil.rmtree(ROOT / "data" / "drafts" / session_id, ignore_errors=True)


def list_events(session_id: str, after: int = 0) -> list[dict[str, Any]]:
    with connect() as db:
        _session_row(db, session_id)
        return [
            {
                "event_id": row["event_id"],
                "type": row["event_type"],
                "revision": row["revision"],
                "payload": decode_json(row["payload_json"]),
                "created_at": row["created_at"],
            }
            for row in db.execute(
                "SELECT * FROM events WHERE session_id=? AND event_id>? ORDER BY event_id",
                (session_id, after),
            ).fetchall()
        ]
