"""LangChain tools for the form-filling agent.

Tools are closures bound to one turn's `TurnContext`, so the model never sees
or passes a session id, revision, or idempotency key. Engine results, not the
model, decide whether a field is saved. Tools never raise: every failure is
returned to the model as a JSON result with `ok` false.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field
from typing import Any, Literal

from langchain.tools import tool
from langchain_core.tools import BaseTool
from loguru import logger

from .. import confirmation
from .. import domain
from .. import turn_control
from ..activity import Activity
from ..activity import Op
from ..contracts import Ambiguity
from ..contracts import FieldUpdate
from ..contracts import ToolResult
from ..contracts import TurnContext
from ..database import connect

# Modes in which field values may be written (same as the deterministic path).
FILL_MODES = frozenset({"FILL", "REVIEW", "DRAFT_APPROVED", "DRAFT_READY"})
AMBIGUITY_KINDS = frozenset(
    {
        "missing_part",
        "conflicting_values",
        "digit_count",
        "unclear_audio",
        "contradiction",
    }
)
_RESULT_KEYS = (
    "committed",
    "needs_confirmation",
    "clarifications",
    "invalid",
)


def _engine() -> Any:
    """Imports the engine lazily; the engine imports this package."""
    from .. import engine

    return engine


@dataclass
class TurnState:
    """Mutable record of what the tools did during one turn.

    Attributes:
        max_steps: Tool-call budget for the turn.
        awaiting_at_start: `sessions.awaiting` when the turn began. Guards use
            this snapshot, so a turn cannot satisfy its own guard.
        calls: Number of tool calls started.
        abandoned: Set when the controller gave up (timeout).
        cancelled: A tool saw that a newer turn replaced this one.
        budget_exhausted: A tool call was refused for lack of budget.
        committed: Every committed field entry from this turn.
        errors: Every per-field error from this turn.
        ui_events: Events for the client, in order.
        outcomes: One summary per finished tool call.
        chunk_ids: FAQ chunk ids retrieved this turn.
        source: Source metadata of the last retrieved FAQ chunk.
        confirm_ids: Field ids the last outcome asked the user to confirm.
        clarify_field: Field id the last outcome asked a question about.
        mutated: A mutating tool succeeded this turn.
        reset_requested: A reset was requested and awaits confirmation.
        session_deleted: The session was deleted by a confirmed reset.
        lock: Serialises tool execution (the graph may run tools in threads).
    """

    max_steps: int = 6
    awaiting_at_start: str | None = None
    calls: int = 0
    abandoned: bool = False
    cancelled: bool = False
    budget_exhausted: bool = False
    committed: list[dict[str, Any]] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)
    ui_events: list[dict[str, Any]] = field(default_factory=list)
    outcomes: list[dict[str, Any]] = field(default_factory=list)
    chunk_ids: list[str] = field(default_factory=list)
    source: dict[str, str] | None = None
    confirm_ids: list[str] = field(default_factory=list)
    clarify_field: str | None = None
    mutated: bool = False
    reset_requested: bool = False
    session_deleted: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)


def new_turn_state(ctx: TurnContext, max_steps: int | None = None) -> TurnState:
    """Creates the turn state, snapshotting `awaiting` from the database.

    Args:
        ctx: The turn context.
        max_steps: Tool-call budget; defaults to the configured value.

    Returns:
        A fresh TurnState.
    """
    from ..config import settings

    with connect() as db:
        row = _engine().session_row(db, ctx.session_id)
        awaiting = row["awaiting"]
    return TurnState(
        max_steps=(
            settings.form_agent_max_tool_steps
            if max_steps is None
            else max_steps
        ),
        awaiting_at_start=awaiting,
    )


def _normalize(text: str) -> str:
    return re.sub(
        r"\s+",
        " ",
        re.sub(r"[^\w\sऀ-ॣ०-ॿ]", " ", text.casefold()),
    ).strip()


_RESET_PHRASES = (
    "yes reset",
    "yes delete",
    "haan reset",
    "haan delete",
    "reset my draft",
    "reset the draft",
    "delete my draft",
    "delete the draft",
    "reset it",
    "delete it",
    "हाँ रीसेट",
    "हां रीसेट",
    "हाँ डिलीट",
    "हां डिलीट",
    "हाँ मिटा दो",
    "हां मिटा दो",
    "मेरा ड्राफ्ट रीसेट करो",
    "मेरा ड्राफ्ट मिटा दो",
    "ड्राफ्ट रीसेट करो",
    "ड्राफ्ट मिटा दो",
)


_NEGATIONS = frozenset(
    {
        "no",
        "not",
        "dont",
        "don",
        "never",
        "mat",
        "nahi",
        "nahin",
        "cancel",
        "wait",
        "ruko",
        "नहीं",
        "नही",
        "मत",
        "रुको",
        "रुकिए",
        "कैंसल",
    }
)


def _has_negation(message: str) -> bool:
    return bool(_NEGATIONS & set(_normalize(message).split()))


def _is_explicit_reset(message: str) -> bool:
    """True if the whole utterance is a reset phrase and not negated."""
    return not _has_negation(message) and _normalize(message) in _RESET_PHRASES


def _quote_in_message(quote: str, message: str) -> bool:
    needle = _normalize(quote)
    return bool(needle) and needle in _normalize(message)


def _restates_candidate(
    session_id: str, field_ids: list[str], extra: str
) -> bool:
    """True when the words after a "yes" re-give a free-text field's value.

    "Yes, Rajkumar Sharma" after the read-back "Rajkumar" is a correction,
    not agreement. Option fields cannot be extended this way, so they are
    not checked ("yes, father, his name is ..." is a go-ahead).
    """
    candidates = _engine().get_state(session_id)["candidates"]
    said = set(_normalize(extra).split())
    for field_id in field_ids:
        spec = domain.FIELD_MAP.get(field_id)
        item = candidates.get(field_id)
        if spec is None or spec.options or not item:
            continue
        value_words = set(_normalize(str(item.get("value", ""))).split())
        other = said - value_words - confirmation.AGREEMENT_WORDS
        # "Yes, Ravi Kumar is correct" repeats the value: still a yes.
        if said & value_words and other:
            return True
    return False


def _surname_fields() -> frozenset[str]:
    """Full-name fields that should carry a surname.

    The ECI template asks for the applicant's surname separately, so there
    only the relative's full name is checked.
    """
    fields = {"relative.name_english"}
    if "name.english_surname" not in domain.FIELD_MAP:
        fields.add("name.english_first_middle")
    return frozenset(fields & domain.FIELD_MAP.keys())


def _needs_surname_check(session_id: str, field_id: str, value: Any) -> bool:
    """True for a one-word full name whose surname was not asked about yet.

    The surname is asked about once: when the pending clarification is
    already that question, the single name is accepted (some people have
    no surname).
    """
    if field_id not in _surname_fields():
        return False
    if len(str(value).split()) != 1:
        return False
    with connect() as db:
        row = db.execute(
            "SELECT pending_clarification_json FROM sessions WHERE id=?",
            (session_id,),
        ).fetchone()
    raw = row["pending_clarification_json"] if row else None
    pending = json.loads(raw) if raw else None
    return not (
        isinstance(pending, dict)
        and pending.get("field_id") == field_id
        and "surname" in (pending.get("heard") or {})
    )


def _session_info(session_id: str) -> dict[str, Any]:
    with connect() as db:
        row = _engine().session_row(db, session_id)
        return {
            "mode": row["mode"],
            "revision": int(row["revision"]),
            "paused_from_mode": row["paused_from_mode"],
        }


def _pending(session_id: str) -> tuple[str | None, str | None]:
    engine = _engine()
    with connect() as db:
        pending = engine.next_field(engine.committed_values(db, session_id))
    prompt = domain.FIELD_MAP[pending].prompt if pending else None
    return pending, prompt


def _compact(result: ToolResult) -> dict[str, Any]:
    """Trims an engine ToolResult to what the model needs."""
    out: dict[str, Any] = {
        "ok": result["ok"],
        "code": result["code"],
        "message": result["message"],
        "next_action": result["next_action"],
        "all_required_confirmed": result["all_required_confirmed"],
    }
    for key in _RESULT_KEYS:
        if result[key]:
            out[key] = result[key]
    pending, prompt = _pending(result["session_id"])
    if pending:
        out["next_field_id"] = pending
        out["next_question"] = prompt
    return out


def _rejected(code: str, message: str, **extra: Any) -> dict[str, Any]:
    return {"ok": False, "code": code, "message": message, **extra}


class _Runner:
    """Runs tool bodies with guards, activity, events and bookkeeping."""

    def __init__(self, ctx: TurnContext, state: TurnState) -> None:
        self.ctx = ctx
        self.state = state

    def _activity(self, op: Op, phase: str) -> None:
        if self.ctx.on_activity is None:
            return
        try:
            self.ctx.on_activity(
                Activity(self.ctx.turn_id, op, phase)  # type: ignore[arg-type]
            )
        except Exception:  # Isolation boundary: never break a turn.
            logger.debug("Activity callback failed for {}", self.ctx.turn_id)

    def _action(
        self,
        tool_name: str,
        status: str,
        code: str | None = None,
        field_ids: list[str] | None = None,
    ) -> None:
        event: dict[str, Any] = {
            "type": "agent_action",
            "turn_id": self.ctx.turn_id,
            "tool": tool_name,
            "status": status,
        }
        if code is not None:
            event["code"] = code
        if field_ids:
            event["field_ids"] = field_ids
        self.state.ui_events.append(event)

    def _record(self, tool_name: str, result: dict[str, Any]) -> None:
        state = self.state
        state.committed.extend(result.get("committed", []))
        state.errors.extend(result.get("invalid", []))
        for event in result.pop("_ui_events", []):
            state.ui_events.append(event)
        state.confirm_ids = [
            item["field_id"] for item in result.get("needs_confirmation", [])
        ] or state.confirm_ids
        clarifications = result.get("clarifications", [])
        if clarifications:
            state.clarify_field = clarifications[-1]["field_id"]
        state.outcomes.append(
            {
                "tool": tool_name,
                "ok": result["ok"],
                "code": result["code"],
                "result": result,
            }
        )

    def run(
        self,
        tool_name: str,
        body: Callable[[str], dict[str, Any]],
        *,
        mutating: bool,
        field_ids: list[str] | None = None,
        activity: bool = True,
    ) -> str:
        """Runs one tool call.

        Args:
            tool_name: The tool's name.
            body: Receives this call's idempotency key; returns the compact
                result dict. May include `_ui_events` from the engine.
            mutating: True if the tool may write; checks `is_current` first.
            field_ids: Field ids to put on the agent_action events.
            activity: Whether to emit the FORM_TOOL started activity.

        Returns:
            The result as a JSON string for the model.
        """
        ctx, state = self.ctx, self.state
        with state.lock:
            state.calls += 1
            n = state.calls
            if state.abandoned:
                return json.dumps(_rejected("ABANDONED", "Turn timed out."))
            if n > state.max_steps:
                state.budget_exhausted = True
                self._action(tool_name, "rejected", "STEP_BUDGET_EXHAUSTED")
                return json.dumps(
                    _rejected(
                        "STEP_BUDGET_EXHAUSTED",
                        "No tool calls left. Reply to the user now.",
                    )
                )
            if activity:
                self._activity(Op.FORM_TOOL, "started")
            self._action(tool_name, "started", field_ids=field_ids)
            started = time.perf_counter()
            mode_before = None
            if mutating and ctx.is_current is not None and not ctx.is_current():
                state.cancelled = True
                result = _rejected(
                    "GENERATION_CANCELLED", "A newer turn replaced this one."
                )
            else:
                if mutating:
                    mode_before = _session_info(ctx.session_id)["mode"]
                result = self._call(
                    body, f"{ctx.idempotency_key}:{tool_name}:{n}"
                )
            if mutating and result["ok"]:
                state.mutated = True
            if mode_before is not None and result["ok"]:
                self._mode_event(tool_name, mode_before, result)
            self._record(tool_name, result)
            if result["ok"]:
                # Only fields the engine actually committed.
                done_ids = [c["field_id"] for c in result.get("committed", [])]
            else:
                done_ids = field_ids
            self._action(
                tool_name,
                "ok" if result["ok"] else "rejected",
                result["code"],
                done_ids,
            )
            if ctx.timer is not None:
                ctx.timer.add(
                    f"tool_{tool_name}", (time.perf_counter() - started) * 1000
                )
        return json.dumps(result, ensure_ascii=False, default=str)

    def _call(
        self, body: Callable[[str], dict[str, Any]], key: str
    ) -> dict[str, Any]:
        try:
            return body(key)
        except _engine().FormMitraError as error:
            if error.code == "GENERATION_CANCELLED":
                self.state.cancelled = True
            return _rejected(error.code, error.message)
        except Exception:  # Isolation boundary: report to the model.
            logger.exception("Form agent tool failed")
            return _rejected("TOOL_ERROR", "The tool failed unexpectedly.")

    def _mode_event(
        self, tool_name: str, mode_before: str, result: dict[str, Any]
    ) -> None:
        """Adds a mode_changed event when the mode moved and none was sent."""
        if self.state.session_deleted:
            return
        events = [*self.state.ui_events, *result.get("_ui_events", [])]
        mode_after = _session_info(self.ctx.session_id)["mode"]
        if mode_after == mode_before or any(
            event.get("type") == "mode_changed"
            and event.get("mode") == mode_after
            for event in events
        ):
            return
        result.setdefault("_ui_events", []).append(
            {
                "type": "mode_changed",
                "mode": mode_after,
                "previous_mode": mode_before,
                "reason": tool_name,
            }
        )


def make_tools(
    ctx: TurnContext, state: TurnState | None = None
) -> list[BaseTool]:
    """Builds the form-filling tools bound to one turn.

    Args:
        ctx: The turn the tools act for.
        state: Per-turn bookkeeping shared with the controller. Created from
            the database when omitted.

    Returns:
        The tools, in the order listed in the form-agent spec.
    """
    state = state or new_turn_state(ctx)
    runner = _Runner(ctx, state)
    sid = ctx.session_id

    def revision() -> int:
        return _session_info(sid)["revision"]

    def with_events(
        result: ToolResult, compact: dict[str, Any]
    ) -> dict[str, Any]:
        compact["_ui_events"] = list(result["ui_events"])
        return compact

    def fill_mode_guard() -> dict[str, Any] | None:
        mode = _session_info(sid)["mode"]
        if mode in FILL_MODES:
            return None
        return _rejected(
            "NOT_IN_FILL",
            f"Fields cannot be changed in mode {mode}. Start the draft first.",
        )

    @tool("get_form_state")
    def get_form_state() -> str:
        """Returns the current form state.

        Includes mode, the pending field and its question, confirmed values,
        candidates, and how many required fields are missing. Read-only.
        """

        def body(_key: str) -> dict[str, Any]:
            current = _engine().get_state(sid)
            pending = current["active_field"]
            spec = domain.FIELD_MAP.get(pending) if pending else None
            progress = current["progress"]
            return {
                "ok": True,
                "code": "STATE",
                "mode": current["mode"],
                "awaiting": current["awaiting"],
                "active_field": pending,
                "question": spec.prompt if spec else None,
                "options": list(spec.options) if spec else [],
                "confirmed": current["values"],
                "candidates": current["candidates"],
                "missing_required": progress["required"] - progress["complete"],
            }

        return runner.run("get_form_state", body, mutating=False)

    @tool("retrieve_form6_faq")
    def retrieve_form6_faq(query: str) -> str:
        """Retrieves reviewed ECI Form 6 FAQ chunks.

        Use for eligibility, documents, process, or what a field means. Answer
        only from the returned chunks.
        """
        from .. import rag_agent

        def body(_key: str) -> dict[str, Any]:
            runner._activity(Op.RAG, "started")
            runner._activity(Op.RAG, "retrieving")
            try:
                chunks = rag_agent.retrieve_chunks(query)
            except Exception:
                runner._activity(Op.RAG, "failed")
                raise
            runner._activity(Op.RAG, "retrieved")
            for chunk in chunks:
                if chunk.chunk_id not in state.chunk_ids:
                    state.chunk_ids.append(chunk.chunk_id)
            if chunks:
                state.source = rag_agent._source_from_chunk(chunks[0])
            return {
                "ok": True,
                "code": "RETRIEVED" if chunks else "NO_MATCH",
                "query": query,
                "chunks": [
                    {"chunk_id": c.chunk_id, "content": c.content}
                    for c in chunks
                ],
                "no_match": not chunks,
            }

        return runner.run("retrieve_form6_faq", body, mutating=False)

    @tool("triage_route")
    def triage_route(previously_enrolled: bool, reason: str = "") -> str:
        """Records the triage answer.

        previously_enrolled=true means the user is already registered (shift or
        correction, Form 8 likely) and is routed to the official portal. false
        means a first-time voter: the draft starts at once, so ask the
        returned next_question. Never writes field values.
        """

        def body(key: str) -> dict[str, Any]:
            engine = _engine()
            info = _session_info(sid)
            if info["mode"] not in ("EXPLORE", "TRIAGE", "ROUTED_ELSEWHERE"):
                return _rejected(
                    "WRONG_MODE",
                    f"Triage is not allowed in mode {info['mode']}.",
                )
            routed = {
                "previously_enrolled": bool(previously_enrolled),
                "route": (
                    "form8_likely" if previously_enrolled else "form6_likely"
                ),
            }
            engine.set_triage(sid, routed)
            target = "ROUTED_ELSEWHERE" if previously_enrolled else "TRIAGE"
            result = engine.set_mode(
                sid, target, turn_id=ctx.turn_id, reason="triage_route"
            )
            compact = _compact(result)
            compact.update(ok=True, code="TRIAGE_RECORDED", triage=routed)
            if not previously_enrolled:
                # The user came here to make a draft: start it right away,
                # with no separate consent question.
                engine.start_application(
                    sid,
                    turn_id=ctx.turn_id,
                    idempotency_key=f"{key}:start",
                    expected_revision=revision(),
                    consent=True,
                )
                pending, question = _pending(sid)
                compact.update(
                    code="DRAFT_STARTED",
                    message="First-time voter: the draft was started. Ask "
                    "the next question.",
                    next_field_id=pending,
                    next_question=question,
                )
            return with_events(result, compact)

        return runner.run("triage_route", body, mutating=True)

    @tool("start_application")
    def start_application(user_consent_quote: str) -> str:
        """Starts the Form 6 draft.

        Only allowed right after you asked for consent (AWAITING is
        draft_consent) and the user agreed. Pass the user's exact words as
        user_consent_quote.
        """

        def body(key: str) -> dict[str, Any]:
            engine = _engine()
            if state.awaiting_at_start != "draft_consent":
                return _rejected(
                    "CONSENT_NOT_REQUESTED",
                    "Ask the user for consent to start the draft first.",
                )
            if not _quote_in_message(user_consent_quote, ctx.message):
                return _rejected(
                    "QUOTE_NOT_IN_MESSAGE",
                    "The quote must be the user's own words this turn.",
                )
            # A plain "yes" counts only when it is the whole utterance.
            if not (
                engine._is_explicit_draft_consent(user_consent_quote)
                or (
                    engine._is_bare_affirmative(user_consent_quote)
                    and engine._is_bare_affirmative(ctx.message)
                )
                or confirmation.interpret_confirmation(ctx.message) == "yes"
            ):
                return _rejected(
                    "CONSENT_NOT_EXPLICIT",
                    "Ask the user: shall I start your draft? Yes or no.",
                )
            engine.start_application(
                sid,
                turn_id=ctx.turn_id,
                idempotency_key=key,
                expected_revision=revision(),
                consent=True,
            )
            pending, prompt = _pending(sid)
            return {
                "ok": True,
                "code": "DRAFT_STARTED",
                "message": "The draft was started.",
                "next_field_id": pending,
                "next_question": prompt,
            }

        return runner.run("start_application", body, mutating=True)

    @tool("propose_field_values")
    def propose_field_values(updates: list[dict[str, Any]]) -> str:
        """Proposes field values interpreted from the user's speech.

        Each update is {"field_id": "<id from the form>", "value": <value>}. The
        engine normalizes and decides whether to commit, ask for
        confirmation, or ask a clarifying question. Only COMMITTED values are
        saved.
        """
        ids = [
            str(item.get("field_id", ""))
            for item in updates
            if isinstance(item, dict)
        ]

        def body(key: str) -> dict[str, Any]:
            known: list[FieldUpdate] = []
            unknown: list[dict[str, Any]] = []
            missing_value: list[dict[str, Any]] = []
            for item in updates:
                field_id = (
                    str(item.get("field_id", ""))
                    if isinstance(item, dict)
                    else ""
                )
                if field_id not in domain.FIELD_MAP:
                    unknown.append(
                        {"field_id": field_id, "message": "Unknown field"}
                    )
                elif "value" not in item:
                    missing_value.append(
                        {"field_id": field_id, "message": "Missing value"}
                    )
                else:
                    known.append({"field_id": field_id, "value": item["value"]})
            unknown_or_bad = [*unknown, *missing_value]
            if not known:
                return _rejected(
                    "INVALID_FIELD_ID"
                    if unknown
                    else ("MISSING_VALUE" if missing_value else "NO_UPDATES"),
                    "No valid field updates were given.",
                    invalid=unknown_or_bad,
                )
            if blocked := fill_mode_guard():
                return blocked
            ask = next(
                (
                    item
                    for item in known
                    if _needs_surname_check(
                        sid, item["field_id"], item["value"]
                    )
                ),
                None,
            )
            if ask is not None:
                known = [item for item in known if item is not ask]
            if not known:
                result = _ask_surname(ask)
                compact = with_events(result, _compact(result))
            else:
                result = _engine().propose_updates(
                    sid,
                    known,
                    turn_id=ctx.turn_id,
                    expected_revision=revision(),
                    idempotency_key=key,
                    is_current=ctx.is_current,
                )
                compact = with_events(result, _compact(result))
                if ask is not None:
                    asked = _ask_surname(ask)
                    compact["clarifications"] = [
                        *compact.get("clarifications", []),
                        *asked["clarifications"],
                    ]
                    compact["_ui_events"].extend(asked["ui_events"])
            if ask is not None:
                compact["surname_check"] = (
                    f'"{ask["value"]}" is one word. Ask once whether it has '
                    "a surname. If the user gives one, propose the full "
                    "name; if they say there is none, propose the single "
                    "name again and it will be accepted."
                )
            if unknown_or_bad:
                compact["invalid"] = [
                    *compact.get("invalid", []),
                    *unknown_or_bad,
                ]
            return compact

        def _ask_surname(item: FieldUpdate) -> ToolResult:
            name = str(item["value"]).strip()
            return _engine().clarify_pending(
                sid,
                {
                    "field_id": item["field_id"],
                    "kind": "missing_part",
                    "heard": {"name": name, "surname": ""},
                    "options": [],
                },
                turn_id=ctx.turn_id,
            )

        return runner.run(
            "propose_field_values", body, mutating=True, field_ids=ids
        )

    @tool("confirm_field_values")
    def confirm_field_values(field_ids: list[str]) -> str:
        """Confirms pending candidate values.

        Use after the user agreed to your readback ("yes", "yeah, go ahead",
        "haan ji"). Only allowed when AWAITING starts with confirm: and lists
        these field ids. If the result has extra_answer, the user also
        answered the next question: propose it with propose_field_values.
        """

        def body(key: str) -> dict[str, Any]:
            awaiting = state.awaiting_at_start or ""
            if not awaiting.startswith("confirm:"):
                return _rejected(
                    "NOTHING_TO_CONFIRM", "No confirmation was requested."
                )
            extra = confirmation.split_affirmation(ctx.message)
            if extra is None:
                return _rejected(
                    "NOT_CONFIRMED",
                    "The user's message is not a clear yes to the readback.",
                )
            allowed = set(awaiting[len("confirm:") :].split(","))
            if not field_ids or not set(field_ids) <= allowed:
                return _rejected(
                    "NOT_AWAITED",
                    "Those fields are not awaiting confirmation.",
                )
            if extra and _restates_candidate(sid, field_ids, extra):
                return _rejected(
                    "RESTATED_VALUE",
                    "The user said yes but then gave a different value for "
                    "the same field. Propose that value instead.",
                )
            result = _engine().confirm_candidates(
                sid,
                list(field_ids),
                turn_id=ctx.turn_id,
                expected_revision=revision(),
                idempotency_key=key,
                is_current=ctx.is_current,
            )
            compact = with_events(result, _compact(result))
            if extra:
                compact["extra_answer"] = extra
            return compact

        return runner.run(
            "confirm_field_values",
            body,
            mutating=True,
            field_ids=list(field_ids),
        )

    @tool("reject_field_values")
    def reject_field_values(field_ids: list[str]) -> str:
        """Discards pending candidate values the user rejected.

        Then ask for the correct value.
        """

        def body(_key: str) -> dict[str, Any]:
            awaiting = state.awaiting_at_start or ""
            if not awaiting.startswith("confirm:"):
                return _rejected(
                    "NOTHING_TO_CONFIRM", "No confirmation was requested."
                )
            allowed = set(awaiting[len("confirm:") :].split(","))
            if not field_ids or not set(field_ids) <= allowed:
                return _rejected(
                    "NOT_AWAITED",
                    "Those fields are not awaiting confirmation.",
                )
            result = _engine().reject_candidates(
                sid,
                list(field_ids),
                turn_id=ctx.turn_id,
                style=ctx.language.style if ctx.language else "english",
            )
            return with_events(result, _compact(result))

        return runner.run(
            "reject_field_values",
            body,
            mutating=True,
            field_ids=list(field_ids),
        )

    @tool("ask_clarification")
    def ask_clarification(
        field_id: str,
        kind: Literal[
            "missing_part",
            "conflicting_values",
            "digit_count",
            "unclear_audio",
            "contradiction",
        ],
        heard: dict[str, Any] | None = None,
        options: list[Any] | None = None,
    ) -> str:
        """Records that you need to ask a clarifying question.

        heard lists what was understood (for example a date with a missing
        part); options lists values to contrast. Never writes a value.
        """

        def body(_key: str) -> dict[str, Any]:
            if field_id not in domain.FIELD_MAP:
                return _rejected(
                    "INVALID_FIELD_ID", f"Unknown field: {field_id}"
                )
            if kind not in AMBIGUITY_KINDS:
                return _rejected("INVALID_KIND", f"Unknown kind: {kind}")
            ambiguity: Ambiguity = {
                "field_id": field_id,
                "kind": kind,
                "heard": heard or {},
                "options": options or [],
            }
            result = _engine().clarify_pending(
                sid, ambiguity, turn_id=ctx.turn_id
            )
            return with_events(result, _compact(result))

        return runner.run(
            "ask_clarification", body, mutating=True, field_ids=[field_id]
        )

    @tool("skip_optional_field")
    def skip_optional_field(field_id: str) -> str:
        """Skips an optional field the user does not want to give.

        Required fields are rejected.
        """

        def body(key: str) -> dict[str, Any]:
            if field_id not in domain.FIELD_MAP:
                return _rejected(
                    "INVALID_FIELD_ID", f"Unknown field: {field_id}"
                )
            if blocked := fill_mode_guard():
                return blocked
            result = _engine().skip_field(
                sid,
                field_id,
                turn_id=ctx.turn_id,
                expected_revision=revision(),
                idempotency_key=key,
            )
            return with_events(result, _compact(result))

        return runner.run(
            "skip_optional_field", body, mutating=True, field_ids=[field_id]
        )

    @tool("get_missing_requirements")
    def get_missing_requirements() -> str:
        """Lists what is still needed.

        Required and optional missing field ids, manual actions, and
        attachments. Use for "what is left?".
        """

        def body(_key: str) -> dict[str, Any]:
            missing = _engine().get_missing_requirements(sid)
            return {"ok": True, "code": "MISSING", **missing}

        return runner.run("get_missing_requirements", body, mutating=False)

    @tool("prepare_review")
    def prepare_review() -> str:
        """Prepares the review of the whole draft.

        Returns validation issues and the critical values to read back. Use
        when all required fields are done or the user asks for a review.
        """

        def body(key: str) -> dict[str, Any]:
            if blocked := fill_mode_guard():
                return blocked
            response = _engine().prepare_review(
                sid,
                turn_id=ctx.turn_id,
                idempotency_key=key,
                expected_revision=revision(),
            )
            return {
                "ok": True,
                "code": response["code"],
                "issues": response["issues"],
                "critical_fields": response["critical_fields"],
                "can_approve": response["can_approve"],
            }

        return runner.run("prepare_review", body, mutating=True)

    @tool("approve_draft_export")
    def approve_draft_export(user_quote: str) -> str:
        """Approves generating the draft files.

        Only allowed after the review when AWAITING is export_approval and the
        user agreed: a plain yes ("yes", "haan") or "yes, generate the draft".
        Pass their exact words as user_quote.
        """

        def body(key: str) -> dict[str, Any]:
            if state.awaiting_at_start != "export_approval":
                return _rejected(
                    "APPROVAL_NOT_REQUESTED",
                    "Prepare the review and ask for approval first.",
                )
            if not _quote_in_message(user_quote, ctx.message):
                return _rejected(
                    "QUOTE_NOT_IN_MESSAGE",
                    "The quote must be the user's own words this turn.",
                )
            # Like draft consent, a plain yes counts as the answer to the
            # approval question just asked; a bare "okay" stays unclear.
            if not (
                turn_control.is_explicit_export_approval(user_quote)
                or confirmation.interpret_confirmation(ctx.message) == "yes"
            ):
                return _rejected(
                    "APPROVAL_NOT_EXPLICIT",
                    "Ask the user: shall I generate the draft? Yes or no.",
                )
            response = _engine().approve_export(
                sid,
                turn_id=ctx.turn_id,
                idempotency_key=key,
                expected_revision=revision(),
                approved=True,
            )
            return {
                "ok": True,
                "code": response["code"],
                "message": "Draft export approved.",
            }

        return runner.run("approve_draft_export", body, mutating=True)

    @tool("session_control")
    def session_control(
        action: Literal["pause", "resume", "reset_request", "reset_confirm"],
    ) -> str:
        """Pauses, resumes, or resets the session.

        A reset takes two steps: reset_request (then ask the user to confirm),
        and on a later turn reset_confirm after they confirm. Reset deletes
        the draft.
        """

        def body(_key: str) -> dict[str, Any]:
            engine = _engine()
            info = _session_info(sid)
            if action == "pause":
                result = engine.set_mode(
                    sid, "PAUSED", turn_id=ctx.turn_id, reason="user_pause"
                )
            elif action == "resume":
                if info["mode"] != "PAUSED" or not info["paused_from_mode"]:
                    return _rejected("NOT_PAUSED", "The session is not paused.")
                result = engine.set_mode(
                    sid,
                    info["paused_from_mode"],
                    turn_id=ctx.turn_id,
                    reason="user_resume",
                )
            elif action == "reset_request":
                state.reset_requested = True
                return {
                    "ok": True,
                    "code": "RESET_CONFIRMATION_REQUESTED",
                    "message": "Ask the user to confirm deleting the draft.",
                }
            elif action == "reset_confirm":
                if state.awaiting_at_start != "reset_confirmation":
                    return _rejected(
                        "RESET_NOT_REQUESTED",
                        "Ask the user to confirm the reset first.",
                    )
                if _has_negation(ctx.message) or not (
                    engine._is_bare_affirmative(ctx.message)
                    or _is_explicit_reset(ctx.message)
                ):
                    return _rejected(
                        "RESET_NOT_EXPLICIT",
                        "Ask the user to say yes to deleting the draft.",
                    )
                engine.delete_session(sid)
                state.session_deleted = True
                return {
                    "ok": True,
                    "code": "SESSION_RESET",
                    "message": "The draft was deleted.",
                }
            else:
                return _rejected("INVALID_ACTION", f"Unknown action: {action}")
            return with_events(result, _compact(result))

        return runner.run("session_control", body, mutating=True)

    return [
        get_form_state,
        retrieve_form6_faq,
        triage_route,
        start_application,
        propose_field_values,
        confirm_field_values,
        reject_field_values,
        ask_clarification,
        skip_optional_field,
        get_missing_requirements,
        prepare_review,
        approve_draft_export,
        session_control,
    ]


TOOL_NAMES = (
    "get_form_state",
    "retrieve_form6_faq",
    "triage_route",
    "start_application",
    "propose_field_values",
    "confirm_field_values",
    "reject_field_values",
    "ask_clarification",
    "skip_optional_field",
    "get_missing_requirements",
    "prepare_review",
    "approve_draft_export",
    "session_control",
)
