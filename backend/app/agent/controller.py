"""Runs one conversational turn through the form-filling agent."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import re
from collections.abc import Callable
from typing import Any

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.messages import AIMessageChunk
from langgraph.errors import GraphRecursionError
from loguru import logger

from .. import confirmation
from .. import domain
from .. import llm
from ..activity import TurnTimer
from ..config import settings
from ..contracts import TurnContext
from ..database import connect
from ..database import decode_json
from ..normalizers import normalize_field
from ..replies import field_prompt
from ..replies import reply
from ..validators import next_field
from . import prompt as prompt_lib
from . import tools as tools_lib

AGENT_MODE = "form_agent"
FALLBACK_MODE = "deterministic_fallback"
FAST_MODE = "fast_path"
_MAX_TOKENS = 400
# Claims of a saved value are only true if a tool returned COMMITTED.
_SAVED_CLAIM = re.compile(
    r"\b(saved|updated|recorded|noted|all done|that'?s done|that is done|"
    r"ho gaya|save kar|update kar|note kar liya|darj)\b",
    re.IGNORECASE,
)
_STANDALONE_DONE = re.compile(r"^\W*done\W*$", re.IGNORECASE)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?\u0964])\s+")
_NON_WORD = re.compile(r"[\W_]+")
# A question about starting the draft, in either word order.
_ASKS_TO_START = re.compile(
    r"\b(start|begin|shuru)\b[^.?!]*\bdraft\b[^.!]*\?"
    r"|\bdraft\b[^.?!]*\b(start|begin|shuru)\w*\b[^.!]*\?",
    re.IGNORECASE,
)
_HISTORY_EXCHANGES = 2
_HISTORY_CLIP = 150
_FILL_ACTIVE_MODES = frozenset({"FILL"})


def _engine() -> Any:
    """Imports the engine lazily; the engine imports this package."""
    from .. import engine

    return engine


def _rag() -> Any:
    from .. import rag_agent

    return rag_agent


def build_model() -> BaseChatModel:
    """Builds the chat model for the agent. Tests replace this."""
    return llm.get_chat_model(max_tokens=_MAX_TOKENS)


def _message_text(message: Any) -> str:
    return _chunk_text(message).strip()


def _chunk_text(message: Any) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return ""


def split_sentences(text: str) -> list[str]:
    """Splits reply text into sentences, the unit streamed to speech."""
    return [s.strip() for s in _SENTENCE_SPLIT.split(text.strip()) if s.strip()]


def unspoken_tail(reply_text: str, spoken: list[str]) -> str:
    """Returns the part of the final reply not already streamed.

    Streamed sentences are skipped in order; anything the controller added
    afterwards (a readback, the consent phrase) or replaced stays in the tail.

    Args:
        reply_text: The final reply.
        spoken: The sentences already streamed, in order.

    Returns:
        The text still to speak, possibly empty.
    """
    pending = list(spoken)
    tail: list[str] = []
    for sentence in split_sentences(reply_text):
        if pending and sentence == pending[0]:
            pending.pop(0)
        else:
            tail.append(sentence)
    return " ".join(tail)


class _SentenceStream:
    """Releases complete sentences of the model's reply while it streams.

    A sentence is released only once more text follows it, so the last
    sentence of each model message stays held and reaches speech through the
    final reply instead. Text of a message that calls a tool is dropped, a
    save claim is dropped unless a tool committed this turn, and nothing is
    released once the turn is abandoned, cancelled or superseded.
    """

    def __init__(
        self,
        emit: Callable[[str], None],
        state: tools_lib.TurnState,
        is_current: Callable[[], bool] | None,
    ) -> None:
        self._emit = emit
        self._state = state
        self._is_current = is_current
        self._message_id: str | None = None
        self._buffer = ""
        self._tool_calling = False
        self.released: list[str] = []

    def feed(self, chunk: AIMessageChunk) -> None:
        if chunk.id != self._message_id:
            self._message_id = chunk.id
            self._buffer = ""
            self._tool_calling = False
        if chunk.tool_call_chunks or chunk.tool_calls:
            self._tool_calling = True
            self._buffer = ""
        if self._tool_calling:
            return
        self._buffer += _chunk_text(chunk)
        *complete, self._buffer = _SENTENCE_SPLIT.split(self._buffer)
        for sentence in complete:
            self._release(sentence.strip())

    def _release(self, sentence: str) -> None:
        if not sentence or self._state.abandoned or self._state.cancelled:
            return
        if self._is_current is not None and not self._is_current():
            return
        if not self._state.committed and _is_claim(sentence):
            return
        if any(
            _normalized(sentence) == _normalized(said) for said in self.released
        ):
            return  # The model repeated itself.
        self.released.append(sentence)
        try:
            self._emit(sentence)
        except Exception:  # Speech is best effort; the turn must go on.
            logger.exception("Streaming a reply sentence failed")


def _final_reply(messages: list[Any]) -> tuple[str, bool]:
    """Returns the last model text and whether it was a final answer."""
    last_text = ""
    for message in reversed(messages):
        if not isinstance(message, AIMessage):
            continue
        text = _message_text(message)
        if not text:
            continue
        if not message.tool_calls:
            return text, True
        last_text = last_text or text
    return last_text, False


def _run(
    agent: Any,
    payload: dict[str, Any],
    config: dict[str, Any],
    stream: _SentenceStream | None,
) -> dict[str, Any]:
    if stream is None:
        return agent.invoke(payload, config)
    final: dict[str, Any] | None = None
    for mode, item in agent.stream(
        payload, config, stream_mode=["messages", "values"]
    ):
        if mode == "values":
            final = item
        elif isinstance(chunk := item[0], AIMessageChunk):
            stream.feed(chunk)
    if final is None:
        raise RuntimeError("The agent stream ended without a final state")
    return final


def _invoke(
    agent: Any,
    payload: dict[str, Any],
    state: tools_lib.TurnState,
    stream: _SentenceStream | None = None,
) -> list[Any] | None:
    """Invokes the agent under the wall timeout.

    With `stream`, the model's reply is streamed and complete sentences are
    released to it while the model is still writing.

    Returns:
        The messages, or None if the step limit ended the run.

    Raises:
        TimeoutError: The turn exceeded `FORM_AGENT_TIMEOUT_S`.
    """
    config = {"recursion_limit": 2 * state.max_steps + 3}
    executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="form-agent"
    )
    future = executor.submit(_run, agent, payload, config, stream)
    try:
        return future.result(timeout=settings.form_agent_timeout_s)["messages"]
    except concurrent.futures.TimeoutError as error:
        state.abandoned = True
        with state.lock:  # Wait for any tool already running.
            pass
        raise TimeoutError("Form agent turn timed out") from error
    except GraphRecursionError:
        state.budget_exhausted = True
        return None
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def _awaiting_for(
    final: dict[str, Any], state: tools_lib.TurnState
) -> str | None:
    """Chooses what the bot's closing question expects."""
    mode = final["mode"]
    if state.reset_requested:
        return "reset_confirmation"
    if state.clarify_field and mode in tools_lib.FILL_MODES:
        return f"field:{state.clarify_field}"
    confirm = sorted(
        field_id
        for field_id, item in final["candidates"].items()
        if item["status"] == "requires_confirmation"
    )
    if confirm:
        return "confirm:" + ",".join(confirm)
    if mode == "REVIEW" and (
        any(
            item["tool"] == "prepare_review"
            and item["result"].get("can_approve")
            for item in state.outcomes
        )
        # Approval stays requested until the draft changes; the engine
        # re-checks the revision and blocking issues when approving.
        or (state.awaiting_at_start == "export_approval" and not state.mutated)
    ):
        return "export_approval"
    if mode == "TRIAGE" and not final["triage"].get("previously_enrolled"):
        return "draft_consent"
    if mode in _FILL_ACTIVE_MODES and final["active_field"]:
        return f"field:{final['active_field']}"
    return None


def _style_of(ctx: TurnContext) -> str:
    """Returns the reply style of the turn."""
    return ctx.language.style if ctx.language is not None else "english"


def _pending_prompt(
    final: dict[str, Any], style: str = "english"
) -> str | None:
    pending = final.get("active_field")
    if pending and pending in domain.FIELD_MAP and final["mode"] == "FILL":
        return field_prompt(pending, style)
    return None


def _safe_reply(
    final: dict[str, Any],
    state: tools_lib.TurnState,
    style: str = "english",
) -> str:
    """Builds a reply from engine facts only (no model text)."""
    lang = confirmation.lang_for(style)
    prompt = _pending_prompt(final, style)
    for item in reversed(state.outcomes):
        confirm = item["result"].get("needs_confirmation")
        if confirm:
            heard = "; ".join(
                str(entry.get("spellback") or entry["value"])
                for entry in confirm
            )
            return reply("confirm_readback", lang, heard=heard)
    if state.committed:
        labels = ", ".join(
            domain.FIELD_MAP[item["field_id"]].label for item in state.committed
        )
        text = reply("saved", lang, labels=labels)
        # The demo's "saved" line is empty: speak only the next question.
        return f"{text} {prompt}".strip() if prompt else text
    if prompt:
        return reply("could_not_map", lang, prompt=prompt)
    return reply("ask_for_review", lang)


def _is_claim(sentence: str) -> bool:
    return bool(
        _SAVED_CLAIM.search(sentence) or _STANDALONE_DONE.match(sentence)
    )


def _drop_claims(
    text: str,
    final: dict[str, Any],
    state: tools_lib.TurnState,
    style: str = "english",
) -> str:
    """Removes sentences claiming a save when no tool committed anything."""
    if state.committed:
        return text
    sentences = _SENTENCE_SPLIT.split(text)
    kept = [s for s in sentences if not _is_claim(s)]
    if len(kept) == len(sentences):
        return text
    if kept:
        return " ".join(kept)
    # Nothing left: after a FAQ lookup, go back to the pending question.
    prompt = _pending_prompt(final, style)
    if state.chunk_ids and prompt:
        return prompt
    return _safe_reply(final, state, style)


def _asks_consent(text: str) -> bool:
    lowered = text.casefold()
    return (
        "start my draft" in lowered
        or "shuru karo" in lowered
        or bool(_ASKS_TO_START.search(text))
    )


def _consent_prompt(text: str, style: str) -> str:
    """Returns the consent question to append to a reply that lacks one.

    A plain yes answers it; no fixed phrase is required.
    """
    del text  # The reply never already asks here (see `_asks_consent`).
    return reply("start_consent_question", confirmation.lang_for(style))


def _normalized(text: str) -> str:
    """Letters and digits only, so quotes and punctuation do not matter."""
    return _NON_WORD.sub("", text.casefold())


def _clip(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _history(session_id: str) -> list[dict[str, str]]:
    """Returns the last exchanges as prior chat messages (about 600 chars).

    Only agent turns that stored their `user_message` are recoverable.
    """
    with connect() as db:
        rows = db.execute(
            "SELECT response_json FROM operations WHERE session_id=? "
            "ORDER BY rowid DESC LIMIT 20",
            (session_id,),
        ).fetchall()
    pairs: list[tuple[str, str]] = []
    for row in rows:
        data = decode_json(row["response_json"], {})
        if not isinstance(data, dict):
            continue
        user, bot = data.get("user_message"), data.get("reply")
        if user and bot:
            pairs.append(
                (_clip(user, _HISTORY_CLIP), _clip(bot, _HISTORY_CLIP))
            )
        if len(pairs) == _HISTORY_EXCHANGES:
            break
    messages: list[dict[str, str]] = []
    for user, bot in reversed(pairs):
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": bot})
    return messages


def _without_repeats(text: str) -> str:
    """Drops sentences the model already said in the same reply.

    The model sometimes writes its question twice; spoken, that sounds
    like a stutter.
    """
    kept: list[str] = []
    seen: set[str] = set()
    for sentence in split_sentences(text):
        key = _normalized(sentence)
        if key and key in seen:
            continue
        seen.add(key)
        kept.append(sentence)
    return " ".join(kept)


def _compose_reply(
    messages: list[Any] | None,
    final: dict[str, Any],
    state: tools_lib.TurnState,
    style: str = "english",
) -> str:
    text, is_final = _final_reply(messages or [])
    text = _without_repeats(text)
    if state.budget_exhausted or not is_final:
        prompt = _pending_prompt(final, style)
        text = _drop_claims(text, final, state, style) if text else ""
        text = text or _safe_reply(final, state, style)
        if prompt and prompt.casefold() not in text.casefold():
            text = f"{text} {prompt}"
        return text
    return _drop_claims(text, final, state, style)


def _ensure_readback(
    text: str,
    final: dict[str, Any],
    state: tools_lib.TurnState,
    ctx: TurnContext,
) -> str:
    """Appends the readback when the model forgot to read a candidate back.

    A value held for confirmation must be read back to the user, so the reply
    always contains each pending spellback.
    """
    spoken = _normalized(text)
    missing = [
        (field_id, item["spellback"])
        for field_id in state.confirm_ids
        if (item := final["candidates"].get(field_id))
        and item["status"] == "requires_confirmation"
        and item.get("spellback")
        and _normalized(item["spellback"]) not in spoken
    ]
    if not missing:
        return text
    style = _style_of(ctx)
    heard = "; ".join(
        f"{domain.FIELD_MAP[field_id].label}: {spellback}"
        for field_id, spellback in missing
    )
    lang = confirmation.lang_for(style)
    return f"{text} {reply('confirm.ask', lang, heard=heard)}".strip()


def _next_action(final: dict[str, Any]) -> str:
    awaiting = final.get("awaiting") or ""
    if final["triage"].get("previously_enrolled"):
        return "route_official"
    if awaiting.startswith("confirm:"):
        return "confirm"
    if final["active_field"]:
        return "answer_field"
    return "review"


def _fallback(
    ctx: TurnContext, state: tools_lib.TurnState, timer: TurnTimer
) -> dict[str, Any]:
    """Handles an agent failure.

    If a tool already changed the draft, the deterministic engine must not
    re-run (it would double-commit), so the reply is built from engine facts.
    Otherwise the deterministic engine handles the turn.
    """
    if state.mutated:
        return _finish(ctx, None, state, timer, agent_mode=FALLBACK_MODE)
    engine = _engine()
    with connect() as db:
        revision = int(engine.session_row(db, ctx.session_id)["revision"])
    result = engine._process_message_deterministic(
        dataclasses.replace(ctx, expected_revision=revision)
    )
    result["agent_mode"] = FALLBACK_MODE
    result["ui_events"] = [*state.ui_events, *result.get("ui_events", [])]
    return result


def _load_prompt(session_id: str) -> str:
    with connect() as db:
        row = db.execute(
            "SELECT supervisor_prompt FROM session_settings WHERE session_id=?",
            (session_id,),
        ).fetchone()
    return row["supervisor_prompt"] if row else prompt_lib.SYSTEM_PROMPT


def _finish(
    ctx: TurnContext,
    messages: list[Any] | None,
    state: tools_lib.TurnState,
    timer: TurnTimer,
    agent_mode: str = AGENT_MODE,
) -> dict[str, Any]:
    engine = _engine()
    if state.cancelled or (ctx.is_current and not ctx.is_current()):
        raise engine.FormMitraError(
            "GENERATION_CANCELLED",
            reply("generation_cancelled"),
            status_code=409,
        )
    if state.session_deleted:
        text = reply("session_reset", confirmation.lang_for(_style_of(ctx)))
        return {
            "ok": True,
            "code": "SESSION_RESET",
            "session_id": ctx.session_id,
            "reply": text,
            "message": text,
            "assistant_message": text,
            "changes": [],
            "errors": [],
            "source": None,
            "agent_mode": agent_mode,
            "retrieved_chunk_ids": [],
            "next_action": "none",
            "ui_events": state.ui_events,
        }
    final = engine.get_state(ctx.session_id)
    style = _style_of(ctx)
    text = _ensure_readback(
        _compose_reply(messages, final, state, style), final, state, ctx
    )
    if final["mode"] == "TRIAGE" and not final["triage"].get(
        "previously_enrolled"
    ):
        # A first-time voter came here to make a draft: start it instead of
        # asking for permission.
        engine.start_application(
            ctx.session_id,
            turn_id=ctx.turn_id,
            idempotency_key=f"{ctx.idempotency_key}:autostart",
            expected_revision=final["revision"],
            consent=True,
        )
        final = engine.get_state(ctx.session_id)
        started = reply(
            "draft_started",
            confirmation.lang_for(style),
            next=_pending_prompt(final, style) or "",
        ).strip()
        text = (
            started
            if "?" in text or _asks_consent(text)
            else (f"{text} {started}")
        )
    elif final["mode"] == "FILL" and _asks_consent(text):
        # The draft is already started; never ask permission to start it.
        text = reply(
            "draft_started",
            confirmation.lang_for(style),
            next=_pending_prompt(final, style) or "",
        ).strip()
    awaiting = _awaiting_for(final, state)
    if awaiting == "draft_consent" and not _asks_consent(text):
        if "?" in text:
            # The model asked something else (often the first field) while
            # the draft has not started: ask only for consent.
            text = _consent_prompt(text, style)
        else:
            text = f"{text} {_consent_prompt(text, style)}"
    engine.set_awaiting(ctx.session_id, awaiting)
    final = engine.get_state(ctx.session_id)
    timer.lap("reply")
    response = {
        "ok": True,
        "code": "TURN_PROCESSED",
        "session_id": ctx.session_id,
        "revision": final["revision"],
        "mode": final["mode"],
        "reply": text,
        "message": text,
        "assistant_message": text,
        "changes": state.committed,
        "errors": state.errors,
        "source": state.source,
        "agent_mode": agent_mode,
        "user_message": ctx.message.strip(),
        "retrieved_chunk_ids": state.chunk_ids,
        "next_action": _next_action(final),
        "ui_events": state.ui_events,
    }
    with connect() as db:
        if cached := engine._cached_operation(
            db, ctx.session_id, ctx.idempotency_key
        ):
            return cached
        engine._save_operation(
            db, ctx.session_id, ctx.idempotency_key, response
        )
    return {**final, **response, "state": final}


_RELATION_ID = "relative.relationship_type"

# Answers simple enough to save without the model: one field, one clean value.
_FAST_KINDS = frozenset({"date", "pin", "state"})
_FAST_MAX_WORDS = 6
_FAST_NEGATION = re.compile(
    r"\b(?:no|not|don'?t|never|nahi\w*|mat)\b", re.IGNORECASE
)


def _fast_answer(
    message: str, current: dict[str, Any]
) -> dict[str, Any] | None:
    """Returns the update for a clean answer to the pending field, if any.

    Only option fields, dates, PIN codes and states qualify; free text and
    names always go to the model. A question, a negation, a long reply or a
    value that needs clarifying also goes to the model.
    """
    field_id = current.get("active_field")
    awaiting = current.get("awaiting") or ""
    if not field_id or awaiting not in ("", f"field:{field_id}"):
        return None
    spec = domain.FIELD_MAP.get(field_id)
    if spec is None or spec.manual_only:
        return None
    if not (spec.options and len(spec.options) > 1) and (
        spec.kind not in _FAST_KINDS
    ):
        return None
    if (
        "?" in message
        or len(message.split()) > _FAST_MAX_WORDS
        or _FAST_NEGATION.search(message)
    ):
        return None
    if field_id == _RELATION_ID and len(message.split()) > 1:
        # "My father Ravi Kumar" also carries the relative's name; only the
        # model can split it into both fields instead of dropping the name.
        return None
    result = normalize_field(spec, message)
    if result.value is None or result.ambiguity or result.error:
        return None
    readback = confirmation.needs_confirmation(spec, result, "user")
    # Saving the last field leads to the review, which the model handles.
    if (
        not readback
        and next_field({**current["values"], field_id: result.value}) is None
    ):
        return None
    return {"field_id": field_id, "value": message}


def _fast_confirm(message: str, current: dict[str, Any]) -> list[str] | None:
    """Returns the field ids a plain "yes" confirms, if that is the turn."""
    awaiting = current.get("awaiting") or ""
    if not awaiting.startswith("confirm:"):
        return None
    if confirmation.interpret_confirmation(message) != "yes":
        return None
    field_ids = awaiting[len("confirm:") :].split(",")
    candidates = current.get("candidates", {})
    values = {
        **current["values"],
        **{
            field_id: candidates[field_id]["value"]
            for field_id in field_ids
            if field_id in candidates
        },
    }
    # Confirming the last field leads to the review, which the model handles.
    if next_field(values) is None:
        return None
    return field_ids


def _fast_path(ctx: TurnContext, timer: TurnTimer) -> dict[str, Any] | None:
    """Handles a plain answer or a plain "yes" without calling the model.

    The same guarded tools do the work and the reply comes from templates,
    so the turn skips both model round trips. Anything else returns None
    and the model handles the turn.

    Args:
        ctx: The turn context.
        timer: The turn timer.

    Returns:
        The turn response, or None when the turn needs the model.
    """
    current = _engine().get_state(ctx.session_id)
    if current["mode"] != "FILL":
        return None
    message = ctx.message.strip()
    confirm_ids = _fast_confirm(message, current)
    update = None if confirm_ids else _fast_answer(message, current)
    if not confirm_ids and update is None:
        return None
    state = tools_lib.new_turn_state(ctx)
    by_name = {t.name: t for t in tools_lib.make_tools(ctx, state)}
    if confirm_ids:
        by_name["confirm_field_values"].invoke({"field_ids": confirm_ids})
    else:
        by_name["propose_field_values"].invoke({"updates": [update]})
    if not state.mutated:
        return None  # Refused or invalid: let the model explain.
    timer.lap("fast_path")
    final = _engine().get_state(ctx.session_id)
    text = _safe_reply(final, state, _style_of(ctx))
    return _finish(
        ctx, [AIMessage(content=text)], state, timer, agent_mode=FAST_MODE
    )


def handle_turn(ctx: TurnContext) -> dict[str, Any]:
    """Runs one turn: the model leads, tools change the form.

    Falls back to the deterministic engine on a model error or timeout.

    Args:
        ctx: The turn context.

    Returns:
        The turn response, in the same shape as the deterministic path.

    Raises:
        FormMitraError: Empty message, stale revision, unknown session, or a
            superseded turn (GENERATION_CANCELLED).
    """
    engine = _engine()
    timer = ctx.timer or TurnTimer(ctx.turn_id)
    message = ctx.message.strip()
    if not message:
        raise engine.FormMitraError("EMPTY_MESSAGE", reply("empty_message"))
    if ctx.overlap_suspected:
        # Two speakers suspected (stream 06): propose nothing.
        return engine.single_speaker_response(ctx)
    with connect() as db:
        session = engine.session_row(db, ctx.session_id)
        if cached := engine._cached_operation(
            db, ctx.session_id, ctx.idempotency_key
        ):
            timer.outcome = "cached"
            return cached
        if ctx.expected_revision != session["revision"]:
            raise engine.FormMitraError(
                "STALE_REVISION", reply("stale_revision"), status_code=409
            )
        suspended = decode_json(session["suspended_json"], [])
        clarification = decode_json(session["pending_clarification_json"])
    timer.lap("session_check")
    if (
        settings.form_agent_fast_path
        and clarification is None
        and (fast := _fast_path(ctx, timer))
    ):
        return fast
    state = tools_lib.new_turn_state(ctx)
    try:
        current = engine.get_state(ctx.session_id)
        system_prompt = (
            _rag().effective_system_prompt(_load_prompt(ctx.session_id))
            + "\n\n"
            + prompt_lib.field_catalog()
            + "\n\nCONTEXT\n"
            + prompt_lib.build_turn_context(
                current, ctx.language, suspended, clarification
            )
        )
        agent = create_agent(
            model=build_model(),
            tools=tools_lib.make_tools(ctx, state),
            system_prompt=system_prompt,
            name="formmitra_form_agent",
        )
        timer.lap("agent_setup")
        stream = (
            _SentenceStream(ctx.on_reply_sentence, state, ctx.is_current)
            if ctx.on_reply_sentence is not None
            else None
        )
        messages = _invoke(
            agent,
            {
                "messages": [
                    *_history(ctx.session_id),
                    {"role": "user", "content": message},
                ]
            },
            state,
            stream,
        )
        timer.lap("agent_invoke")
    except engine.FormMitraError:
        raise
    except Exception:  # Isolation boundary: any LLM failure falls back.
        logger.exception("Form agent failed; using the deterministic path")
        state.abandoned = True
        if state.cancelled:
            raise engine.FormMitraError(
                "GENERATION_CANCELLED",
                reply("generation_cancelled"),
                status_code=409,
            ) from None
        return _fallback(ctx, state, timer)
    result = _finish(ctx, messages, state, timer)
    if stream is not None and stream.released:
        # Not cached: an idempotent replay streams nothing.
        result["streamed_reply"] = list(stream.released)
    return result
