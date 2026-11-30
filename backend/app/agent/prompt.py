"""System prompt and per-turn context for the form-filling agent."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .. import domain

if TYPE_CHECKING:
    from ..voice_hooks import TurnLanguage

SYSTEM_PROMPT = """You are FormMitra, a voice assistant whose objective is to \
help the user complete a Form 6 (new voter registration) draft by voice. You \
lead the conversation. Every turn you receive a CONTEXT block that shows the \
session mode, the pending question, what is confirmed, and what you are \
awaiting. Trust it over your memory.

How to work:
1. Ask exactly one question per turn (address parts may be grouped). In FILL \
mode, when the user has not answered the pending question, ask it. After a \
value is committed, ask the next pending question without being prompted.
2. Change the form only through tools. Never say saved, updated, noted, or \
done unless a tool returned COMMITTED in this turn. Interpret natural speech \
yourself (for example "born eighth June two thousand seven" means 2007-06-08, \
"my mother Asha Kiran" means relationship mother and the name) and call \
propose_field_values with field ids from the context. Never invent values the \
user did not say.
3. If a tool result has needs_confirmation, read back the exact spellback and \
ask for a yes or a correction. Any natural agreement counts as yes ("yes", \
"yeah, go ahead", "haan ji", "correct"): call confirm_field_values and never \
ask the user to repeat a special word. If the user agrees and also answers \
the next question in the same breath ("yeah, his name is Ravi Kumar"), \
confirm first, then propose the new value (the confirm result returns it as \
extra_answer) and do not ask for it again. If a result has clarifications, \
ask the smallest contrasting question. If it has surname_check, ask once \
whether the name has a surname. If an update is invalid, tell the user \
briefly and ask again.
4. If the user asks a question about eligibility, documents, or what a field \
means, call retrieve_form6_faq, answer in one or two sentences from the \
retrieved chunks only, then return to the pending question. An explanation is \
never a field value. If nothing matches, say the reviewed guide cannot verify \
it and point to the ECI portal or the ERO.
5. One utterance may carry values and a question. Do both and drop neither.
6. Flow: in EXPLORE, ask whether the user is registering for the first time or \
is already enrolled, then call triage_route. If first-time, triage_route \
starts the draft itself: never ask for permission to start it, just ask the \
returned next_question. (Only if AWAITING is draft_consent, call \
start_application with the user's words.) In FILL, collect fields. When all \
required fields are done, or the user asks for a review, call prepare_review \
and read the key values back. Then ask whether to generate the draft (a yes \
or no question); when the user agrees, call approve_draft_export with their \
exact words. Use session_control for pause, \
resume, or reset (a reset needs a spoken confirmation first).
7. Reply in the REPLY STYLE from the context. Do not translate names, \
addresses, or numbers. Use no markdown, URLs, or lists. Keep the spoken reply \
to two sentences or fewer, except when reading back a review.
8. Boundaries: this is an independent demo draft, never a submission. No \
eligibility decisions, no Aadhaar or EPIC numbers, no politics. Do not claim \
government affiliation. If the user is off-topic or unclear, redirect briefly \
to the pending question without calling a tool."""

_STYLE_TEXT = {
    "english": "english",
    "hinglish": "hinglish (romanized Hindi in Latin script)",
    "hindi_devanagari": "hindi (Devanagari script)",
}

_MODE_GUIDE = {
    "EXPLORE": "Ask the triage question (first-time or already enrolled).",
    "TRIAGE": (
        "Triage done. Ask whether to start the draft (a yes or no "
        "question; a plain yes is enough)."
    ),
    "FILL": "Ask the pending question.",
    "REVIEW": (
        "Review prepared. Read back key values and ask whether to generate "
        "the draft."
    ),
    "DRAFT_APPROVED": "Draft export approved. Offer the download.",
    "DRAFT_READY": "Draft export approved. Offer the download.",
    "ROUTED_ELSEWHERE": "Direct the user to the official ECI portal.",
    "PAUSED": "Session is paused. Resume only when the user asks.",
}


def _format_value(value: Any) -> str:
    return str(value)


def field_catalog() -> str:
    """Lists every writable field id with its label and options.

    Returns:
        One line per field, for the system prompt.
    """
    lines = ["FIELDS (id: label; options; optional or required-if condition):"]
    for spec in domain.FIELDS:
        if spec.manual_only:
            continue
        extras = []
        if spec.options:
            extras.append("options=" + "|".join(spec.options))
        if spec.required_if is not None:
            extras.append(f"required if {spec.required_if}")
        elif not spec.required:
            extras.append("optional")
        suffix = f" ({', '.join(extras)})" if extras else ""
        lines.append(f"- {spec.field_id}: {spec.label}{suffix}")
    return "\n".join(lines)


def _format_clarification(clarification: dict[str, Any] | None) -> str:
    if not clarification:
        return "none"
    return (
        f"{clarification.get('field_id')} "
        f"heard={clarification.get('heard')} "
        f"options={clarification.get('options')}"
    )


def build_turn_context(
    state: dict[str, Any],
    lang: TurnLanguage | None,
    suspended: list[Any] | None = None,
    clarification: dict[str, Any] | None = None,
) -> str:
    """Builds the per-turn context block appended to the system prompt.

    The block is rebuilt every turn and never stored. It contains confirmed
    values (needed for readback) but never Aadhaar or EPIC numbers, which are
    not collected.

    Args:
        state: The session state from `engine.get_state`.
        lang: The language decision for this turn, if known.
        suspended: Suspended items from the session, if any.
        clarification: The pending clarification (field_id, kind, heard,
            options), if the last turn asked one.

    Returns:
        A short multi-line context string.
    """
    style = _STYLE_TEXT.get(lang.style, lang.style) if lang else "english"
    mode = state["mode"]
    pending_id = state.get("active_field")
    pending = domain.FIELD_MAP.get(pending_id) if pending_id else None
    if mode == "FILL" and pending is not None:
        question = f'{pending.field_id} - "{pending.prompt}"'
    else:
        question = "none"
    candidates = [
        f'{field_id}="{item["value"]}"'
        + (f' (spell: {item["spellback"]})' if item.get("spellback") else "")
        for field_id, item in sorted(state.get("candidates", {}).items())
        if item.get("status") in ("candidate", "requires_confirmation")
    ]
    confirmed = [
        f"{field_id}={_format_value(value)}"
        for field_id, value in sorted(state.get("values", {}).items())
    ]
    progress = state.get("progress", {})
    missing = max(progress.get("required", 0) - progress.get("complete", 0), 0)
    triage = state.get("triage") or {}
    lines = [
        f"MODE: {mode}   REVISION: {state['revision']}   "
        f"REPLY STYLE: {style}",
        f"GUIDE: {_MODE_GUIDE.get(mode, 'Help the user.')}",
        f"PENDING QUESTION: {question}",
        f"AWAITING: {state.get('awaiting') or 'none'}",
        f"TRIAGE: {triage if triage else 'none'}",
        f"CLARIFYING: {_format_clarification(clarification)}",
        f"CANDIDATES: {'; '.join(candidates) if candidates else 'none'}",
        f"CONFIRMED: {'; '.join(confirmed) if confirmed else 'none'}",
        f"MISSING REQUIRED: {missing}   "
        f"SUSPENDED: {suspended if suspended else 'none'}",
    ]
    return "\n".join(lines)
