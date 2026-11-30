"""Shared types for the engine tool API and the agent turn context.

Append-only: add fields, never rename or remove them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypedDict

if TYPE_CHECKING:
    from .activity import ActivityCallback, TurnTimer
    from .voice_hooks import TurnLanguage


class FieldUpdate(TypedDict):
    """One proposed field value. A `value` of None means "skip"."""

    field_id: str
    value: Any


class Ambiguity(TypedDict):
    """What was heard for a field when the value could not be trusted.

    `kind` is one of "missing_part", "conflicting_values", "digit_count",
    "unclear_audio", or "contradiction".
    """

    field_id: str
    kind: str
    heard: dict[str, Any]
    options: list[Any]


class ToolResult(TypedDict):
    """Result of an engine tool call."""

    ok: bool
    code: str
    message: str
    session_id: str
    revision: int
    committed: list[dict]
    needs_confirmation: list[dict]
    clarifications: list[Ambiguity]
    invalid: list[dict]
    all_required_confirmed: bool
    next_action: str
    ui_events: list[dict]


@dataclass
class TurnContext:
    """Everything one conversational turn needs.

    Attributes:
        session_id: The draft session.
        message: The user's (already stripped or raw) message text.
        turn_id: Unique id of this turn.
        idempotency_key: Key under which the turn response is cached.
        expected_revision: Revision the client last saw.
        is_current: Returns False when a newer voice turn replaced this one.
        on_activity: Callback reporting slow-operation phases for fillers.
        language: The language decision for this turn, if known.
        timer: Per-stage timing accumulator.
        overlap_suspected: True when the user may have spoken over the bot.
        on_reply_sentence: Receives each complete sentence of the agent's
            reply while the model is still writing (voice streaming).
    """

    session_id: str
    message: str
    turn_id: str
    idempotency_key: str
    expected_revision: int
    is_current: Callable[[], bool] | None = None
    on_activity: ActivityCallback | None = None
    language: TurnLanguage | None = None
    timer: TurnTimer | None = None
    overlap_suspected: bool = False
    on_reply_sentence: Callable[[str], None] | None = None
