from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from loguru import logger


class Op(StrEnum):
    GENERIC = "generic"
    RAG = "rag"
    FORM_TOOL = "form_tool"


ActivityPhase = Literal["started", "retrieving", "retrieved", "composing", "failed"]


@dataclass(frozen=True, slots=True)
class Activity:
    turn_id: str
    op: Op
    phase: ActivityPhase


ActivityCallback = Callable[[Activity], None]


class TurnTimer:
    """Accumulates per-stage durations for one turn. Logs timings only, never content."""

    def __init__(self, turn_id: str) -> None:
        self.turn_id = turn_id
        self.started_at = time.perf_counter()
        self._last_lap = self.started_at
        self.stages: dict[str, float] = {}
        self.outcome: str | None = None

    def add(self, stage: str, elapsed_ms: float) -> None:
        self.stages[stage] = self.stages.get(stage, 0.0) + elapsed_ms

    def lap(self, stage: str) -> None:
        """Attribute the time since the previous lap to `stage`."""
        now = time.perf_counter()
        self.add(stage, (now - self._last_lap) * 1000)
        self._last_lap = now

    def log(self, outcome: str) -> None:
        outcome = self.outcome or outcome
        total_ms = round((time.perf_counter() - self.started_at) * 1000, 1)
        stages = {name: round(ms, 1) for name, ms in self.stages.items()}
        logger.bind(
            turn_timing=True,
            turn_id=self.turn_id,
            outcome=outcome,
            total_ms=total_ms,
            stages=stages,
        ).info(
            "turn_timing turn_id={} outcome={} total_ms={} stages={}",
            self.turn_id,
            outcome,
            total_ms,
            stages,
        )
