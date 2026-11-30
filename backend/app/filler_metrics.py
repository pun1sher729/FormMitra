"""Per-turn filler telemetry for activity mode. Timings and clip IDs only.

Audio is attributed to filler or answer speech by order: each TTSSpeakFrame
released downstream yields exactly one TTSStartedFrame, and audio contexts play
strictly in order (verified in Phase 3). TTS produces audio faster than real
time, so a playout timeline estimates what is audible when the user barges in.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

LATE_FILLER_S = 0.3


@dataclass
class TurnFillerMetrics:
    turn_id: str
    final_at: float
    lang: str | None = None
    op: str = "generic"
    rag_started_at: float | None = None
    filler_released_at: list[float] = field(default_factory=list)
    clip_ids: list[str] = field(default_factory=list)
    first_filler_audio_at: float | None = None
    answer_ready_at: float | None = None
    answer_released_at: float | None = None
    answer_behind_filler: bool = False
    first_answer_audio_at: float | None = None
    stop_reason: str | None = None
    barge_in_during_filler: bool = False
    emitted: bool = False

    def _ms(self, at: float | None, since: float | None = None) -> int | None:
        base = self.final_at if since is None else since
        return None if at is None or base is None else round((at - base) * 1000)

    def snapshot(self) -> dict[str, Any]:
        late = self.answer_ready_at is not None and any(
            0 <= self.answer_ready_at - released < LATE_FILLER_S
            for released in self.filler_released_at
        )
        return {
            "type": "filler_metrics",
            "turn_id": self.turn_id,
            "mode": "activity",
            "op": self.op,
            "lang": self.lang,
            "filler_count": len(self.filler_released_at),
            "filler_fire_ms": [self._ms(at) for at in self.filler_released_at],
            "clip_ids": list(self.clip_ids),
            "first_filler_audio_ms": self._ms(self.first_filler_audio_at),
            "rag_start_to_first_filler_audio_ms": self._ms(
                self.first_filler_audio_at, self.rag_started_at
            ),
            "answer_ready_ms": self._ms(self.answer_ready_at),
            "first_answer_audio_ms": self._ms(self.first_answer_audio_at),
            "answer_behind_filler": self.answer_behind_filler,
            "answer_wait_ms": self._ms(
                self.first_answer_audio_at, self.answer_released_at
            ),
            "late_filler": late,
            "stop_reason": self.stop_reason,
            "barge_in_during_filler": self.barge_in_during_filler,
        }


@dataclass(slots=True)
class _Segment:
    kind: str
    turn_id: str
    start: float
    end: float


class FillerTelemetry:
    """Shared by the conversation processor and the post-TTS latency processor."""

    def __init__(self, max_turns: int = 16) -> None:
        self._turns: dict[str, TurnFillerMetrics] = {}
        self._max_turns = max_turns
        self._released: deque[tuple[str, str]] = deque()
        self._contexts: dict[str, tuple[str, str]] = {}
        self._segments: deque[_Segment] = deque(maxlen=32)
        self._playout_end = 0.0

    def turn(self, turn_id: str) -> TurnFillerMetrics | None:
        return self._turns.get(turn_id)

    def start_turn(self, turn_id: str, now: float, lang: str | None) -> None:
        self._turns[turn_id] = TurnFillerMetrics(turn_id, now, lang)
        while len(self._turns) > self._max_turns:
            self._turns.pop(next(iter(self._turns)))

    def rag_started(self, turn_id: str, now: float) -> None:
        if (metrics := self.turn(turn_id)) and metrics.rag_started_at is None:
            metrics.op = "rag"
            metrics.rag_started_at = now

    def released(
        self, kind: str, turn_id: str, now: float, clip_id: str | None = None
    ) -> None:
        self._released.append((kind, turn_id))
        metrics = self.turn(turn_id)
        if metrics is None:
            return
        if kind == "filler":
            metrics.filler_released_at.append(now)
            if clip_id:
                metrics.clip_ids.append(clip_id)
        elif metrics.answer_released_at is None:
            metrics.answer_released_at = now
            metrics.answer_behind_filler = any(
                queued_kind == "filler" for queued_kind, _ in list(self._released)[:-1]
            ) or self._audible_kind(now) == "filler"

    def answer_ready(self, turn_id: str, now: float, reason: str | None) -> None:
        if metrics := self.turn(turn_id):
            metrics.answer_ready_at = now
            metrics.stop_reason = metrics.stop_reason or reason

    def tts_started(self, context_id: str) -> None:
        if self._released:
            self._contexts[context_id] = self._released.popleft()

    def audio(
        self, context_id: str, seconds: float, now: float
    ) -> dict[str, Any] | None:
        """Record an audio chunk; returns final metrics on a turn's first answer audio."""
        owner = self._contexts.get(context_id)
        if owner is None:
            return None
        kind, turn_id = owner
        start = max(now, self._playout_end)
        last = self._segments[-1] if self._segments else None
        if last and (last.kind, last.turn_id) == owner and last.end >= start - 1e-3:
            last.end = start + seconds
        else:
            self._segments.append(_Segment(kind, turn_id, start, start + seconds))
        self._playout_end = start + seconds
        metrics = self.turn(turn_id)
        if metrics is None:
            return None
        if kind == "filler" and metrics.first_filler_audio_at is None:
            metrics.first_filler_audio_at = now
        if kind == "answer" and metrics.first_answer_audio_at is None:
            metrics.first_answer_audio_at = now
            return self.finish(turn_id)
        return None

    def _audible_kind(self, now: float) -> str | None:
        for segment in reversed(self._segments):
            if segment.start <= now < segment.end:
                return segment.kind
        return None

    def barge_in(self, now: float) -> str | None:
        """Attribute a barge-in to whatever is audible, then drop queued speech."""
        audible = next(
            (s for s in reversed(self._segments) if s.start <= now < s.end), None
        )
        if audible and audible.kind == "filler":
            if metrics := self.turn(audible.turn_id):
                metrics.barge_in_during_filler = True
            logger.info("barge_in_during_filler turn_id={}", audible.turn_id)
        self._released.clear()
        self._contexts.clear()
        self._segments.clear()
        self._playout_end = 0.0
        return audible.kind if audible else None

    def finish(self, turn_id: str, reason: str | None = None) -> dict[str, Any] | None:
        """Snapshot a turn once; later calls return None."""
        metrics = self.turn(turn_id)
        if metrics is None or metrics.emitted:
            return None
        metrics.emitted = True
        metrics.stop_reason = metrics.stop_reason or reason
        snapshot = metrics.snapshot()
        logger.bind(filler_metrics=True, **snapshot).info(
            "filler_metrics {}", snapshot
        )
        return snapshot
