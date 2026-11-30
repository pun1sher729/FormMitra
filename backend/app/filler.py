from __future__ import annotations

import asyncio
import itertools
import math
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass
from typing import Any, Literal

from .activity import Activity, ActivityPhase, Op
from .filler_clips import Step, Subject, subject_for_op

# "off" behaves like "legacy" but never speaks a filler.
FILLER_MODES = ("legacy", "activity", "off")

SpeechKind = Literal["filler", "answer", "silence_nudge", "silence_disconnect"]
SpeakFn = Callable[[str, int, Op], Awaitable[None]]
# (step, subject, from_subject) -> line text, or None if no fresh line is left.
PickFn = Callable[[Step, Subject, Subject], str | None]
SleepFn = Callable[[float], Awaitable[Any]]
SpawnFn = Callable[[Coroutine[Any, Any, None]], "asyncio.Future[None]"]


class SpeechState:
    """Playback state from the output transport's bot speaking frames.

    TTSStoppedFrame marks the end of synthesis, not playback, so idle is driven
    by BotStartedSpeakingFrame / BotStoppedSpeakingFrame. Speech released to
    TTS is
    "pending" until playback starts; pending expires after `pending_timeout_s`
    so a TTS failure cannot block later fillers forever.
    """

    def __init__(self, pending_timeout_s: float = 2.0) -> None:
        self.speaking = False
        self.last_kind: SpeechKind | None = None
        self._pending_timeout_s = pending_timeout_s
        self._pending_until: float | None = None
        self._idle = asyncio.Event()
        self._idle.set()

    def mark_released(self, kind: SpeechKind) -> None:
        self.last_kind = kind
        if not self.speaking:
            self._pending_until = (
                asyncio.get_running_loop().time() + self._pending_timeout_s
            )
            self._idle.clear()

    def on_bot_started(self) -> None:
        self.speaking = True
        self._pending_until = None
        self._idle.clear()

    def on_bot_stopped(self) -> None:
        self.speaking = False
        self._pending_until = None
        self._idle.set()

    @property
    def idle(self) -> bool:
        return self._idle.is_set()

    async def wait_idle(self) -> None:
        loop = asyncio.get_running_loop()
        while not self._idle.is_set():
            if self.speaking or self._pending_until is None:
                await self._idle.wait()
                continue
            remaining = self._pending_until - loop.time()
            if remaining <= 0:
                self._pending_until = None
                self._idle.set()
                return
            try:
                await asyncio.wait_for(self._idle.wait(), remaining)
            except TimeoutError:
                continue


@dataclass(frozen=True, slots=True)
class QueuedSpeech:
    kind: SpeechKind
    generation: int
    text: str
    payload: dict[str, Any] | None = None
    turn_id: str | None = None
    lang: str | None = None


class SpeechQueue:
    """Speech queued by the voice layer but not yet released downstream to TTS.

    Pipecat cannot recall a frame once TTS has it, so this boundary is the last
    point where unstarted fillers and stale-generation speech can be dropped.
    Dropping removes the entry; `mark_started` then returns None for its key.
    """

    def __init__(self) -> None:
        self._items: dict[int, QueuedSpeech] = {}
        self._keys = itertools.count()

    def _add(self, item: QueuedSpeech) -> int:
        key = next(self._keys)
        self._items[key] = item
        return key

    def queue_filler(
        self,
        generation: int,
        text: str,
        payload: dict[str, Any] | None = None,
        turn_id: str | None = None,
        lang: str | None = None,
    ) -> int:
        return self._add(
            QueuedSpeech("filler", generation, text, payload, turn_id, lang)
        )

    def queue_answer(
        self,
        generation: int,
        phrases: list[str],
        turn_id: str | None = None,
        lang: str | None = None,
    ) -> list[int]:
        return [
            self._add(
                QueuedSpeech(
                    "answer", generation, text, turn_id=turn_id, lang=lang
                )
            )
            for text in phrases
        ]

    def queue_silence(
        self,
        kind: Literal["silence_nudge", "silence_disconnect"],
        generation: int,
        text: str,
        lang: str | None = None,
    ) -> int:
        """Queues one silence line (05) and returns its release key."""
        return self._add(QueuedSpeech(kind, generation, text, lang=lang))

    @property
    def empty(self) -> bool:
        """True when no speech is waiting to be released to TTS."""
        return not self._items

    def mark_started(self, key: int) -> QueuedSpeech | None:
        """Release an item to TTS.

        None means it was dropped and must not be spoken.
        """
        return self._items.pop(key, None)

    def cancel_unstarted(
        self, generation: int, kind: SpeechKind = "filler"
    ) -> int:
        return self._drop(
            lambda item: item.generation == generation and item.kind == kind
        )

    def cancel_generation(self, generation: int) -> int:
        """Drop everything queued for generations older than `generation`."""
        return self._drop(lambda item: item.generation < generation)

    def _drop(self, predicate: Callable[[QueuedSpeech], bool]) -> int:
        keys = [key for key, item in self._items.items() if predicate(item)]
        for key in keys:
            del self._items[key]
        return len(keys)


@dataclass(frozen=True, slots=True)
class FillerPolicy:
    """Fixed filler times (seconds after the accepted final) and turn cap."""

    schedule_s: tuple[float, ...] = (3.0, 6.0, 9.0)
    max_fillers: int = 5
    transition_gap_s: float = 2.0

    def __post_init__(self) -> None:
        if self.max_fillers < 0:
            raise ValueError("VOICE_FILLER_MAX must be non-negative")
        if self.transition_gap_s < 0:
            raise ValueError("transition_gap_s must be non-negative")
        schedule = self.schedule_s
        if (
            not schedule
            or not all(math.isfinite(s) and s > 0 for s in schedule)
            or any(b <= a for a, b in zip(schedule, schedule[1:]))
        ):
            raise ValueError(
                "VOICE_FILLER_SCHEDULE_S needs at least one slot, all finite "
                f"and positive, strictly increasing; got {schedule!r}"
            )

    @classmethod
    def from_settings(cls, settings: Any) -> FillerPolicy:
        """Builds the policy from `VOICE_FILLER_*` settings.

        Args:
            settings: Object with `voice_filler_schedule_s` (comma-separated
                seconds) and `voice_filler_max`.

        Returns:
            The validated policy.

        Raises:
            ValueError: If the schedule is empty, not numeric, not finite and
                positive, or not strictly increasing.
        """
        raw = settings.voice_filler_schedule_s.strip()
        try:
            schedule = tuple(
                float(part) for part in raw.split(",") if part.strip()
            )
        except ValueError:
            raise ValueError(
                f"VOICE_FILLER_SCHEDULE_S must be comma-separated numbers; "
                f"got {raw!r}"
            ) from None
        return cls(schedule_s=schedule, max_fillers=settings.voice_filler_max)


class FillerController:
    """Schedules the fixed-time fillers for one turn.

    All methods run on the event loop. Slots are skipped, never delayed, once
    the answer is ready (the controller is stopped). A filler is never queued
    while another plays: `wait_idle` runs before every line.
    """

    def __init__(
        self,
        *,
        turn_id: str,
        policy: FillerPolicy,
        is_current: Callable[[], bool],
        speak: SpeakFn,
        pick: PickFn,
        wait_idle: Callable[[], Awaitable[None]] | None = None,
        clock: Callable[[], float] | None = None,
        sleep: SleepFn | None = None,
    ) -> None:
        self.turn_id = turn_id
        self.policy = policy
        self.op = Op.GENERIC
        self.subject: Subject = None
        self.named_subject: Subject = None
        self.phase: ActivityPhase | None = None
        self.spoken: list[str] = []
        self.stop_reason: str | None = None
        self._is_current = is_current
        self._speak = speak
        self._pick = pick
        self._wait_idle = wait_idle
        self._clock = clock
        self._sleep = sleep or asyncio.sleep
        self._rearm = asyncio.Event()
        self._started_at = 0.0
        self._next_slot = 0
        self._finished_at: float | None = None
        self._unfinished = False
        self._task: asyncio.Future[None] | None = None

    def _now(self) -> float:
        return (self._clock or asyncio.get_running_loop().time)()

    def start(self, spawn: SpawnFn | None = None) -> None:
        self._started_at = self._now()
        self._task = (spawn or asyncio.ensure_future)(self._run())

    def on_activity(self, activity: Activity) -> None:
        """Tracks the running tool's subject; every change is recorded.

        Args:
            activity: A tool activity. Other turns' activity and activity
                after the controller stopped are ignored; `Op.GENERIC` never
                resets the subject.
        """
        if self.stop_reason is not None or activity.turn_id != self.turn_id:
            return
        self.phase = activity.phase
        subject = subject_for_op(activity.op)
        if subject is not None and subject != self.subject:
            self.subject = subject
            self.op = activity.op
            self._rearm.set()

    def answer_ready(self) -> None:
        self._stop("answer_ready")

    def cancel(self, reason: str) -> None:
        self._stop(reason)

    def _stop(self, reason: str) -> None:
        if self.stop_reason is None:
            self.stop_reason = reason
        if self._task is not None and not self._task.done():
            self._task.cancel()

    def _blocked(self) -> bool:
        return self.stop_reason is not None or not self._is_current()

    def _changed(self) -> bool:
        """True when the running subject differs from the last one named."""
        return (
            self.subject is not None
            and self.named_subject is not None
            and self.subject != self.named_subject
        )

    def _slot_step(self, slot: int) -> Step:
        if slot == 0:
            return "ack"
        if slot == 1:
            return "doing"
        if self._changed():
            return "transition"
        if self.named_subject is None and self.subject is not None:
            # A tool started after the generic slot 2 line: name it first.
            return "doing"
        return "still"

    def _due_slot(self, now: float) -> int | None:
        """Latest slot that is due.

        Only the latest overdue slot is spoken (for example after a long
        playback); earlier overdue slots are skipped, not queued.
        """
        schedule = self.policy.schedule_s
        due = None
        for slot in range(self._next_slot, len(schedule)):
            if now - self._started_at >= schedule[slot]:
                due = slot
        return due

    def _decide(self, now: float) -> tuple[int | None, Step | None]:
        """Returns (slot, step) for a filler due now, or (None, None)."""
        slot = self._due_slot(now)
        if slot is not None:
            return slot, self._slot_step(slot)
        if (
            self._next_slot >= len(self.policy.schedule_s)
            and self._changed()
            and (
                self._finished_at is None
                or now - self._finished_at >= self.policy.transition_gap_s
            )
        ):
            return None, "transition"
        return None, None

    def _next_wake(self, now: float) -> float | None:
        """Seconds until something may become due; None waits for activity."""
        schedule = self.policy.schedule_s
        if self._next_slot < len(schedule):
            return max(0.0, self._started_at + schedule[self._next_slot] - now)
        if self._changed() and self._finished_at is not None:
            gap = self.policy.transition_gap_s
            return max(0.0, self._finished_at + gap - now)
        return None

    async def _settle(self) -> None:
        """Waits for the last filler to finish playing and stamps the time."""
        if self._wait_idle is not None:
            await self._wait_idle()
        if self._unfinished:
            self._finished_at = self._now()
            self._unfinished = False

    async def _nap(self, delay: float | None) -> None:
        """Sleeps up to `delay` seconds, waking early on a subject change."""
        waits = [asyncio.ensure_future(self._rearm.wait())]
        if delay is not None:
            waits.append(asyncio.ensure_future(self._sleep(delay)))
        try:
            await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for wait in waits:
                wait.cancel()

    async def _run(self) -> None:
        try:
            cap = self.policy.max_fillers
            while not self._blocked() and len(self.spoken) < cap:
                if self._unfinished:
                    await self._settle()
                    continue
                self._rearm.clear()
                now = self._now()
                if self._decide(now)[1] is None:
                    await self._nap(self._next_wake(now))
                    continue
                if self._wait_idle is not None:
                    await self._wait_idle()
                    if self._blocked():
                        return
                # Time passed while waiting: take what is due now.
                slot, step = self._decide(self._now())
                if step is None:
                    continue
                if slot is not None:
                    self._next_slot = slot + 1
                await self._say(step)
        except asyncio.CancelledError:
            return

    async def _say(self, step: Step) -> None:
        subject, previous = self.subject, self.named_subject
        text = self._pick(step, subject, previous)
        if self._blocked():
            return
        if step in ("doing", "still", "transition") and subject is not None:
            self.named_subject = subject
        if text is None:
            return
        self.spoken.append(text)
        self._unfinished = True
        # Shielded so the UI event and its TTS frame are queued together.
        await asyncio.shield(self._speak(text, len(self.spoken) - 1, self.op))
