"""Silence watchdog, session ending and completion. Owned by stream 05."""

from __future__ import annotations

import asyncio
import enum
import time
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from loguru import logger

from . import confirmation, engine, voice_hooks
from .database import add_event, connect, write_transaction
from .domain import FIELD_MAP
from .replies import reply
from .validators import next_field

FormStatus = Literal["filled", "unfilled"]

# Extra wait after a nudge that was still playing at the disconnect deadline,
# so the user always has a moment to answer it.
NUDGE_GRACE_S = 2.0
# Longest we wait for a line to finish playing before carrying on (a TTS
# failure must not stall the call).
PLAYBACK_CAP_S = 10.0


class State(str, enum.Enum):
    """Silence watchdog states (see 05 backend spec, section 1)."""

    DISARMED = "disarmed"
    ARMED = "armed"
    NUDGING = "nudging"
    NUDGED = "nudged"
    DISCONNECTING = "disconnecting"
    ENDED = "ended"


SpeakFn = Callable[[str, str], Awaitable[None] | None]
EndFn = Callable[[str], Awaitable[None] | None]
EmitFn = Callable[[dict[str, Any]], Awaitable[None] | None]


async def _maybe_await(value: Awaitable[None] | None) -> None:
    """Awaits `value` if a callback returned an awaitable."""
    if value is not None:
        await value


def _reply_lang(language: voice_hooks.TurnLanguage) -> str:
    """Maps a turn language to the reply-table language code."""
    return confirmation.lang_for(language.style)


def form_status_for(session_id: str) -> FormStatus:
    """Tells whether the form is ready for the draft to be generated.

    Args:
        session_id: The draft session.

    Returns:
        "filled" when every required field is confirmed or the session is
        waiting for export approval, otherwise "unfilled".
    """
    with connect() as db:
        session = engine.session_row(db, session_id)
        values = engine.committed_values(db, session_id)
    if session["awaiting"] == "export_approval":
        return "filled"
    done = next_field(values, include_optional=False) is None
    return "filled" if done else "unfilled"


def pending_field_label(session_id: str) -> str | None:
    """Returns the short label of the next required field, if any."""
    with connect() as db:
        values = engine.committed_values(db, session_id)
    field_id = next_field(values, include_optional=False)
    return FIELD_MAP[field_id].label if field_id else None


class TimedSilenceWatchdog:
    """One non-interruptible nudge, then an interruptible disconnect.

    Both deadlines are measured from `t=0`, the moment the bot's last answer
    finished playing. The watchdog uses its own injected clock, never the
    pipeline's idle frames. Side effects happen in `poll()`, which the
    background task calls whenever something may be due; tests call it
    directly with a fake clock.

    The voice layer reports playback with `on_speech_finished()` when a line
    it queued through `speak` has finished (or was cut).
    """

    def __init__(
        self,
        speak: SpeakFn,
        end: EndFn,
        current_language: Callable[[], voice_hooks.TurnLanguage],
        form_status: Callable[[], FormStatus],
        clock: Callable[[], float] = time.monotonic,
        *,
        nudge_s: float = 6.0,
        disconnect_s: float = 12.0,
        session_id: str | None = None,
        emit: EmitFn | None = None,
        field_label: Callable[[], str | None] | None = None,
        sleep: Callable[[float], Awaitable[Any]] = asyncio.sleep,
        autorun: bool = True,
    ) -> None:
        """Initializes the watchdog.

        Args:
            speak: `speak(text, kind)` queues speech; kind is
                "silence_nudge" or "silence_disconnect".
            end: `end(reason)` ends the call once speech has finished.
            current_language: Returns the current turn language.
            form_status: Returns "filled" or "unfilled".
            clock: Monotonic time in seconds.
            nudge_s: Seconds from `t=0` to the nudge.
            disconnect_s: Seconds from `t=0` to the disconnect.
            session_id: Session to pause when the disconnect completes. With
                None nothing is written.
            emit: Sends a UI event (`silence_prompt`, `session_ending`).
            field_label: Returns the pending field's short label.
            sleep: Awaitable sleep, injectable for tests.
            autorun: Start the background timer task automatically.

        Raises:
            ValueError: If `0 < nudge_s < disconnect_s` does not hold.
        """
        validate_silence_times(nudge_s, disconnect_s)
        self._speak = speak
        self._end = end
        self._language = current_language
        self._form_status = form_status
        self._clock = clock
        self._nudge_s = nudge_s
        self._disconnect_s = disconnect_s
        self._session_id = session_id
        self._emit = emit
        self._field_label = field_label or _no_label
        self._sleep = sleep
        self._autorun = autorun
        self._state = State.DISARMED
        self._muted = False
        self._interrupted = False
        self._nudge_playing = False
        self._nudged = False
        self._activity_in_nudge = False
        # Quiet means the bot finished its answer and no turn is running, so
        # a rejected utterance may re-arm the timer.
        self._seen_idle = False
        self._bot_busy = False
        self._turn_active = False
        self._t0 = 0.0
        self._nudge_started = 0.0
        self._disconnect_at = 0.0
        self._disconnect_started = 0.0
        self._disconnect_done = False
        self._disconnect_text = ""
        self._wake = asyncio.Event()
        self._task: asyncio.Future[None] | None = None

    @property
    def state(self) -> State:
        """The current state."""
        return self._state

    def on_user_activity(self) -> None:
        """Notes that the user started speaking (or was heard)."""
        self._nudged = False
        if self._state is State.DISCONNECTING:
            self._interrupted = True
            self._disconnect_done = False
            self._state = State.DISARMED
        elif self._state is State.NUDGING:
            self._activity_in_nudge = True
        elif self._state is not State.ENDED:
            self._state = State.DISARMED
        self._wake.set()

    def on_processing_started(self) -> None:
        """Notes that an accepted turn began processing."""
        self._interrupted = False
        self._nudged = False
        self._turn_active = True
        if self._state is State.NUDGING:
            self._activity_in_nudge = True
        elif self._state is not State.ENDED:
            self._disconnect_done = False
            self._state = State.DISARMED
        self._wake.set()

    def on_bot_speaking(self) -> None:
        """Holds the timer while the bot speaks.

        Each phrase of an answer is its own TTS context, so the bot "stops"
        between phrases. Every stop arms the timer; the next start disarms it
        again, so only the stop after the last phrase counts.
        """
        self._bot_busy = True
        if self._state is State.ARMED:
            self._state = State.DISARMED
        self._wake.set()

    def on_bot_stopped(self) -> None:
        """Notes that the bot stopped speaking, whether or not it arms.

        A filler plays and stops while a turn runs; without this the busy
        flag would stay set and a failed turn could never re-arm.
        """
        self._bot_busy = False

    def on_turn_ended(self) -> None:
        """Notes that a turn ended without speech (error, cancel, stale)."""
        self._turn_active = False

    def _quiet(self) -> bool:
        return (
            self._seen_idle
            and not self._bot_busy
            and not self._turn_active
        )

    def on_bot_idle(self, awaiting: str | None) -> None:
        """Arms the watchdog: the bot's last answer just finished playing."""
        self._seen_idle = True
        self._bot_busy = False
        self._turn_active = False
        if (
            self._interrupted
            or self._nudge_playing
            or self._nudged
            or self._state in (State.NUDGING, State.DISCONNECTING, State.ENDED)
        ):
            return
        self._state = State.ARMED
        self._t0 = self._clock()
        self._ensure_task()
        self._wake.set()

    def on_mute(self, muted: bool) -> None:
        """Notes the user's mic mute state.

        Muting does not pause the timer: a muted user is still asked whether
        they are there, and the call still ends after the disconnect time.
        """
        self._muted = muted

    def on_utterance_rejected(self) -> None:
        """Re-arms from a fresh `t=0` after speech that is not a turn.

        Called when 06 rejects speech (noise, backchannel, background) or a
        voice-activity blip produced no transcript. Any such speech disarmed
        the timer through `on_user_activity()`; with the bot idle and no turn
        running, the timer starts again, so a cough or a TV never leaves the
        call without a nudge and disconnect.
        """
        if self._state is State.NUDGING:
            self._activity_in_nudge = False
            return
        self._interrupted = False
        if self._state is State.DISARMED and self._quiet():
            self.on_bot_idle(None)

    def on_speech_finished(self) -> None:
        """Notes that the nudge or disconnect audio stopped playing."""
        self._bot_busy = False
        if self._state is State.NUDGING or self._nudge_playing:
            self._nudge_playing = False
            if self._state is State.NUDGING:
                if self._activity_in_nudge:
                    self._state = State.DISARMED
                else:
                    self._state = State.NUDGED
                    now = self._clock()
                    due = self._t0 + self._disconnect_s
                    self._disconnect_at = (
                        due if now <= due else now + NUDGE_GRACE_S
                    )
        elif self._state is State.DISCONNECTING:
            self._disconnect_done = True
        self._wake.set()

    def interrupt_policy(self) -> Literal["block", "immediate"] | None:
        """Returns how speech start is treated while silence audio plays."""
        if self._nudge_playing:
            return "block"
        if self._state is State.DISCONNECTING:
            return "immediate"
        return None

    def stop(self) -> None:
        """Stops the timer at pipeline end."""
        self._state = State.ENDED
        if self._task is not None and not self._task.done():
            self._task.cancel()
        self._wake.set()

    async def poll(self) -> None:
        """Performs whatever is due at the current clock time."""
        now = self._clock()
        if self._state is State.ARMED:
            if now - self._t0 >= self._nudge_s:
                await self._start_nudge(now)
        elif self._state is State.NUDGING:
            if now - self._nudge_started >= PLAYBACK_CAP_S:
                self.on_speech_finished()
        elif self._state is State.NUDGED:
            if now >= self._disconnect_at:
                await self._start_disconnect(now)
        elif self._state is State.DISCONNECTING:
            if (
                self._disconnect_done
                or now - self._disconnect_started >= PLAYBACK_CAP_S
            ):
                await self._finish_disconnect()

    def _lines(self, which: str) -> tuple[str, FormStatus]:
        status = self._form_status()
        lang = _reply_lang(self._language())
        key = f"silence.{which}.{status}"
        if which == "nudge" and status == "unfilled":
            label = self._field_label() or reply("silence.next_answer", lang)
            return reply(key, lang, field_label=label), status
        return reply(key, lang), status

    async def _start_nudge(self, now: float) -> None:
        text, status = self._lines("nudge")
        self._state = State.NUDGING
        self._nudged = True
        self._nudge_playing = True
        self._nudge_started = now
        self._activity_in_nudge = False
        await _maybe_await(self._speak(text, "silence_nudge"))
        if self._emit is not None:
            await _maybe_await(
                self._emit(
                    {
                        "type": "silence_prompt",
                        "count": 1,
                        "text": text,
                        "form_status": status,
                    }
                )
            )

    async def _start_disconnect(self, now: float) -> None:
        text, _ = self._lines("disconnect")
        self._state = State.DISCONNECTING
        self._disconnect_started = now
        self._disconnect_done = False
        self._disconnect_text = text
        await _maybe_await(self._speak(text, "silence_disconnect"))

    async def _finish_disconnect(self) -> None:
        text = self._disconnect_text
        # Stay DISCONNECTING (interruptible) while the write runs.
        if self._session_id is not None:
            try:
                await asyncio.to_thread(
                    end_session, self._session_id, "silence", text
                )
            except Exception:
                logger.exception("Could not record the silence teardown")
            if self._state is State.ENDED:
                # stop() ran (client left) during the write: the ending is
                # legitimate and the pipeline is gone, so emit nothing.
                return
            if self._state is not State.DISCONNECTING:
                # The user spoke during the write: take the ending back.
                await asyncio.to_thread(undo_ending, self._session_id)
                return
        self._state = State.ENDED
        if self._emit is not None:
            await _maybe_await(
                self._emit(
                    {
                        "type": "session_ending",
                        "reason": "silence",
                        "text": text,
                    }
                )
            )
        await _maybe_await(self._end("silence"))

    def _next_delay(self) -> float | None:
        now = self._clock()
        if self._state is State.ARMED:
            due = self._t0 + self._nudge_s
        elif self._state is State.NUDGING:
            due = self._nudge_started + PLAYBACK_CAP_S
        elif self._state is State.NUDGED:
            due = self._disconnect_at
        elif self._state is State.DISCONNECTING:
            due = self._disconnect_started + PLAYBACK_CAP_S
        else:
            return None
        return max(0.0, due - now)

    def _ensure_task(self) -> None:
        if not self._autorun or (
            self._task is not None and not self._task.done()
        ):
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        self._task = asyncio.ensure_future(self._run())

    async def _run(self) -> None:
        try:
            while self._state is not State.ENDED:
                self._wake.clear()
                await self.poll()
                if self._state is State.ENDED:
                    return
                delay = self._next_delay()
                waits = [asyncio.ensure_future(self._wake.wait())]
                if delay is not None:
                    waits.append(asyncio.ensure_future(self._sleep(delay)))
                try:
                    await asyncio.wait(
                        waits, return_when=asyncio.FIRST_COMPLETED
                    )
                finally:
                    for wait in waits:
                        wait.cancel()
        except asyncio.CancelledError:
            return
        except Exception:
            logger.exception("Silence watchdog stopped")


def validate_silence_times(nudge_s: float, disconnect_s: float) -> None:
    """Checks the silence timings.

    Args:
        nudge_s: `VOICE_SILENCE_NUDGE_S`.
        disconnect_s: `VOICE_SILENCE_DISCONNECT_S`.

    Raises:
        ValueError: If `0 < nudge_s < disconnect_s` does not hold.
    """
    if not 0 < nudge_s < disconnect_s:
        raise ValueError(
            "VOICE_SILENCE_NUDGE_S and VOICE_SILENCE_DISCONNECT_S need "
            f"0 < nudge < disconnect; got {nudge_s!r} and {disconnect_s!r}"
        )


def build(
    settings: Any,
    *,
    speak: SpeakFn | None = None,
    end: EndFn | None = None,
    current_language: Callable[[], voice_hooks.TurnLanguage] | None = None,
    form_status: Callable[[], FormStatus] | None = None,
    session_id: str | None = None,
    emit: EmitFn | None = None,
    field_label: Callable[[], str | None] | None = None,
) -> voice_hooks.SilenceWatchdog:
    """Builds the silence watchdog.

    Args:
        settings: Application settings (`voice_silence_nudge_s`,
            `voice_silence_disconnect_s`).
        speak: Queues silence speech; see `TimedSilenceWatchdog`.
        end: Ends the call.
        current_language: Returns the current turn language.
        form_status: Returns "filled" or "unfilled". Defaults to reading the
            session's saved fields when `session_id` is given.
        session_id: Session the watchdog pauses on disconnect.
        emit: Sends UI events.
        field_label: Returns the pending field's short label.

    Returns:
        A `TimedSilenceWatchdog`, or the no-op watchdog when the voice layer
        gave no `speak` or `end` callable.

    Raises:
        ValueError: If the silence times are not `0 < nudge < disconnect`.
    """
    validate_silence_times(
        settings.voice_silence_nudge_s, settings.voice_silence_disconnect_s
    )
    if speak is None or end is None:
        return voice_hooks.NullSilenceWatchdog()

    def unfilled() -> FormStatus:
        return "unfilled"

    if session_id is not None:
        sid = session_id

        def saved_status() -> FormStatus:
            return form_status_for(sid)

        def saved_label() -> str | None:
            return pending_field_label(sid)

        form_status = form_status or saved_status
        field_label = field_label or saved_label
    form_status = form_status or unfilled
    return TimedSilenceWatchdog(
        speak,
        end,
        current_language or _default_language,
        form_status,
        nudge_s=settings.voice_silence_nudge_s,
        disconnect_s=settings.voice_silence_disconnect_s,
        session_id=session_id,
        emit=emit,
        field_label=field_label,
    )


def _no_label() -> str | None:
    return None


def _default_language() -> voice_hooks.TurnLanguage:
    return voice_hooks.TurnLanguage("en-IN", "english", "hi-IN", "sticky")


def _session_lang(session: Any) -> str:
    hindi = str(session["response_language"]).startswith("hi")
    return "hinglish" if hindi else "en"


def end_session(
    session_id: str, reason: str, text: str | None = None
) -> dict[str, Any]:
    """Pauses the session and records that it ended.

    A completed session keeps its DRAFT_READY mode and "completed" reason.
    Every confirmed field is already saved, so nothing else is written.

    Args:
        session_id: The draft session.
        reason: "silence" or "user_ended".
        text: What the user was told. Defaults to the user-ended line.

    Returns:
        The `session_ending` UI event.

    Raises:
        FormMitraError: If the session does not exist.
    """
    with write_transaction() as db:
        session = engine.session_row(db, session_id)
        if text is None:
            text = reply("session.ended.user", _session_lang(session))
        event = {"type": "session_ending", "reason": reason, "text": text}
        completed = session["completed_at"] is not None
        if reason == "completed" and not completed:
            # An edit cleared the completion since the goodbye was
            # scheduled: the session is live again, so leave it alone.
            return event
        if completed:
            already = db.execute(
                "SELECT 1 FROM events WHERE session_id=? AND "
                "event_type='session_ending' AND event_id > COALESCE("
                "(SELECT MAX(event_id) FROM events WHERE session_id=? AND "
                "event_type='session_completed'), 0)",
                (session_id, session_id),
            ).fetchone()
            if already:
                return event  # Already ended since completion.
        else:
            if session["mode"] == "PAUSED" and (
                session["ended_reason"] == reason
            ):
                return event  # Already ended; no second event.
            engine.set_mode_in(
                db,
                session_id,
                "PAUSED",
                turn_id=f"end-{reason}",
                reason=reason,
            )
            db.execute(
                "UPDATE sessions SET ended_reason=?,"
                "updated_at=CURRENT_TIMESTAMP WHERE id=?",
                (reason, session_id),
            )
        add_event(
            db,
            session_id,
            "session_ending",
            session["revision"],
            {"reason": reason, "text": text},
        )
    return event


def undo_ending(session_id: str) -> None:
    """Takes back a silence ending recorded just before the user spoke.

    Restores the mode the session was paused from, clears the ended reason and
    removes the `session_ending` event.

    Args:
        session_id: The draft session.
    """
    # This races with the user turn that interrupted the ending (which may
    # already have changed the mode). That is intended and benign: set_mode
    # rejects a stale resume, and the clean-up below only touches rows that
    # still carry the silence ending.
    with write_transaction() as db:
        session = engine.session_row(db, session_id)
        if (
            session["mode"] == "PAUSED"
            and session["paused_from_mode"]
            and session["ended_reason"] == "silence"
        ):
            engine.set_mode_in(
                db,
                session_id,
                session["paused_from_mode"],
                turn_id="undo-silence",
                reason="user_returned",
            )
        db.execute(
            "UPDATE sessions SET ended_reason=NULL WHERE id=? "
            "AND ended_reason=?",
            (session_id, "silence"),
        )
        db.execute(
            "DELETE FROM events WHERE event_id=(SELECT MAX(event_id) FROM "
            "events WHERE session_id=? AND event_type=?)",
            (session_id, "session_ending"),
        )


def complete_session(session_id: str, revision: int) -> dict[str, Any]:
    """Marks the draft as ready (never as submitted).

    Args:
        session_id: The draft session.
        revision: The approved revision whose documents were rendered.

    Returns:
        A dict with the localized `reply`, `completed_at`, and the
        `session_completed` UI `event`.

    Raises:
        FormMitraError: If the revision has no approval, or its documents
            are missing or stale.
    """
    with connect() as db:
        session = engine.session_row(db, session_id)
        approval = db.execute(
            "SELECT 1 FROM approvals WHERE session_id=? AND revision=?",
            (session_id, revision),
        ).fetchone()
        documents = db.execute(
            "SELECT 1 FROM documents WHERE session_id=? AND revision=? "
            "AND stale=0",
            (session_id, revision),
        ).fetchone()
        if approval is None or documents is None:
            raise engine.FormMitraError(
                "COMPLETION_NOT_READY",
                reply("draft_not_ready"),
                status_code=409,
            )
        db.execute(
            "UPDATE sessions SET completed_at=CURRENT_TIMESTAMP,"
            "ended_reason='completed',mode='DRAFT_READY',"
            "paused_from_mode=NULL,updated_at=CURRENT_TIMESTAMP "
            "WHERE id=?",
            (session_id,),
        )
        completed_at = db.execute(
            "SELECT completed_at FROM sessions WHERE id=?", (session_id,)
        ).fetchone()["completed_at"]
        event = {
            "type": "session_completed",
            "revision": revision,
            "completed_at": completed_at,
            "pdf_url": f"/api/sessions/{session_id}/draft.pdf",
            "json_url": f"/api/sessions/{session_id}/draft.json",
        }
        add_event(
            db,
            session_id,
            "session_completed",
            revision,
            {k: v for k, v in event.items() if k != "type"},
        )
    return {
        "reply": reply("complete.ready", _session_lang(session)),
        "completed_at": completed_at,
        "event": event,
    }
