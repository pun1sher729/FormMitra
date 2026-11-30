"""Voice collaborator protocols and their null implementations.

The voice processor calls these at fixed frame points (CONTRACTS section 6).
Each stream replaces the `build(settings)` factory in its own module; the null
implementations here keep today's behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable
from typing import Any, Literal, NamedTuple, Protocol

from . import filler_clips


@dataclass(frozen=True)
class TurnLanguage:
    """Language decision for one turn.

    Attributes:
        response: Language the reply is written in ("en-IN" or "hi-IN").
        style: "english", "hinglish" or "hindi_devanagari".
        tts: Language code passed to TTS for this turn.
        source: "stt", "script", "markers", "text", "explicit", "client"
            or "sticky".
    """

    response: str
    style: str
    tts: str
    source: str


class GateDecision(NamedTuple):
    """Whether a final transcript is accepted as a user turn.

    Attributes:
        accept: True if the utterance should start a turn.
        reason: "ok", "locked", "backchannel", "background" or "noise".
    """

    accept: bool
    reason: str


class LanguagePolicy(Protocol):
    """Chooses the response and TTS language per turn (stream 04)."""

    def on_final(self, text: str, stt_language: Any) -> TurnLanguage:
        """Decides the language for a final transcript."""

    def current(self) -> TurnLanguage:
        """Returns the most recent language decision."""


class TurnGate(Protocol):
    """Decides which user speech may interrupt or start a turn (stream 06)."""

    def allow_interrupt(
        self, *, bot_speaking: bool, processing: bool
    ) -> bool:
        """Returns True if user speech may cancel the current turn."""

    def classify_final(
        self,
        text: str,
        *,
        bot_speaking: bool,
        processing: bool,
        awaiting: str | None,
    ) -> GateDecision:
        """Decides whether a final transcript starts a turn."""

    def on_processing_started(self, turn_id: str) -> None:
        """Notes that a turn began processing."""

    def on_answer_audio_started(self, turn_id: str) -> None:
        """Notes that the first answer speech of a turn was released."""

    def on_turn_ended(self, turn_id: str, reason: str) -> None:
        """Notes that a turn ended without releasing answer speech.

        Called on agent error, cancellation or a superseded turn so that an
        input lock never sticks.
        """

    def set_lock_listener(
        self, listener: Callable[[bool, str, str, int], None] | None
    ) -> None:
        """Registers a callback for lock changes.

        The listener receives `(locked, turn_id, reason, held_ms)`.
        `held_ms` is 0 when the lock starts.
        """


class SilenceWatchdog(Protocol):
    """Prompts and ends sessions after silence (stream 05)."""

    def on_user_activity(self) -> None:
        """Notes that the user started speaking."""

    def on_processing_started(self) -> None:
        """Notes that a turn began processing."""

    def on_bot_idle(self, awaiting: str | None) -> None:
        """Notes that the bot finished speaking and nothing is pending."""

    def interrupt_policy(self) -> Literal["block", "immediate"] | None:
        """Returns how user speech start is treated while the bot speaks.

        "block" while the silence nudge plays (not interruptible),
        "immediate" while the disconnect message plays (any speech start cuts
        it), None otherwise.
        """

    def on_bot_speaking(self) -> None:
        """Notes that the bot started speaking (holds the silence timer)."""

    def on_bot_stopped(self) -> None:
        """Notes that the bot stopped speaking (any stop, armed or not)."""

    def on_turn_ended(self) -> None:
        """Notes that a turn ended without queuing any speech."""

    def on_mute(self, muted: bool) -> None:
        """Notes that the user muted or unmuted the microphone."""

    def on_speech_finished(self) -> None:
        """Notes that a silence line (nudge or disconnect) stopped playing."""

    def on_utterance_rejected(self) -> None:
        """Notes that speech was heard but rejected as a turn."""

    def stop(self) -> None:
        """Stops all timers at pipeline end."""


class NullLanguagePolicy:
    """Today's behaviour: filler-clip language detection, Hindi TTS."""

    def __init__(self) -> None:
        self._current = TurnLanguage("en-IN", "english", "hi-IN", "sticky")

    def on_final(self, text: str, stt_language: Any) -> TurnLanguage:
        """Decides the language for a final transcript."""
        if filler_clips.turn_language(stt_language, text) == "hi":
            self._current = TurnLanguage("hi-IN", "hinglish", "hi-IN", "stt")
        else:
            self._current = TurnLanguage("en-IN", "english", "hi-IN", "stt")
        return self._current

    def current(self) -> TurnLanguage:
        """Returns the most recent language decision."""
        return self._current


class NullTurnGate:
    """Always allows interrupts and accepts every final transcript."""

    def allow_interrupt(
        self, *, bot_speaking: bool, processing: bool
    ) -> bool:
        """Returns True."""
        return True

    def classify_final(
        self,
        text: str,
        *,
        bot_speaking: bool,
        processing: bool,
        awaiting: str | None,
    ) -> GateDecision:
        """Accepts every utterance."""
        return GateDecision(True, "ok")

    def on_processing_started(self, turn_id: str) -> None:
        """Does nothing."""

    def on_answer_audio_started(self, turn_id: str) -> None:
        """Does nothing."""

    def on_turn_ended(self, turn_id: str, reason: str) -> None:
        """Does nothing."""

    def set_lock_listener(
        self, listener: Callable[[bool, str, str, int], None] | None
    ) -> None:
        """Does nothing."""


class NullSilenceWatchdog:
    """Does nothing."""

    def on_user_activity(self) -> None:
        """Does nothing."""

    def on_processing_started(self) -> None:
        """Does nothing."""

    def on_bot_idle(self, awaiting: str | None) -> None:
        """Does nothing."""

    def interrupt_policy(self) -> Literal["block", "immediate"] | None:
        """Returns None: the normal turn rules apply."""
        return None

    def on_bot_speaking(self) -> None:
        """Does nothing."""

    def on_bot_stopped(self) -> None:
        """Does nothing."""

    def on_turn_ended(self) -> None:
        """Does nothing."""

    def on_mute(self, muted: bool) -> None:
        """Does nothing."""

    def on_speech_finished(self) -> None:
        """Does nothing."""

    def on_utterance_rejected(self) -> None:
        """Does nothing."""

    def stop(self) -> None:
        """Does nothing."""
