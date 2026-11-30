"""Per-turn language policy. Owned by stream 04.

The reply follows the language the user spoke on each turn. `on_final` only
*decides*; it never changes state, because it runs before the turn gate and
so also sees ignored or background speech (CONTRACTS section 6). The decision
becomes the session language when the turn is accepted: `apply_tts_language`
commits it to the policy, and the engine persists it with `persist`.
"""

from __future__ import annotations

import re
from typing import Any

from pipecat.frames.frames import TTSUpdateSettingsFrame
from pipecat.services.sarvam.tts import SarvamTTSService

from . import voice_hooks
from .database import connect
from .filler_clips import DEVANAGARI, looks_hinglish
from .voice_hooks import TurnLanguage

ENGLISH = "english"
HINGLISH = "hinglish"
DEVANAGARI_STYLE = "hindi_devanagari"
STYLES = (ENGLISH, HINGLISH, DEVANAGARI_STYLE)

_RESPONSE = {ENGLISH: "en-IN", HINGLISH: "hi-IN", DEVANAGARI_STYLE: "hi-IN"}
_TTS = {ENGLISH: "en-IN", HINGLISH: "hi-IN", DEVANAGARI_STYLE: "hi-IN"}

_ASK = r"(?:\w+\s+)?(?:samjha\w*|bol\w*|bata\w*|baat\w*|jawab|kaho|karo)"
_HINDI_REQUEST = re.compile(
    r"\bhindi\s+(?:mein|me|main)\s+" + _ASK
    + r"|\b(?:speak|reply|respond|talk|answer|continue|explain)\s+"
    r"(?:to me\s+)?in\s+hindi\b"
    r"|\bhindi\s+(?:please|plz)\b"
    r"|\bplease\s+(?:speak\s+)?hindi\b"
    r"|\u0939\u093f\u0902\u0926\u0940\s*\u092e\u0947\u0902"
    r"|\u0939\u093f\u0928\u094d\u0926\u0940\s*\u092e\u0947\u0902",
    re.IGNORECASE,
)
_ENGLISH_REQUEST = re.compile(
    r"\b(?:speak|reply|respond|talk|answer|continue|explain)\s+"
    r"(?:to me\s+)?in\s+english\b"
    r"|\benglish\s+(?:please|plz)\b"
    r"|\bplease\s+(?:speak\s+)?english\b"
    r"|\benglish\s+(?:mein|me|main)\s+" + _ASK,
    re.IGNORECASE,
)
_WORD = re.compile(r"[A-Za-z]+")
# A turn this short ("yes", "okay", a bare name) carries no language signal
# unless the STT says Hindi or a Hinglish marker is present.
_MIN_WORDS = 3
# Words that say nothing about the language: agreement ("yeah, go ahead")
# and the stock phrases the bot itself asks for ("yes, start my draft").
_NEUTRAL_WORDS = frozenset(
    {
        "yes", "yeah", "yep", "yup", "ok", "okay", "sure", "go", "ahead",
        "correct", "right", "fine", "start", "my", "draft", "generate",
    }
)


def _content_words(text: str) -> int:
    """Counts the Latin-script words that can signal a language."""
    return sum(
        1 for word in _WORD.findall(text)
        if word.casefold() not in _NEUTRAL_WORDS
    )


def turn_language_for(style: str, source: str) -> TurnLanguage:
    """Builds the TurnLanguage for a style.

    Args:
        style: "english", "hinglish" or "hindi_devanagari".
        source: Why this style was chosen.

    Returns:
        The decision with the response and TTS languages filled in.

    Raises:
        KeyError: `style` is unknown.
    """
    return TurnLanguage(_RESPONSE[style], style, _TTS[style], source)


def style_from_response(response_language: str) -> str:
    """Maps a stored `response_language` to a reply style."""
    return HINGLISH if str(response_language).startswith("hi") else ENGLISH


def explicit_request(text: str) -> str | None:
    """Finds an explicit language request in the text.

    Args:
        text: A final transcript or typed message.

    Returns:
        The requested style, or None. When both languages are requested the
        later request wins.
    """
    hindi = [m.start() for m in _HINDI_REQUEST.finditer(text)]
    english = [m.start() for m in _ENGLISH_REQUEST.finditer(text)]
    if not hindi and not english:
        return None
    if english and (not hindi or english[-1] > hindi[-1]):
        return ENGLISH
    return DEVANAGARI_STYLE if DEVANAGARI.search(text) else HINGLISH


def detect(text: str, stt_language: Any) -> tuple[str, str] | None:
    """Detects the language signal in one turn.

    Order: explicit request, STT language code, script, Hinglish markers.

    Args:
        text: A final transcript or typed message.
        stt_language: The STT language code (or enum), if any.

    Returns:
        `(style, source)`, or None when the turn carries no signal.
    """
    if (style := explicit_request(text)) is not None:
        return style, "explicit"
    has_script = bool(DEVANAGARI.search(text))
    code = str(getattr(stt_language, "value", stt_language) or "").casefold()
    base = code.split("-", 1)[0]
    words = _content_words(text)
    if base == "hi" and (has_script or looks_hinglish(text) or words >= 3):
        return (DEVANAGARI_STYLE if has_script else HINGLISH), "stt"
    if has_script:
        return DEVANAGARI_STYLE, "script"
    if looks_hinglish(text):
        return HINGLISH, "markers"
    if words >= _MIN_WORDS:
        return ENGLISH, "stt" if base == "en" else "text"
    return None


class TurnLanguagePolicy:
    """Chooses the reply and TTS language for each turn."""

    def __init__(
        self,
        follow_turn: bool = True,
        session_id: str | None = None,
    ) -> None:
        """Creates the policy.

        Args:
            follow_turn: When False, only an explicit request (or the first
                detected turn) changes the language.
            session_id: Session whose stored language seeds the policy, so a
                reconnect keeps the preference.
        """
        self._follow_turn = follow_turn
        style, locked = ENGLISH, False
        if session_id is not None:
            style, locked = _stored_language(session_id)
        self._current = turn_language_for(style, "sticky")
        self._locked = locked
        self._established = locked

    def on_final(self, text: str, stt_language: Any) -> TurnLanguage:
        """Decides the language for a final transcript.

        Does not change any state: the turn may still be ignored.
        """
        detected = detect(text, stt_language)
        previous = self._current.style
        if detected is not None and detected[1] == "explicit":
            return turn_language_for(*detected)
        sticky = turn_language_for(previous, "sticky")
        if detected is None or self._locked:
            return sticky
        if self._follow_turn or not self._established:
            return turn_language_for(*detected)
        return sticky

    def commit(self, language: TurnLanguage) -> None:
        """Makes an accepted turn's decision the session language."""
        # This can run ahead of a turn that then fails. The DB is only
        # written by `persist` on success, and the next successful turn
        # writes the policy's style, so the two self-heal.
        self._current = language
        self._established = True
        if language.source == "explicit":
            self._locked = True

    def current(self) -> TurnLanguage:
        """Returns the language of the last accepted turn."""
        return self._current


def stored_style(row: Any) -> str:
    """Returns the reply style stored on a session row."""
    style = row["response_style"]
    if style in STYLES and (
        style != ENGLISH or row["response_language"] == "en-IN"
    ):
        return style
    return style_from_response(row["response_language"])


def _stored_language(session_id: str) -> tuple[str, bool]:
    with connect() as db:
        row = db.execute(
            "SELECT response_language, response_style, language_locked "
            "FROM sessions WHERE id=?",
            (session_id,),
        ).fetchone()
    if row is None:
        return ENGLISH, False
    return stored_style(row), bool(row["language_locked"])


def build(
    settings: Any, session_id: str | None = None
) -> voice_hooks.LanguagePolicy:
    """Builds the language policy.

    Args:
        settings: Application settings.
        session_id: The session the policy serves, if known.

    Returns:
        The per-turn policy.
    """
    return TurnLanguagePolicy(
        follow_turn=bool(getattr(settings, "language_follow_turn", True)),
        session_id=session_id,
    )


def detect_text(
    session_id: str, text: str, follow_turn: bool = True
) -> TurnLanguage:
    """Runs the policy on a typed message, using the stored session state.

    Args:
        session_id: The session.
        text: The message.
        follow_turn: Value of LANGUAGE_FOLLOW_TURN.

    Returns:
        The language decision for the message.
    """
    return TurnLanguagePolicy(follow_turn, session_id).on_final(text, None)


def persist(
    session_id: str, turn_id: str, language: TurnLanguage
) -> list[dict[str, Any]]:
    """Stores an accepted turn's language on the session.

    Only an "explicit" request sets the lock; a "client" choice does not.

    Args:
        session_id: The session.
        turn_id: The turn that carried the language.
        language: The turn's decision.

    Returns:
        A `language_changed` UI event when the style changed or the lock
        newly turned on; empty otherwise, and for an unknown session.
    """
    with connect() as db:
        row = db.execute(
            "SELECT response_language, response_style, language_locked "
            "FROM sessions WHERE id=?",
            (session_id,),
        ).fetchone()
        if row is None:
            return []
        previous = stored_style(row)
        was_locked = bool(row["language_locked"])
        if language.source == "client" and was_locked:
            return []
        locked = was_locked or language.source == "explicit"
        db.execute(
            "UPDATE sessions SET response_language=?, response_style=?, "
            "language_locked=? WHERE id=?",
            (language.response, language.style, int(locked), session_id),
        )
    if language.style == previous and locked == was_locked:
        return []
    return [
        {
            "type": "language_changed",
            "turn_id": turn_id,
            "response": language.response,
            "style": language.style,
            "tts": language.tts,
            "source": language.source,
            "locked": locked,
        }
    ]


async def apply_tts_language(processor: Any, lang: TurnLanguage) -> None:
    """Commits the turn's language and switches TTS when it changed.

    Called once per accepted turn, before the turn's first speech frame. The
    last language sent is tracked on the processor because Pipecat does not
    expose it; a new processor (a reconnect) always sends the first turn.

    Args:
        processor: The conversation processor.
        lang: The turn's language decision.
    """
    commit = getattr(getattr(processor, "_language", None), "commit", None)
    if commit is not None:
        commit(lang)
    if getattr(processor, "_tts_language_sent", None) == lang.tts:
        return
    await processor.queue_frame(
        TTSUpdateSettingsFrame(
            delta=SarvamTTSService.Settings(language=lang.tts)
        )
    )
    processor._tts_language_sent = lang.tts
