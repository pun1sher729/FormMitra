"""The fixed spoken lines that are pre-rendered into the audio cache."""

from __future__ import annotations

from .domain import FIELDS
from .filler_clips import CLIPS
from .replies import REPLIES
from .replies import field_prompt
from .voice import split_for_tts

# Silence lines are spoken whole by `_silence_speak`. `silence.nudge.unfilled`
# names the pending field, so it is always spoken live.
WHOLE_REPLY_KEYS = (
    "silence.nudge.filled",
    "silence.disconnect.filled",
    "silence.disconnect.unfilled",
)
# Completion lines go through `_queue_answer`, so they are spoken as the
# phrases `split_for_tts` makes. `session.ended.user` is only shown in the
# UI, never spoken, so it is not rendered.
PHRASE_REPLY_KEYS = ("complete.ready", "complete.goodbye")
FIXED_REPLY_KEYS = WHOLE_REPLY_KEYS + PHRASE_REPLY_KEYS
_REPLY_LANGS = {"en": "en", "hinglish": "hi"}


def fixed_lines() -> list[tuple[str, str]]:
    """Lists every `(text, lang)` to pre-render.

    Covers the filler clips, the silence lines (whole) and the completion
    lines (as the phrases the answer path speaks), each in English and
    Hinglish. Only the form each line is played in is rendered.

    Returns:
        Unique `(text, lang)` pairs where `lang` is "en" or "hi".
    """
    lines: dict[tuple[str, str], None] = {}
    for clip in CLIPS:
        lines[(clip.text, clip.lang)] = None
    for reply_lang, lang in _REPLY_LANGS.items():
        for key in WHOLE_REPLY_KEYS:
            text = REPLIES[key].get(reply_lang)
            if text:
                lines[(text, lang)] = None
        for key in PHRASE_REPLY_KEYS:
            text = REPLIES[key].get(reply_lang)
            for phrase in split_for_tts(text or ""):
                lines[(phrase, lang)] = None
        # Field questions: a fast-path reply ends with the next field's
        # fixed prompt, spoken as its own phrases.
        style = "english" if reply_lang == "en" else "hinglish"
        for field in FIELDS:
            if field.manual_only:
                continue
            for phrase in split_for_tts(field_prompt(field.field_id, style)):
                lines[(phrase, lang)] = None
    return list(lines)
