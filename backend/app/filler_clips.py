"""Approved filler clips and per-turn language selection.

Wording describes activity, never outcome. Hindi clips are romanized Hinglish,
matching the rest of the app's spoken copy, and use the plural "hum ... rahe
hain" so the verbs do not depend on the voice's gender. A native speaker should
review the Hindi set before rollout.

Numbers are spelled out ("Form six"): the `hi-IN` voice reads "6" as the Hindi
numeral.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .activity import Op
from .config import settings

Lang = Literal["en", "hi"]
Step = Literal["ack", "doing", "still", "transition"]
# What a tool call is about. None means no tool has started yet.
Subject = Literal["policy_docs", "form_record"] | None

HINGLISH_MARKERS = (
    "kya",
    "mujhe",
    "mera",
    "meri",
    "mere",
    "batao",
    "nahi",
    "nahin",
    "haan",
    "haanji",
    "badlo",
    "ruko",
    "kaise",
    "kaun",
    "chahiye",
    "hai",
    "hain",
    "karna",
    "kar",
    "karo",
    "ke",
    "ki",
    "ka",
    "ko",
    "liye",
    "pehli",
    "pehle",
    "baar",
    "aap",
    "aapka",
    "hoon",
    "hu",
    "theek",
    "thik",
    "accha",
    "acha",
    "gaya",
    "gayi",
    "mein",
    "naam",
    "pita",
    "mata",
    "pata",
    "abhi",
    "bilkul",
    "sahi",
    "galat",
    "kuch",
    "kaha",
    "yahan",
    "wahan",
)
DEVANAGARI = re.compile(r"[\u0900-\u097f]")


_SUBJECT_OPS: dict[str | None, Op] = {
    "policy_docs": Op.RAG,
    "form_record": Op.FORM_TOOL,
    None: Op.GENERIC,
}


@dataclass(frozen=True, slots=True)
class Clip:
    """One approved line.

    `subject` is the subject the line names. For a transition it is the
    subject being moved to, and `from_subject` is the one moved away from.
    """

    id: str
    op: Op
    step: Step
    lang: Lang
    text: str
    subject: Subject = None
    from_subject: Subject = None


def subject_for_op(op: Op) -> Subject:
    """Maps an activity op to the subject that decides filler wording.

    Args:
        op: The activity op.

    Returns:
        `policy_docs` for RAG, `form_record` for form tools, else None.
    """
    if op is Op.RAG:
        return "policy_docs"
    if op is Op.FORM_TOOL:
        return "form_record"
    return None


def _clips(
    step: Step,
    subject: Subject,
    lang: Lang,
    *texts: str,
    from_subject: Subject = None,
) -> tuple[Clip, ...]:
    op = _SUBJECT_OPS[subject]
    if step == "ack":
        name = "ack"
    elif step == "transition":
        name = f"transition_{from_subject}_to_{subject}"
    else:
        name = f"{step}_{subject or 'none'}"
    return tuple(
        Clip(
            f"{op.value}.{name}.{lang}.{index}",
            op,
            step,
            lang,
            text,
            subject,
            from_subject,
        )
        for index, text in enumerate(texts, start=1)
    )


_P, _F = "policy_docs", "form_record"

CLIPS: tuple[Clip, ...] = (
    *_clips(
        "ack", None, "en", "Working on your request.", "One moment, I'm on it."
    ),
    *_clips(
        "ack",
        None,
        "hi",
        "Aapki request par kaam kar rahe hain.",
        "Ek pal, hum dekh rahe hain.",
    ),
    *_clips(
        "doing", _P, "en", "Going through the Form six guidance documents."
    ),
    *_clips(
        "doing", _P, "hi", "Form six ki guidance documents dekh rahe hain."
    ),
    *_clips("doing", _F, "en", "Checking your form details."),
    *_clips("doing", _F, "hi", "Aapke form ki details check kar rahe hain."),
    *_clips("doing", None, "en", "Still working on it."),
    *_clips("doing", None, "hi", "Abhi bhi ispar kaam kar rahe hain."),
    *_clips(
        "still",
        _P,
        "en",
        "Sorry, it's taking longer than expected. "
        "I'm still going through the guidance documents.",
    ),
    *_clips(
        "still",
        _P,
        "hi",
        "Maaf kijiye, thoda zyada samay lag raha hai. "
        "Hum abhi bhi guidance documents dekh rahe hain.",
    ),
    *_clips(
        "still",
        _F,
        "en",
        "Sorry, it's taking longer than expected. "
        "I'm still checking your form details.",
    ),
    *_clips(
        "still",
        _F,
        "hi",
        "Maaf kijiye, thoda zyada samay lag raha hai. "
        "Hum abhi bhi aapke form ki details check kar rahe hain.",
    ),
    *_clips(
        "still",
        None,
        "en",
        "Sorry, it's taking longer than expected. " "I'm still working on it.",
    ),
    *_clips(
        "still",
        None,
        "hi",
        "Maaf kijiye, thoda zyada samay lag raha hai. "
        "Hum abhi bhi kaam kar rahe hain.",
    ),
    *_clips(
        "transition",
        _F,
        "en",
        "I've looked at the guidance documents, "
        "now I'm checking your form details.",
        from_subject=_P,
    ),
    *_clips(
        "transition",
        _F,
        "hi",
        "Guidance documents dekh liye, "
        "ab aapke form ki details check kar rahe hain.",
        from_subject=_P,
    ),
    *_clips(
        "transition",
        _P,
        "en",
        "I've checked your form details, "
        "now I'm looking at the guidance documents.",
        from_subject=_F,
    ),
    *_clips(
        "transition",
        _P,
        "hi",
        "Form ki details dekh li, " "ab guidance documents dekh rahe hain.",
        from_subject=_F,
    ),
)
CLIPS_BY_ID = {clip.id: clip for clip in CLIPS}


AUDIO_CACHE_DIR = Path(__file__).parent / "audio_cache"
CACHE_SAMPLE_RATE = 24000
_TTS_CODES: dict[str, str] = {"en": "en-IN", "hi": "hi-IN"}
_audio_memo: dict[Path, bytes | None] = {}


def tts_code(lang: str) -> str:
    """Maps a clip language ("en", "hi", "hinglish") to its TTS code."""
    base = lang.split("-", 1)[0].casefold()
    return _TTS_CODES["en" if base == "en" else "hi"]


def cache_key(
    text: str, voice: str, language: str, model: str, pace: float = 1.0
) -> str:
    """Returns the cache file stem for one rendered line.

    Args:
        text: The exact spoken text.
        voice: TTS voice id.
        language: TTS language code, such as "en-IN".
        model: TTS model id.
        pace: TTS speech speed. The normal pace keeps the original keys, so
            clips rendered before pace was configurable stay valid.

    Returns:
        A stable hex digest of the values.
    """
    parts = (text, voice, language, model)
    if pace != 1.0:
        parts += (f"pace={pace:g}",)
    raw = "\x1f".join(parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def cache_path(text: str, lang: str) -> Path:
    """Returns where the 24 kHz PCM for `text` is (or would be) stored."""
    key = cache_key(
        text,
        settings.tts_voice_id,
        tts_code(lang),
        settings.tts_model,
        settings.tts_pace,
    )
    return AUDIO_CACHE_DIR / f"{key}.pcm"


def cached_speech(text: str, lang: str) -> bytes | None:
    """Returns pre-rendered 24 kHz mono 16-bit PCM for a fixed line.

    Args:
        text: The exact text that would be sent to TTS.
        lang: Language of the line ("en", "hi" or "hinglish").

    Returns:
        The audio bytes, or None when caching is off or no clip exists, so
        the caller speaks the text through live TTS.
    """
    if not settings.tts_audio_cache:
        return None
    path = cache_path(text, lang)
    if path in _audio_memo:
        return _audio_memo[path]
    try:
        audio: bytes | None = path.read_bytes() or None
    except OSError:
        audio = None
    # Misses are remembered too, so live phrases do not hit the disk on
    # every turn. A clip rendered later is picked up after a restart.
    _audio_memo[path] = audio
    return audio


def looks_hinglish(transcript: str) -> bool:
    words = set(re.findall(r"[a-z]+", transcript.casefold()))
    return bool(DEVANAGARI.search(transcript)) or bool(
        words & set(HINGLISH_MARKERS)
    )


def turn_language(stt_language: Any, transcript: str) -> Lang:
    """Clip language for one turn: STT language, then script, then keywords.

    Hinglish maps to the Hindi set. Other Indian languages fall through to the
    script and keyword checks (Devanagari scripts get Hindi, others English).
    """
    code = str(getattr(stt_language, "value", stt_language) or "").casefold()
    base = code.split("-", 1)[0]
    if base == "hi":
        return "hi"
    if base == "en" and not DEVANAGARI.search(transcript):
        return "en"
    return "hi" if looks_hinglish(transcript) else "en"


def pick_clip(
    step: Step,
    subject: Subject,
    lang: Lang,
    *,
    from_subject: Subject = None,
    used_this_turn: tuple[Clip, ...] = (),
    session_recent: tuple[str, ...] = (),
) -> Clip | None:
    """Picks a line for a step that is new this turn and rotates per session.

    `ack` lines name no subject, so the subject is ignored for that step.

    Args:
        step: Filler step.
        subject: Subject being named (the target subject for a transition).
        lang: Clip language.
        from_subject: Subject moved away from; used by `transition` only.
        used_this_turn: Clips already spoken this turn.
        session_recent: Recent clip ids this session, oldest first.

    Returns:
        The clip, or None when every line for the step was already spoken this
        turn (the caller skips the filler rather than repeat itself).
    """
    used_texts = {clip.text for clip in used_this_turn}
    fresh = [
        clip
        for clip in CLIPS
        if clip.step == step
        and clip.lang == lang
        and (step == "ack" or clip.subject == subject)
        and clip.from_subject
        == (from_subject if step == "transition" else None)
        and clip.text not in used_texts
    ]
    if not fresh:
        return None

    def staleness(clip: Clip) -> int:
        for age, clip_id in enumerate(reversed(session_recent)):
            if clip_id == clip.id:
                return age
        return len(session_recent)

    return max(fresh, key=staleness)
