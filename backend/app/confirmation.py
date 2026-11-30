"""Confirmation policy, spellbacks and official-language spelling.

Owned by stream 02. The engine asks this module three questions: does a value
need the user's confirmation before it is saved, how should it be read back,
and did the user just say yes or no. It also builds clarifying questions for
ambiguous values and proposes the official-language spelling of a name.
"""

from __future__ import annotations

import dataclasses
import re
from datetime import date
from typing import Any, Literal

import httpx
from loguru import logger

from .config import settings
from .contracts import Ambiguity
from .domain import FIELD_MAP
from .domain import Field
from .normalizers import DIGIT_NAMES_EN
from .normalizers import DIGIT_NAMES_HI
from .normalizers import HINDI_NUMBER_WORDS
from .normalizers import MONTH_NAMES
from .normalizers import NormalizeResult
from .normalizers import normalize_date
from .normalizers import normalize_enum
from .normalizers import normalize_field
from .normalizers import normalize_month_year
from .normalizers import parse_spoken_number
from .replies import field_prompt
from .replies import reply

# Official language of each state or UT, as a Sarvam target language code and
# the script's name. States whose language the API does not cover (for
# example Goa, Konkani) are absent, so their field is filled manually.
STATE_OFFICIAL_SCRIPT: dict[str, tuple[str, str]] = {
    **{
        state: ("hi-IN", "devanagari")
        for state in (
            "uttar pradesh",
            "madhya pradesh",
            "rajasthan",
            "bihar",
            "jharkhand",
            "chhattisgarh",
            "uttarakhand",
            "haryana",
            "himachal pradesh",
            "delhi",
            "nct of delhi",
            "chandigarh",
        )
    },
    **{state: ("mr-IN", "devanagari") for state in ("maharashtra",)},
    "gujarat": ("gu-IN", "gujarati"),
    "karnataka": ("kn-IN", "kannada"),
    "kerala": ("ml-IN", "malayalam"),
    "tamil nadu": ("ta-IN", "tamil"),
    "puducherry": ("ta-IN", "tamil"),
    "andhra pradesh": ("te-IN", "telugu"),
    "telangana": ("te-IN", "telugu"),
    "west bengal": ("bn-IN", "bengali"),
    "tripura": ("bn-IN", "bengali"),
    "odisha": ("od-IN", "odia"),
    "punjab": ("pa-IN", "gurmukhi"),
}

# English-script field to the official-language field proposed from it.
TRANSLITERATION_TARGETS: dict[str, str] = {
    "name.english_first_middle": "name.local_first_middle",
    "relative.name_english": "relative.name_local",
}

_STYLE_LANG = {
    "english": "en",
    "hinglish": "hinglish",
    "hindi_devanagari": "hinglish",
}

_TRANSLITERATE_URL = "https://api.sarvam.ai/transliterate"
_TRANSLITERATE_TIMEOUT_S = 3.0

_YES_CORE = frozenset(
    [
        "yes",
        "yeah",
        "yep",
        "yup",
        "correct",
        "right",
        "confirm",
        "confirmed",
        "haan",
        "han",
        "ha",
        "haa",
        "ji",
        "bilkul",
        "sahi",
        "theek",
        "thik",
        "हाँ",
        "हां",
        "हा",
        "जी",
        "जि",
        "सही",
        "ठीक",
        "बिल्कुल",
        "बिलकुल",
        "सहि",
        "ठिक",
        "यस",
        "येस",
    ]
)
_YES_FILLER = frozenset(
    [
        "it",
        "is",
        "i",
        "do",
        "that",
        "thats",
        "that's",
        "hai",
        "ho",
        "please",
        "absolutely",
        "totally",
        "exactly",
        "this",
        "the",
        # Go-on words: "yeah, go ahead", "haan ji, aage badho".
        "go",
        "ahead",
        "ok",
        "okay",
        "fine",
        "sure",
        "proceed",
        "perfect",
        "good",
        "great",
        "next",
        "continue",
        "move",
        "on",
        "all",
        "aage",
        "badho",
        "badhiye",
        "chalo",
        "chaliye",
        "sab",
        "ekdum",
        "है",
        "हैं",
        "बात",
        "एकदम",
        "कृपया",
        "आगे",
        "बढ़ो",
        "चलो",
    ]
)
# Words that only agree, never carry a value.
AGREEMENT_WORDS = _YES_CORE | _YES_FILLER
# A reply that opens with one of these, then says more ("Yeah, his name is
# Ravi Kumar"), agrees with the read-back and goes on to the next answer.
_YES_LEAD = re.compile(
    r"^\s*(?:(?:yes|yeah|yep|yup|correct|right|haan|han|haa|ha|ji|bilkul"
    r"|sahi|theek|thik|हाँ|हां|जी|सही|बिल्कुल|ठीक)"
    r"(?:\s+(?:ji|hai|haan|ha|है|जी|हाँ|हां|that'?s\s+(?:right|correct)"
    r"|it\s+is|correct|right))*)"
    r"(?![\wऀ-ॣ०-ॿ])[\s,.:;!\-।]*",
    re.IGNORECASE,
)
# Words that turn "yes, ..." into a correction rather than a go-ahead.
_CORRECTION_HINT = re.compile(
    r"(?<![\wऀ-ॣ०-ॿ])(?:but|except|actually|instead|change|wrong|galat"
    r"|lekin|magar|par|spell\w*|not|no|nahi\w*|wait|ruko|sorry"
    r"|लेकिन|मगर|पर|गलत|ग़लत|नहीं|नही|रुको)(?![\wऀ-ॣ०-ॿ])",
    re.IGNORECASE,
)
_NO_LEAD = re.compile(
    r"^\s*(?:no+(?!\.\s*\d)|nope|nahi+n?|nahin|na|galat(?:\s+hai)?|wrong"
    r"|नहीं|नही|नहि|ना|(?:गलत|ग़लत)(?:\s+है)?"
    r"|incorrect"
    r"|not\s+(?:correct|right)|that'?s\s+(?:wrong|not\s+(?:right|correct)))"
    r"(?![\wऀ-ॣ०-ॿ])[\s,.:;!\-।]*",
    re.IGNORECASE,
)
_RESTATE_LEAD = re.compile(
    r"^\s*(?:it'?s|it\s+is|its|actually|i\s+said|sorry|it\s+should\s+be"
    r"|should\s+be|the\s+(?:name|value)\s+is|my\s+name\s+is|mera\s+naam"
    r"|wo|woh|voh)\b[\s,.:;!-]*",
    re.IGNORECASE,
)


def needs_confirmation(
    field: Field, result: NormalizeResult, source: str
) -> bool:
    """Decides whether a normalized value must be confirmed before saving.

    Args:
        field: The form field.
        result: The normalization outcome.
        source: Where the value came from, e.g. "user" or "transliteration".

    Returns:
        True for a fully determined value that is high risk (or machine
        generated); False for low-risk values and anything not determined.
    """
    if result.value is None or result.ambiguity or result.error:
        return False
    if field.options and len(field.options) == 1:
        # A one-option field (the declaration) is itself a yes; reading it
        # back would ask the user to confirm their confirmation.
        return False
    return field.risk == "high" or source == "transliteration"


def split_negation(text: str) -> tuple[bool, str]:
    """Splits a leading "no" from the rest of an answer.

    Args:
        text: The user's reply to a read-back.

    Returns:
        Whether the reply starts with a refusal, and what follows it with
        restating words ("it's", "actually") removed.
    """
    match = _NO_LEAD.match(text)
    if not match:
        return False, text.strip()
    rest = text[match.end() :]
    while True:
        stripped = _RESTATE_LEAD.sub("", rest, count=1)
        if stripped == rest:
            break
        rest = stripped
    return True, rest.strip()


def interpret_confirmation(text: str) -> Literal["yes", "no", "unclear"]:
    """Reads a reply to "Is that correct?".

    A bare "okay" is unclear on purpose: it may answer a different question.

    Args:
        text: The final transcript of the user's reply.

    Returns:
        "yes" for a clear agreement, "no" for a refusal (the rest of the
        reply may hold a new value, see `split_negation`), else "unclear".
    """
    negated, _ = split_negation(text)
    if negated:
        return "no"
    if "?" in text and not re.match(
        r"\s*(?:yes|haan|correct|हाँ|हां|जी)(?![\wऀ-ॣ०-ॿ])", text, re.I
    ):
        return "unclear"
    words = re.findall(
        r"[\wऀ-ॣ०-ॿ]+(?:'[a-z]+)?", text.casefold().replace("_", " ")
    )
    if (
        words
        and set(words) <= (_YES_CORE | _YES_FILLER)
        and set(words) & _YES_CORE
    ):
        return "yes"
    return "unclear"


def split_affirmation(text: str) -> str | None:
    """Splits a "yes" that goes on to say more from what follows it.

    "Yeah, his name is Ravi Kumar" agrees with the read-back and then
    answers the next question. A reply that hedges ("yes but ...", "yes,
    spelled ...") is a correction, not a yes.

    Args:
        text: The user's reply to a read-back.

    Returns:
        What follows the yes (empty for a plain yes), or None when the reply
        does not open with a clear yes or reads as a correction.
    """
    if interpret_confirmation(text) == "yes":
        return ""
    if split_negation(text)[0] or "?" in text:
        return None
    match = _YES_LEAD.match(text)
    if not match:
        return None
    rest = text[match.end() :].strip()
    if _CORRECTION_HINT.search(rest):
        return None
    return rest


def lang_for(style: str) -> str:
    """Maps a reply style to the reply-table language code."""
    return _STYLE_LANG.get(style, "en")


def year_words_hindi(year: int) -> str:
    """Spells a year in romanized Hindi, e.g. 2007 as "do hazaar saat".

    Args:
        year: A four-digit year.

    Returns:
        The spoken form, or the digits for years outside 1900 to 2099.
    """
    if 2000 <= year <= 2099:
        base, rest = "do hazaar", year - 2000
    elif 1900 <= year <= 1999:
        base, rest = "unnis sau", year - 1900
    else:
        return str(year)
    return f"{base} {HINDI_NUMBER_WORDS[rest]}" if rest else base


def _digit_groups(digits: str, sizes: tuple[int, ...], lang: str) -> str:
    names = DIGIT_NAMES_HI if lang == "hinglish" else DIGIT_NAMES_EN
    groups: list[str] = []
    start = 0
    for size in sizes:
        chunk = digits[start : start + size]
        start += size
        if chunk:
            groups.append(" ".join(names[int(d)] for d in chunk))
    return ", ".join(groups)


def spellback(field_id: str, value: Any, style: str = "english") -> str:
    """Words to read a value back so the user can check it.

    Names are spelled letter by letter, dates are said in words, PIN and
    phone digits are grouped, and options use their labels.

    Args:
        field_id: The field the value belongs to.
        value: The canonical (or candidate) value.
        style: The turn's reply style: english, hinglish or hindi_devanagari.

    Returns:
        The read-back text.
    """
    field = FIELD_MAP[field_id]
    lang = lang_for(style)
    text = str(value)
    if field.options:
        return reply("spellback.enum", lang, label=text.replace("_", " "))
    if field.kind == "name" and not text.isascii():
        return reply("spellback.text", lang, value=text)
    if field.kind == "name":
        letters = " ".join(
            "-".join(word.upper()) if word.isascii() else word
            for word in text.split()
        )
        return reply("spellback.name", lang, value=text, letters=letters)
    if field.kind == "date":
        try:
            parsed = date.fromisoformat(text)
        except ValueError:
            return text
        return reply(
            "spellback.date",
            lang,
            day=parsed.day,
            month=MONTH_NAMES[parsed.month - 1],
            year=parsed.year,
            year_words=year_words_hindi(parsed.year),
        )
    if field.kind == "month_year":
        match = re.fullmatch(r"(\d{4})-(\d{2})", text)
        if not match:
            return text
        year = int(match.group(1))
        return reply(
            "spellback.month_year",
            lang,
            month=MONTH_NAMES[int(match.group(2)) - 1],
            year=year,
            year_words=year_words_hindi(year),
        )
    if field.kind in ("pin", "phone"):
        sizes = (3, 3) if field.kind == "pin" else (3, 3, 4)
        return reply(
            "spellback.digits",
            lang,
            groups=_digit_groups(text, sizes, lang),
        )
    if field.kind == "email":
        spoken = text.replace("@", " at ").replace(".", " dot ")
        return reply("spellback.email", lang, spoken=spoken)
    return reply("spellback.text", lang, value=text)


def confirmation_question(
    items: list[dict[str, Any]], style: str = "english", retry: bool = False
) -> str:
    """Builds the "I heard ... Is that correct?" question.

    Args:
        items: Entries with `field_id` and `spellback`.
        style: The turn's reply style.
        retry: True when the previous answer was not a clear yes or no.

    Returns:
        The spoken question.
    """
    lang = lang_for(style)
    heard = "; ".join(
        f"{FIELD_MAP[item['field_id']].label}: {item['spellback']}"
        for item in items
    )
    ask = reply("confirm.ask", lang, heard=heard)
    return reply("confirm.unclear", lang, ask=ask) if retry else ask


def _heard_text(field: Field, heard: dict[str, Any]) -> str:
    if field.kind in ("date", "month_year"):
        parts = []
        if "day" in heard:
            parts.append(str(heard["day"]))
        if "month" in heard:
            parts.append(MONTH_NAMES[int(heard["month"]) - 1])
        if "year" in heard:
            parts.append(str(heard["year"]))
        if parts:
            return " ".join(parts)
    if "digits" in heard:
        return str(heard["digits"])
    return str(heard.get("text") or field.label)


def clarification_question(ambiguity: Ambiguity, style: str = "english") -> str:
    """Builds the targeted question for an ambiguous value.

    Args:
        ambiguity: What was heard and why it cannot be trusted.
        style: The turn's reply style.

    Returns:
        The spoken question, which re-asks only what is unclear.
    """
    lang = lang_for(style)
    field = FIELD_MAP[ambiguity["field_id"]]
    heard = ambiguity["heard"]
    kind = ambiguity["kind"]
    if kind == "missing_part":
        wanted = [
            reply(f"clarify.part.{part}", lang)
            for part in ("day", "month", "year")
            if part not in heard and (part != "day" or field.kind == "date")
        ]
        return reply(
            "clarify.missing_part",
            lang,
            heard=_heard_text(field, heard),
            missing=" / ".join(wanted),
        )
    if kind == "conflicting_values":
        part = (
            reply("clarify.part.year", lang)
            if field.kind in ("date", "month_year")
            else field.label
        )
        options = " or ".join(
            str(option).replace("_", " ") for option in ambiguity["options"]
        )
        return reply(
            "clarify.conflicting_values",
            lang,
            heard=_heard_text(field, heard),
            part=part,
            options=options,
        )
    if kind == "digit_count":
        digits = str(heard.get("digits", ""))
        expected = int(heard.get("expected", 6 if field.kind == "pin" else 10))
        if len(digits) < expected:
            missing = expected - len(digits)
            return reply(
                "clarify.digit_count_short"
                if missing > 1
                else "clarify.digit_count_short_one",
                lang,
                missing=missing,
                label=field.label,
            )
        return reply(
            "clarify.digit_count",
            lang,
            count=len(digits),
            label=field.label,
            digits=digits,
            expected=expected,
        )
    key = (
        "clarify.contradiction"
        if kind == "contradiction"
        else ("clarify.unclear_audio")
    )
    return reply(key, lang, prompt=field_prompt(field.field_id, style))


def _pick_option(text: str, options: list[Any]) -> Any | None:
    """Finds which of the contrasted options the user chose."""
    lowered = text.casefold()
    words = re.findall(r"[^\W_]+", lowered)
    for index, ordinal in enumerate(
        (("first", "pehla", "pehle", "1st"), ("second", "dusra", "doosra"))
    ):
        if index < len(options) and any(w in words for w in ordinal):
            return options[index]
    number = parse_spoken_number(" ".join(words))
    for option in options:
        if isinstance(option, int) and number is not None:
            if number in (option, option % 100):
                return option
        elif str(option).casefold() in lowered:
            return option
    return None


def merge_clarification(
    field: Field, pending: Ambiguity, text: str
) -> NormalizeResult:
    """Combines the user's answer with what was understood earlier.

    A partial date ("8 June") plus "2015" gives a complete date. An answer
    to "2015 or 2016?" picks one option. Other kinds are simply re-read.

    Args:
        field: The field being clarified.
        pending: The stored ambiguity.
        text: The user's answer.

    Returns:
        The normalization result for the merged value.
    """
    heard = pending["heard"]
    kind = pending["kind"]
    if kind == "conflicting_values" and pending["options"]:
        chosen = _pick_option(text, pending["options"])
        if chosen is not None:
            if field.kind == "date":
                result = normalize_date("", {**heard, "year": chosen})
            elif field.kind == "month_year":
                result = normalize_month_year("", {**heard, "year": chosen})
            elif field.options:
                result = normalize_enum(field.options, str(chosen))
            else:
                result = normalize_field(field, chosen)
            if result.ambiguity is not None:
                result = dataclasses.replace(
                    result,
                    ambiguity={**result.ambiguity, "field_id": field.field_id},
                )
            return result
    if kind == "missing_part" and field.kind in ("date", "month_year"):
        return normalize_field(field, text, heard)
    return normalize_field(field, text)


_STATE_ABBREVIATIONS = {
    "up": "uttar pradesh",
    "mp": "madhya pradesh",
    "hp": "himachal pradesh",
    "ap": "andhra pradesh",
    "tn": "tamil nadu",
    "wb": "west bengal",
    "uk": "uttarakhand",
    "cg": "chhattisgarh",
    "jh": "jharkhand",
    "hr": "haryana",
    "dl": "delhi",
    "mh": "maharashtra",
    "gj": "gujarat",
    "ka": "karnataka",
    "kl": "kerala",
    "or": "odisha",
    "od": "odisha",
    "orissa": "odisha",
    "pb": "punjab",
    "tg": "telangana",
    "ts": "telangana",
    "tr": "tripura",
    "br": "bihar",
    "rj": "rajasthan",
    "pondicherry": "puducherry",
    "uttaranchal": "uttarakhand",
}


def official_script(state: Any) -> tuple[str, str] | None:
    """Looks up a state's official-language target and script.

    Args:
        state: The (free text) state or Union Territory name. Punctuation,
            case and common abbreviations (UP, TN, WB) are tolerated.

    Returns:
        (Sarvam language code, script name), or None for manual states.
    """
    key = re.sub(r"[^a-z0-9& ]+", "", str(state or "").casefold())
    key = re.sub(r"\s+", " ", key).strip()
    key = _STATE_ABBREVIATIONS.get(key, key)
    return STATE_OFFICIAL_SCRIPT.get(key)


def adds_information(pending: Ambiguity, result: NormalizeResult) -> bool:
    """Tells whether a reply to a clarification actually answered it.

    A reply that leaves the ambiguity exactly as it was (for example an
    unrelated sentence while a date year is pending) is not an answer.

    Args:
        pending: The stored ambiguity.
        result: What re-reading the reply with it produced.

    Returns:
        True when a value was found or the ambiguity changed.
    """
    if result.value is not None:
        return True
    ambiguity = result.ambiguity
    if ambiguity is None:
        return False
    if ambiguity["kind"] != pending["kind"]:
        return True
    if ambiguity["kind"] in ("unclear_audio", "contradiction"):
        return True
    return (
        ambiguity["heard"] != pending["heard"]
        or ambiguity["options"] != pending["options"]
    )


def transliterate_name(text: str, target_language: str) -> str | None:
    """Transliterates an English name with the Sarvam REST API.

    There is deliberately no LLM fallback: a wrong spelling in the official
    script is worse than none.

    Args:
        text: The English-script name (under 1000 characters).
        target_language: A Sarvam code such as "hi-IN".

    Returns:
        The transliterated text, or None when there is no API key, the call
        fails or times out, or the answer is empty.
    """
    key = settings.sarvam_api_key
    if not key or not text or len(text) >= 1000:
        return None
    try:
        response = httpx.post(
            _TRANSLITERATE_URL,
            headers={"api-subscription-key": key},
            json={
                "input": text,
                "source_language_code": "en-IN",
                "target_language_code": target_language,
            },
            timeout=_TRANSLITERATE_TIMEOUT_S,
        )
        response.raise_for_status()
        result = str(response.json().get("transliterated_text", "")).strip()
    except (httpx.HTTPError, ValueError, AttributeError, TypeError) as error:
        logger.warning("Transliteration failed: {}", type(error).__name__)
        return None
    return result or None
