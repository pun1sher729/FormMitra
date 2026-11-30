"""Field value normalizers and ambiguity detection (stream 02).

Every field kind has a normalizer that turns what the user said into a
canonical value, or explains why it cannot (an error, or an ambiguity that
needs a clarifying question). Nothing here guesses: an uncertain value is an
ambiguity, never a value.

Stream 03 registers new kinds in `NORMALIZERS`.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING, Any

from .contracts import Ambiguity

if TYPE_CHECKING:
    from .domain import Field

MONTH_NAMES = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)

_MONTH_WORDS: dict[str, int] = {}
for _index, _name in enumerate(MONTH_NAMES, start=1):
    _MONTH_WORDS[_name.casefold()] = _index
    _MONTH_WORDS[_name[:3].casefold()] = _index
_MONTH_WORDS.update(
    {
        "sept": 9,
        "janvari": 1,
        "farvari": 2,
        "mai": 5,
        "joon": 6,
        "julai": 7,
        "agast": 8,
        "sitambar": 9,
        "aktubar": 10,
        "aktoobar": 10,
        "navambar": 11,
        "disambar": 12,
        "जनवरी": 1,
        "फरवरी": 2,
        "फ़रवरी": 2,
        "मार्च": 3,
        "अप्रैल": 4,
        "मई": 5,
        "जून": 6,
        "जुलाई": 7,
        "अगस्त": 8,
        "सितंबर": 9,
        "सितम्बर": 9,
        "अक्टूबर": 10,
        "अक्तूबर": 10,
        "नवंबर": 11,
        "नवम्बर": 11,
        "दिसंबर": 12,
        "दिसम्बर": 12,
    }
)

DIGIT_NAMES_EN = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
)
DIGIT_NAMES_HI = (
    "shunya",
    "ek",
    "do",
    "teen",
    "char",
    "paanch",
    "chhe",
    "saat",
    "aath",
    "nau",
)

HINDI_NUMBER_WORDS = [
    "shunya", "ek", "do", "teen", "char", "paanch", "chhe", "saat", "aath",
    "nau", "das", "gyarah", "barah", "terah", "chaudah", "pandrah", "solah",
    "satrah", "atharah", "unnis", "bees", "ikkis", "baais", "teis", "chaubis",
    "pachchis", "chhabbis", "sattais", "atthais", "untis", "tees", "ikatis",
    "battis", "taintis", "chauntis", "paintis", "chhattis", "saintis", "adtis",
    "untalis", "chalis", "iktalis", "bayalis", "taintalis", "chauvalis",
    "paintalis", "chhiyalis", "saintalis", "adtalis", "unchas", "pachas",
    "ikyavan", "baavan", "tirpan", "chauvan", "pachpan", "chhappan", "sattavan",
    "atthavan", "unsath", "saath", "iksath", "baasath", "tirsath", "chausath",
    "painsath", "chhiyasath", "sadsath", "adsath", "unhattar", "sattar",
    "ikhattar", "bahattar", "tihattar", "chauhattar", "pachhattar",
    "chhihattar", "sattahattar", "athahattar", "unnasi", "assi", "ikyasi",
    "bayasi", "tirasi", "chaurasi", "pachasi", "chhiyasi", "sattasi", "atthasi",
    "nawasi", "nabbe", "ikyanve", "bayanve", "tiranve", "chauranve", "pachanve",
    "chhiyanve", "sattanve", "atthanve", "ninyanve",
]

_EN_SMALL = {
    **{name: index for index, name in enumerate(DIGIT_NAMES_EN)},
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_EN_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
# Hindi has an irregular word for every number below 100.
_HI_FULL = {
    word: index for index, word in enumerate(HINDI_NUMBER_WORDS) if index >= 10
}
_HI_UNITS = {
    **{word: index for index, word in enumerate(DIGIT_NAMES_HI)},
    "chaar": 4,
    "panch": 5,
    "chhah": 6,
    "che": 6,
    "chah": 6,
    "sat": 7,
    "ath": 8,
    "teen": 3,
}
_MULTIPLIERS = {"hundred": 100, "sau": 100}
_THOUSANDS = frozenset({"thousand", "hazaar", "hazar"})
_NUMBER_WORDS = (
    set(_EN_SMALL)
    | set(_EN_TENS)
    | set(_HI_FULL)
    | set(_HI_UNITS)
    | set(_MULTIPLIERS)
    | _THOUSANDS
    | {"and"}
)

_DEVANAGARI_DIGIT_WORDS = {
    "शून्य": 0,
    "ज़ीरो": 0,
    "जीरो": 0,
    "एक": 1,
    "दो": 2,
    "तीन": 3,
    "चार": 4,
    "पांच": 5,
    "पाँच": 5,
    "छह": 6,
    "छः": 6,
    "छे": 6,
    "सात": 7,
    "आठ": 8,
    "नौ": 9,
}

_DIGIT_WORDS: dict[str, int] = {
    **{name: index for index, name in enumerate(DIGIT_NAMES_EN)},
    **_HI_UNITS,
    **_DEVANAGARI_DIGIT_WORDS,
    "oh": 0,
    "o": 0,
}
_REPEATERS = {
    "double": 2,
    "dubal": 2,
    "triple": 3,
    "tipal": 3,
}

_UNCLEAR = re.compile(
    r"\[(?:noise|unclear|inaudible|unk)\]|<unk>|…|\.{3,}|\(\?\)|\?\?+",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class NormalizeResult:
    """Outcome of normalizing one raw value.

    Attributes:
        value: The canonical value when fully determined, else None.
        ambiguity: Set when the input needs a clarifying question. Its
            `field_id` is filled in by `normalize_field`.
        error: English validation message for logs and the LLM.
        code: Machine-readable error code (for example `DATE_NOT_REAL`),
            set together with `error`.
    """

    value: Any | None = None
    ambiguity: Ambiguity | None = None
    error: str | None = None
    code: str | None = None


def _ok(value: Any) -> NormalizeResult:
    return NormalizeResult(value=value)


def _error(code: str, message: str) -> NormalizeResult:
    return NormalizeResult(error=message, code=code)


def _ambiguous(
    kind: str, heard: dict[str, Any], options: list[Any] | None = None
) -> NormalizeResult:
    return NormalizeResult(
        ambiguity={
            "field_id": "",
            "kind": kind,
            "heard": heard,
            "options": options or [],
        }
    )


# Devanagari letters and vowel signs, without the digits U+0966-096F.
_DEVANAGARI = "ऀ-ॣ॰-ॿ"
_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def ascii_digits(text: str) -> str:
    """Replaces Devanagari digits (०-९) with ASCII digits."""
    return text.translate(_DEVANAGARI_DIGITS)


def _words(text: str) -> list[str]:
    return re.findall(
        rf"(?:[^\W_]|[{_DEVANAGARI}])+", ascii_digits(text).casefold()
    )


def _parse_words(tokens: list[str]) -> int | None:
    """Parses spoken number words (English or Hindi) below one million."""
    total = 0
    current = 0
    previous = ""
    seen = False
    for token in tokens:
        if token == "and":
            continue
        if token in _THOUSANDS:
            if not seen or previous == "thousand":
                return None
            total += (current or 1) * 1000
            current, previous = 0, "thousand"
        elif token in _MULTIPLIERS:
            if not seen or previous in ("thousand", "hundred"):
                return None
            current = (current or 1) * 100
            previous = "hundred"
        elif token in _EN_TENS:
            if previous in ("tens", "unit", "full"):
                return None
            current += _EN_TENS[token]
            previous = "tens"
        elif token in _EN_SMALL or token in _HI_UNITS:
            value = _EN_SMALL.get(token, _HI_UNITS.get(token, 0))
            if previous == "tens" and 1 <= value <= 9:
                current += value
                previous = "unit"
            elif previous in ("", "hundred", "thousand"):
                current += value
                previous = "unit" if value < 10 else "full"
            else:
                return None
        elif token in _HI_FULL:
            if previous not in ("", "hundred", "thousand"):
                return None
            current += _HI_FULL[token]
            previous = "full"
        else:
            return None
        seen = True
    return total + current if seen else None


def _spoken_year(tokens: list[str]) -> int | None:
    """Parses a spoken year such as "twenty fifteen" or "do hazaar saat"."""
    value = _parse_words(tokens)
    if value is not None and 1000 <= value <= 2999:
        return value
    if len(tokens) < 2:
        return None
    century = {"nineteen": 19, "twenty": 20, "unnis": 19}.get(tokens[0])
    if century is None:
        return None
    rest = tokens[1:]
    if rest[0] in ("oh", "o", "zero") and len(rest) > 1:
        tail = _parse_words(rest[1:])
        tail = tail if tail is not None and tail < 10 else None
    else:
        tail = _parse_words(rest)
    if tail is None or tail > 99:
        return None
    return century * 100 + tail


def _split_conflicting_years(tokens: list[str]) -> list[int] | None:
    """Finds two years run together, e.g. "twenty fifteen sixteen"."""
    for index in range(1, len(tokens)):
        first = _spoken_year(tokens[:index])
        second = _parse_words(tokens[index:])
        if first is None or second is None or second == 0:
            continue
        other = second if second >= 1000 else first // 100 * 100 + second
        if second < 100 or second >= 1000:
            return [first, other]
    return None


@dataclass
class _Group:
    """A run of number words or one digit token found in a date phrase."""

    as_day: int | None
    as_year: int | None
    after_month: bool
    years: list[int] | None = None


def _make_group(
    tokens: list[str], digits: str | None, after_month: bool
) -> _Group | None:
    if digits is not None:
        number = int(digits)
        as_day = number if len(digits) <= 2 and 1 <= number <= 31 else None
        as_year = number if len(digits) == 4 else None
        if as_day is None and as_year is None:
            return None
        return _Group(as_day, as_year, after_month)
    value = _parse_words(tokens)
    as_day = value if value is not None and 1 <= value <= 31 else None
    as_year = _spoken_year(tokens)
    if as_day is None and as_year is None:
        pair = _split_conflicting_years(tokens)
        if pair and pair[0] != pair[1]:
            return _Group(None, None, after_month, years=pair)
        return None
    return _Group(as_day, as_year, after_month)


def _scan_date_parts(
    text: str,
) -> tuple[dict[str, int], list[int] | None]:
    """Finds day, month and year in a spoken or written date phrase.

    Returns:
        The parts found, and the conflicting years if two were heard.
    """
    cleaned = re.sub(r"(\d)(?:st|nd|rd|th)\b", r"\1", text.casefold())
    iso = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", cleaned)
    if iso:
        return (
            {
                "year": int(iso.group(1)),
                "month": int(iso.group(2)),
                "day": int(iso.group(3)),
            },
            None,
        )
    numeric = re.search(
        r"\b(\d{1,2})\s*[/.-]\s*(\d{1,2})\s*[/.-]\s*(\d{4})\b", cleaned
    )
    if numeric:  # Indian convention: DD/MM/YYYY.
        return (
            {
                "day": int(numeric.group(1)),
                "month": int(numeric.group(2)),
                "year": int(numeric.group(3)),
            },
            None,
        )
    year_month = re.search(r"\b(\d{4})-(\d{1,2})\b", cleaned)
    if year_month:
        return (
            {
                "year": int(year_month.group(1)),
                "month": int(year_month.group(2)),
            },
            None,
        )
    month_year = re.search(r"\b(\d{1,2})\s*[/.-]\s*(\d{4})\b", cleaned)
    if month_year:
        return (
            {
                "month": int(month_year.group(1)),
                "year": int(month_year.group(2)),
            },
            None,
        )
    month: int | None = None
    groups: list[_Group] = []
    run: list[str] = []

    def flush() -> None:
        nonlocal run
        if run:
            group = _make_group(run, None, month is not None)
            if group is not None:
                groups.append(group)
        run = []

    for token in re.findall(
        rf"\d+|(?:[^\W\d_]|[{_DEVANAGARI}])+", cleaned
    ):
        if token in _MONTH_WORDS:
            flush()
            month = _MONTH_WORDS[token]
        elif token.isdigit():
            flush()
            group = _make_group([], token, month is not None)
            if group is not None:
                groups.append(group)
        elif token in _NUMBER_WORDS:
            run.append(token)
        else:
            flush()
    flush()
    parts: dict[str, int] = {}
    if month is not None:
        parts["month"] = month
    conflict: list[int] | None = None
    for group in groups:
        if group.years:
            conflict = group.years
    if conflict is None:
        definite_years = {
            g.as_year for g in groups if g.as_year and g.as_day is None
        }
        if len(definite_years) > 1:
            conflict = sorted(definite_years)
    day_groups = [g for g in groups if g.as_day and g.as_year is None]
    year_groups = [g for g in groups if g.as_year and g.as_day is None]
    ambiguous = [g for g in groups if g.as_day and g.as_year]
    if year_groups:
        parts["year"] = int(year_groups[0].as_year or 0)
    if day_groups:
        parts["day"] = int(day_groups[0].as_day or 0)
    for group in ambiguous:
        if "day" not in parts and "year" not in parts:
            if group.after_month or "month" not in parts:
                # "June 8 2007": the first number after the month is the day.
                key = (
                    "year"
                    if group is ambiguous[-1] and len(ambiguous) > 1
                    else "day"
                )
            else:
                key = "day"
            parts[key] = int(
                (group.as_day if key == "day" else group.as_year) or 0
            )
        elif "day" not in parts:
            parts["day"] = int(group.as_day or 0)
        elif "year" not in parts:
            parts["year"] = int(group.as_year or 0)
    if conflict is not None:
        parts.pop("year", None)
    return parts, conflict


def _valid_year(year: int) -> bool:
    return 1900 <= year <= date.today().year


def normalize_date(
    text: str, heard: dict[str, Any] | None = None
) -> NormalizeResult:
    """Normalizes a full date to YYYY-MM-DD.

    Args:
        text: What the user said ("8 June 2007", "08/06/2007", ...).
        heard: Parts understood on an earlier turn (day, month, year). Parts
            found in `text` override them.

    Returns:
        A result with an ISO date, a missing_part or conflicting_values
        ambiguity, or an error.
    """
    parts, conflict = _scan_date_parts(text)
    merged = {
        key: int(value)
        for key, value in (heard or {}).items()
        if key in ("day", "month", "year") and value is not None
    }
    merged.update(parts)
    known = {
        key: merged[key] for key in ("day", "month", "year") if key in merged
    }
    if conflict is not None:
        return _ambiguous("conflicting_values", known, list(conflict))
    if not known:
        return _error(
            "DATE_UNREADABLE", "Could not read a date. Say day, month and year."
        )
    if len(known) < 3:
        return _ambiguous("missing_part", known)
    if not _valid_year(known["year"]):
        return _error(
            "YEAR_OUT_OF_RANGE", "That year is outside the allowed range."
        )
    try:
        return _ok(
            date(known["year"], known["month"], known["day"]).isoformat()
        )
    except ValueError:
        return _error("DATE_NOT_REAL", "That date does not exist.")


def normalize_month_year(
    text: str, heard: dict[str, Any] | None = None
) -> NormalizeResult:
    """Normalizes a month and year to YYYY-MM.

    Args:
        text: What the user said ("March 2020", "03/2020", ...).
        heard: Parts understood on an earlier turn (month, year).

    Returns:
        A result with `YYYY-MM`, a missing_part ambiguity, or an error.
    """
    parts, conflict = _scan_date_parts(text)
    merged = {
        key: int(value)
        for key, value in (heard or {}).items()
        if key in ("month", "year") and value is not None
    }
    merged.update({k: v for k, v in parts.items() if k in ("month", "year")})
    if conflict is not None:
        known = {k: v for k, v in merged.items() if k == "month"}
        return _ambiguous("conflicting_values", known, list(conflict))
    if not merged:
        return _error(
            "MONTH_YEAR_UNREADABLE", "Could not read a month and year."
        )
    if len(merged) < 2:
        return _ambiguous("missing_part", merged)
    year, month = merged["year"], merged["month"]
    today = date.today()
    if not 1 <= month <= 12 or not 1900 <= year <= today.year:
        return _error(
            "MONTH_YEAR_INVALID", "That month and year are not valid."
        )
    if (year, month) > (today.year, today.month):
        return _error("MONTH_IN_FUTURE", "That month is in the future.")
    return _ok(f"{year:04d}-{month:02d}")


def spoken_digits(text: str) -> str:
    """Reads digits from text, accepting digit words and "double six".

    Args:
        text: For example "five six zero zero six eight" or "560 zero 68".

    Returns:
        The digits found, in order.
    """
    out: list[str] = []
    repeat = 1
    for token in re.findall(
        rf"\d+|(?:[^\W\d_]|[{_DEVANAGARI}])+",
        ascii_digits(text).casefold(),
    ):
        if token.isdigit():
            out.append(token * repeat if len(token) == 1 else token)
            repeat = 1
        elif token in _REPEATERS:
            repeat = _REPEATERS[token]
        elif token in _DIGIT_WORDS:
            out.append(str(_DIGIT_WORDS[token]) * repeat)
            repeat = 1
    return "".join(out)


def normalize_pin(text: str) -> NormalizeResult:
    """Normalizes a six-digit PIN code."""
    digits = spoken_digits(text)
    if len(digits) == 6:
        if digits[0] == "0":
            return _error("PIN_LEADING_ZERO", "PIN code cannot start with 0")
        return _ok(digits)
    if abs(len(digits) - 6) <= 2 and digits:
        return _ambiguous("digit_count", {"digits": digits, "expected": 6})
    return _error("PIN_LENGTH", "PIN code must contain exactly six digits")


def normalize_phone(text: str) -> NormalizeResult:
    """Normalizes a ten-digit Indian mobile number."""
    digits = spoken_digits(text)
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    if len(digits) == 10:
        if digits[0] not in "6789":
            return _error(
                "PHONE_PREFIX", "Mobile number must start with 6, 7, 8 or 9"
            )
        return _ok(digits)
    if abs(len(digits) - 10) <= 2 and digits:
        return _ambiguous("digit_count", {"digits": digits, "expected": 10})
    return _error(
        "PHONE_LENGTH", "Mobile number must contain exactly ten digits"
    )


_NAME_LEAD_INS = re.compile(
    r"^\s*(?:(?:my|mera|meri)\s+(?:full\s+)?(?:name|naam|nam)"
    r"(?:\s+is|\s+hai)?|(?:name|naam)\s+(?:is|hai)|i\s+am|i'm|this\s+is"
    r"|it\s+is|it's|its|(?:name|naam))\s*[:,-]?(?:\s+|$)",
    re.IGNORECASE,
)
_NAME_TAIL = re.compile(r"\s+(?:hai|है)\s*$", re.IGNORECASE)


def _title_word(word: str) -> str:
    if word.islower() or word.isupper():
        return word[:1].upper() + word[1:].lower() if word.isascii() else word
    return word


def normalize_name(text: str) -> NormalizeResult:
    """Normalizes a person's name: strips lead-ins and title-cases."""
    cleaned = _NAME_TAIL.sub("", _NAME_LEAD_INS.sub("", text)).strip(" .,")
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned:
        return _error("BLANK", "Value cannot be blank")
    if re.search(r"\d", cleaned):
        return _error("NAME_HAS_DIGITS", "A name cannot contain digits")
    return _ok(" ".join(_title_word(word) for word in cleaned.split(" ")))


def normalize_email(text: str) -> NormalizeResult:
    """Normalizes an email, including "ravi dot kiran at gmail dot com"."""
    spoken = text.casefold().strip()
    for old, new in (
        (r"\s+at\s+the\s+rate\s+(?:of\s+)?", "@"),
        (r"\s+at\s+", "@"),
        (r"\s+dot\s+", "."),
        (r"\s+underscore\s+", "_"),
        (r"\s+(?:dash|hyphen)\s+", "-"),
    ):
        spoken = re.sub(old, new, spoken)
    address = re.sub(r"\s+", "", spoken)
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s.]+", address):
        return _error("EMAIL_INVALID", "Email address is not valid")
    return _ok(address)


def normalize_text(text: str) -> NormalizeResult:
    """Normalizes free text by collapsing whitespace."""
    collapsed = re.sub(r"\s+", " ", text).strip()
    if not collapsed:
        return _error("BLANK", "Value cannot be blank")
    return _ok(collapsed)


def normalize_state(text: str) -> NormalizeResult:
    """Normalizes a state or UT answer against `domain.STATES_AND_UTS`.

    A city or any other place is rejected: the state is never inferred.
    """
    from .domain import STATES_AND_UTS, canonical_state

    state = canonical_state(text)
    if state is not None:
        return _ok(state)
    spoken = " ".join(_words(text.replace("&", " and ")))
    found = [
        name
        for name in STATES_AND_UTS
        if re.search(rf"(?<!\w){re.escape(name.casefold())}(?!\w)", spoken)
    ]
    if len(found) == 1:
        return _ok(found[0])
    if len(found) > 1:
        return _ambiguous("conflicting_values", {}, found)
    return _error(
        "STATE_UNKNOWN",
        "Please name the state or Union Territory, not a city or district",
    )


def normalize_percent(text: str) -> NormalizeResult:
    """Normalizes a whole percentage from 0 to 100."""
    cleaned = re.sub(r"(?i)\s*(?:%|percent|percentage|pratishat)\s*", " ", text)
    number = parse_spoken_number(cleaned.strip())
    if number is None:
        return _error("PERCENT_INVALID", "Say a number from 0 to 100")
    if not 0 <= number <= 100:
        return _error("PERCENT_RANGE", "Percentage must be from 0 to 100")
    return _ok(str(number))


ENUM_SYNONYMS: dict[str, tuple[str, ...]] = {
    "self": ("myself", "my own", "mine", "apna", "apni", "mera", "meri"),
    "relative": ("relation", "rishtedaar", "family"),
    "parent": ("parents", "father", "mother", "papa", "mummy", "pita", "mata"),
    "spouse": ("husband", "wife", "pati", "patni"),
    "adult_child": ("son", "daughter", "child", "beta", "beti"),
    "prefer_not": ("prefer not to say", "rather not say", "do not want"),
    "locomotive": ("locomotor", "mobility", "walking", "orthopedic"),
    "hearing_speech": ("deaf", "dumb", "hearing", "speech", "deaf and dumb"),
    "father": ("papa", "pita", "pitaji", "baap", "dad", "daddy"),
    "mother": ("mummy", "mommy", "mom", "maa", "mata", "mataji", "ma"),
    "husband": ("pati", "hubby"),
    "wife": ("patni", "biwi", "begum"),
    "legal_guardian": ("guardian", "legal guardian"),
    "male": ("man", "boy", "purush", "ladka"),
    "female": ("woman", "girl", "mahila", "ladki", "aurat"),
    "third_gender": ("transgender", "third gender", "trans"),
    "yes": ("haan", "han", "ha", "haa", "yeah", "yep", "ji haan", "bilkul"),
    "no": ("nahi", "nahin", "nope", "na"),
    "confirmed": (
        "yes", "yeah", "yep", "haan", "han", "ji", "confirm", "i confirm",
        "i agree", "agree", "correct", "true", "sahi", "bilkul",
    ),
    "birth_certificate": ("birth certificate", "janam praman patra"),
    "aadhaar_card": ("aadhaar", "aadhar", "adhar"),
    "pan_card": ("pan", "pan card"),
    "driving_licence": ("licence", "license", "driving"),
    "class_x_or_xii_certificate": (
        "class 10",
        "class 12",
        "marksheet",
        "tenth",
        "twelfth",
    ),
    "indian_passport": ("passport",),
    "utility_bill": ("bill", "electricity", "water bill", "gas bill"),
    "bank_or_post_passbook": ("passbook", "bank", "post office"),
    "land_record": ("land",),
    "registered_rent_lease": ("rent", "lease", "rental"),
    "registered_sale_deed": ("sale deed", "deed"),
}


# Devanagari synonyms: STT returns Devanagari for Hindi speech.
DEVANAGARI_ENUM_SYNONYMS: dict[str, tuple[str, ...]] = {
    "self": ("खुद", "अपना", "अपनी", "मेरा", "मेरी"),
    "relative": ("रिश्तेदार", "परिवार", "संबंधी", "रिश्ता"),
    "parent": ("पिता", "माता", "माँ", "मां", "पापा", "मम्मी", "अभिभावक"),
    "spouse": ("पति", "पत्नी", "बीवी", "जीवनसाथी"),
    "adult_child": ("बेटा", "बेटी", "बच्चा", "बच्चे", "पुत्र", "पुत्री"),
    "locomotive": ("चलने", "लोकोमोटर", "हड्डी", "पैर"),
    "visual": ("दृष्टि", "देखने", "अंधा", "नेत्र"),
    "hearing_speech": ("सुनने", "बोलने", "बहरा", "गूंगा", "बधिर"),
    "other": ("अन्य", "दूसरा", "कोई और"),
    "father": ("पिता", "पापा", "पिताजी", "बाप"),
    "mother": ("माता", "माँ", "मां", "मम्मी", "माताजी"),
    "husband": ("पति",),
    "wife": ("पत्नी", "बीवी"),
    "legal_guardian": ("संरक्षक", "अभिभावक"),
    "male": ("पुरुष", "लड़का", "आदमी", "मर्द"),
    "female": ("महिला", "औरत", "लड़की", "स्त्री"),
    "third_gender": ("ट्रांसजेंडर", "तृतीय लिंग", "किन्नर"),
    "yes": ("हाँ", "हां", "जी", "बिल्कुल", "बिलकुल", "ठीक है", "सही"),
    "no": ("नहीं", "नही", "ना"),
    "confirmed": ("हाँ", "हां", "पुष्टि", "सहमत"),
    "birth_certificate": (
        "जन्म प्रमाण पत्र",
        "जन्म प्रमाणपत्र",
        "जन्म प्रमाण",
        "जन्म",
    ),
    "aadhaar_card": ("आधार", "आधार कार्ड"),
    "pan_card": ("पैन", "पैन कार्ड"),
    "driving_licence": ("ड्राइविंग", "लाइसेंस", "ड्राइविंग लाइसेंस"),
    "class_x_or_xii_certificate": (
        "दसवीं",
        "बारहवीं",
        "मार्कशीट",
        "दसवीं का",
    ),
    "indian_passport": ("पासपोर्ट",),
    "utility_bill": ("बिजली", "बिल", "पानी का बिल", "गैस"),
    "bank_or_post_passbook": ("पासबुक", "बैंक", "डाकघर"),
    "land_record": ("जमीन", "ज़मीन", "भूमि"),
    "registered_rent_lease": ("किराया", "किराये", "लीज़", "लीज"),
    "registered_sale_deed": ("बैनामा", "सेल डीड"),
}


# A refusal ("no", "I don't confirm") must never tick the declaration.
_DECLINE = re.compile(
    r"(?<![\w\u0900-\u097f])(?:no|not|dont|don|nope|nahi|nahin|na|mat"
    r"|नहीं|नही|ना|मत)(?![\w\u0900-\u097f])",
    re.IGNORECASE,
)


def normalize_enum(options: tuple[str, ...], text: str) -> NormalizeResult:
    """Maps a phrase to one of `options`, using synonyms.

    Args:
        options: The allowed option keys.
        text: What the user said.

    Returns:
        The option key, a conflicting_values ambiguity when two options
        match, or an error.
    """
    collapsed = re.sub(r"\s+", " ", text).strip().casefold()
    exact = collapsed.replace(" ", "_")
    if exact in options:
        return _ok(exact)
    spaced = " ".join(_words(text))
    if options == ("confirmed",) and _DECLINE.search(spaced):
        return _error("NOT_CONFIRMED", "The declaration was not confirmed")
    matched: list[str] = []
    for option in options:
        phrases = (
            option.replace("_", " "),
            *ENUM_SYNONYMS.get(option, ()),
            *DEVANAGARI_ENUM_SYNONYMS.get(option, ()),
        )
        if any(
            re.search(
                rf"(?<![\w{_DEVANAGARI}]){re.escape(phrase)}"
                rf"(?![\w{_DEVANAGARI}])",
                spaced,
            )
            for phrase in phrases
        ):
            matched.append(option)
    if len(matched) == 1:
        return _ok(matched[0])
    if len(matched) > 1:
        return _ambiguous("conflicting_values", {}, matched)
    return _error(
        "UNKNOWN_OPTION", f"Value must be one of: {', '.join(options)}"
    )


NORMALIZERS: dict[str, Callable[[str], NormalizeResult]] = {
    "date": normalize_date,
    "month_year": normalize_month_year,
    "pin": normalize_pin,
    "phone": normalize_phone,
    "name": normalize_name,
    "email": normalize_email,
    "text": normalize_text,
    "state": normalize_state,
    "percent": normalize_percent,
}
"""Kind to normalizer. Enum fields dispatch on `Field.options` instead."""


def normalize_field(
    field: Field, value: Any, heard: dict[str, Any] | None = None
) -> NormalizeResult:
    """Normalizes a raw value for a field, detecting ambiguity.

    Args:
        field: The form field.
        value: The raw interpreted value.
        heard: Parts understood earlier (dates only), merged with `value`.

    Returns:
        The NormalizeResult. An ambiguity carries the field id.
    """
    text = ascii_digits(re.sub(r"\s+", " ", str(value)).strip())
    if _UNCLEAR.search(text):
        clean = re.sub(r"\s+", " ", _UNCLEAR.sub(" ", text)).strip()
        result = _ambiguous("unclear_audio", {"text": clean})
    elif field.options:
        result = normalize_enum(field.options, text)
    elif heard and field.kind in ("date", "month_year"):
        normalizer = (
            normalize_date if field.kind == "date" else normalize_month_year
        )
        result = normalizer(text, heard)
    else:
        result = NORMALIZERS.get(field.kind, normalize_text)(text)
    if (
        field.field_id == "dob.date"
        and result.value is not None
        and str(result.value) > date.today().isoformat()
    ):
        return _error("DOB_IN_FUTURE", "A date of birth cannot be in the future.")
    if result.ambiguity is not None:
        result = dataclasses.replace(
            result, ambiguity={**result.ambiguity, "field_id": field.field_id}
        )
    return result


def normalize_value(field_id: str, value: Any) -> Any:
    """Normalizes a raw value for a field into its canonical form.

    Args:
        field_id: Identifier of a field in the form definition.
        value: The raw value interpreted from the user.

    Returns:
        The canonical value.

    Raises:
        ValueError: The field is unknown, the value is invalid, or it is
            ambiguous (use `normalize_field` to see the ambiguity).
    """
    # Imported lazily: domain re-exports this function at import time.
    from .domain import FIELD_MAP

    field = FIELD_MAP.get(field_id)
    if field is None:
        raise ValueError("Unknown field")
    result = normalize_field(field, value)
    if result.ambiguity is not None:
        kind = result.ambiguity["kind"]
        raise ValueError(f"The value is ambiguous ({kind}); ask the user.")
    if result.error is not None:
        raise ValueError(result.error)
    return result.value


def parse_spoken_number(text: str) -> int | None:
    """Reads a number from digits or spoken words (English or Hindi).

    Args:
        text: For example "fifteen", "pandrah" or "2015".

    Returns:
        The number, or None when `text` is not just a number.
    """
    stripped = text.strip()
    if stripped.isdigit():
        return int(stripped)
    return _parse_words(_words(stripped))
