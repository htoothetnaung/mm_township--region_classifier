from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from para.convert import zg_to_unicode
    from para.detect import detect_encoding
    from para.normalize import normalize_unicode
except ImportError:  # pragma: no cover - exercised by CLI dependency checks.
    zg_to_unicode = None
    detect_encoding = None
    normalize_unicode = None


MYANMAR_DIGITS = "၀၁၂၃၄၅၆၇၈၉"
ASCII_DIGITS = "0123456789"
MYANMAR_TO_ASCII = str.maketrans(MYANMAR_DIGITS, ASCII_DIGITS)
ASCII_TO_MYANMAR = str.maketrans(ASCII_DIGITS, MYANMAR_DIGITS)
MYANMAR_BLOCK_RE = re.compile(r"[\u1000-\u109f]")
LEGACY_ORDER_RE = re.compile(r"(^|[^\u1000-\u109f])[\u1031\u103c][\u1000-\u1021]")
CONSONANT_RE = r"[\u1000-\u1021]"


CITIZENSHIP_MYANMAR_TO_CODE = {
    "နိုင်": "C",
    "ဧည့်": "AC",
    "ပြု": "NC",
    "စ": "V",
    "သ": "M",
    "သီ": "N",
}

CITIZENSHIP_ALIASES = {
    "C": ("C", "နိုင်"),
    "N": ("N", "နိုင်"),  # Common NRC shorthand: 12/xxx(N)123456.
    "NAING": ("C", "နိုင်"),
    "နိုင်": ("C", "နိုင်"),
    "AC": ("AC", "ဧည့်"),
    "E": ("AC", "ဧည့်"),
    "GUEST": ("AC", "ဧည့်"),
    "ဧည့်": ("AC", "ဧည့်"),
    "NC": ("NC", "ပြု"),
    "P": ("NC", "ပြု"),
    "ပြု": ("NC", "ပြု"),
    "V": ("V", "စ"),
    "စ": ("V", "စ"),
    "M": ("M", "သ"),
    "သ": ("M", "သ"),
    "THI": ("N", "သီ"),
    "သီ": ("N", "သီ"),
}


@dataclass(frozen=True)
class NrcLookupMatch:
    no: int | None
    names: list[str]
    code_myanmar: str | None
    code_roman: str | None


def require_para() -> None:
    if zg_to_unicode is None or detect_encoding is None or normalize_unicode is None:
        raise SystemExit(
            "Missing dependency: install requirements with "
            "`python -m pip install -r requirements.txt`."
        )


def has_myanmar(text: str) -> bool:
    return bool(MYANMAR_BLOCK_RE.search(text))


def ascii_digits(text: str) -> str:
    return text.translate(MYANMAR_TO_ASCII)


def myanmar_digits(text: str) -> str:
    return text.translate(ASCII_TO_MYANMAR)


def roman_key(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", ascii_digits(text).upper())


def roman_initial_key(text: str) -> str:
    parts = re.findall(r"[A-Za-z]+", text)
    return "".join(part[0].upper() for part in parts)


def clean_myanmar_text(text: str) -> str:
    """Convert common legacy/Zawgyi-style NRC text into normalized Unicode."""
    require_para()

    cleaned = text.replace("\u200c", "").strip()
    if not cleaned:
        return cleaned

    # These short citizenship labels are too ambiguous for generic detectors.
    exact_statuses = {
        "\u1014\u102d\u102f\u1004": "နိုင်",
        "\u1027\u100a\u103a\u1034": "ဧည့်",
        "\u103c\u1015\u102f": "ပြု",
        "\u1005": "စ",
        "\u101e": "သ",
        "\u101e\u102e": "သီ",
    }
    if cleaned in exact_statuses:
        return exact_statuses[cleaned]

    if has_myanmar(cleaned) and detect_encoding(cleaned) == "zawgyi":
        cleaned = zg_to_unicode(cleaned)

    # The source table uses several Zawgyi-era code points/orderings that
    # deterministic converters often leave as "unknown" for short NRC labels.
    cleaned = cleaned.translate(
        str.maketrans(
            {
                "\u1033": "\u102f",
                "\u1034": "\u1030",
                "\u1035": "\u1038",
            }
        )
    )
    cleaned = re.sub(rf"\u103c({CONSONANT_RE})", lambda match: match.group(1) + "\u103c", cleaned)
    cleaned = re.sub(rf"\u1031({CONSONANT_RE})", lambda match: match.group(1) + "\u1031", cleaned)
    cleaned = re.sub(rf"({CONSONANT_RE})\u1031\u103c", lambda match: match.group(1) + "\u103c\u1031", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return normalize_unicode(unicodedata.normalize("NFC", cleaned))


def clean_json_value(value: Any) -> Any:
    if isinstance(value, str):
        return clean_myanmar_text(value)
    if isinstance(value, list):
        return [clean_json_value(item) for item in value]
    if isinstance(value, dict):
        return {clean_myanmar_text(str(k)): clean_json_value(v) for k, v in value.items()}
    return value


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def split_code_value(value: str) -> tuple[str, str] | None:
    if "/" not in value:
        return None
    state, township = value.split("/", 1)
    state_ascii = ascii_digits(state).strip()
    township = township.strip()
    if not state_ascii or not township:
        return None
    return state_ascii, township


def build_lookup(records: list[dict[str, Any]]) -> dict[tuple[str, str], NrcLookupMatch]:
    lookup: dict[tuple[str, str], NrcLookupMatch] = {}
    for record in records:
        names = list(record.get("names", []))
        no = record.get("No")
        first_myanmar_code = next(iter(record.get("code_myanmar", {}).values()), None)
        for value in record.get("code_myanmar", {}).values():
            split = split_code_value(value)
            if not split:
                continue
            state, township = split
            lookup[(state, township)] = NrcLookupMatch(no, names, value, None)
        for value in record.get("code_roman", {}).values():
            split = split_code_value(value)
            if not split:
                continue
            state, township = split
            keys = {roman_key(township), roman_initial_key(township)}
            for key in keys:
                if key:
                    lookup[(state, key)] = NrcLookupMatch(no, names, first_myanmar_code, value)
    return lookup


def normalize_citizenship(raw: str) -> tuple[str, str] | None:
    cleaned = clean_myanmar_text(raw)
    key = roman_key(cleaned) if not has_myanmar(cleaned) else cleaned
    return CITIZENSHIP_ALIASES.get(key)
