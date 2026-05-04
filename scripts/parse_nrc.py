from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from nrc_utils import (
    ascii_digits,
    build_lookup,
    clean_myanmar_text,
    has_myanmar,
    load_json,
    myanmar_digits,
    normalize_citizenship,
    roman_key,
)


NRC_RE = re.compile(
    r"^\s*(?P<state>[0-9၀-၉]{1,2})\s*/\s*"
    r"(?P<township>[A-Za-z\s.\-]+|[\u1000-\u109f]+)\s*"
    r"(?:\((?P<citizenship>[^)]+)\))?\s*"
    r"(?P<serial>[0-9၀-၉]{6})\s*$"
)


def parse_nrc(value: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    match = NRC_RE.match(value)
    if not match:
        return {
            "raw": value,
            "normalized": None,
            "state_region": None,
            "township_code": None,
            "citizenship_type": None,
            "citizenship_code": None,
            "serial": None,
            "serial_myanmar": None,
            "matched_record": None,
            "valid": False,
            "error": "NRC must look like 12/ABC(N)123456 or ၁၂/အစန(နိုင်)၁၂၃၄၅၆.",
        }

    state = ascii_digits(match.group("state"))
    township_raw = match.group("township").strip()
    citizenship_raw = (match.group("citizenship") or "").strip()
    serial = ascii_digits(match.group("serial"))
    serial_myanmar = myanmar_digits(serial)

    if len(serial) != 6:
        return _invalid(value, state, township_raw, citizenship_raw, serial, "Serial must be 6 digits.")

    citizenship = normalize_citizenship(citizenship_raw) if citizenship_raw else None
    if citizenship is None:
        return _invalid(
            value,
            state,
            township_raw,
            citizenship_raw,
            serial,
            "Missing or unknown citizenship type.",
        )
    citizenship_code, citizenship_type = citizenship

    township_code = clean_myanmar_text(township_raw) if has_myanmar(township_raw) else roman_key(township_raw)
    lookup = build_lookup(records)
    found = lookup.get((state, township_code))
    normalized_township = found.code_myanmar.split("/", 1)[1] if found and found.code_myanmar else township_code
    normalized = f"{myanmar_digits(state)}/{normalized_township}({citizenship_type}){serial_myanmar}"

    return {
        "raw": value,
        "normalized": normalized,
        "state_region": state,
        "township_code": township_code,
        "citizenship_type": citizenship_type,
        "citizenship_code": citizenship_code,
        "serial": serial,
        "serial_myanmar": serial_myanmar,
        "matched_record": _record_json(found),
        "valid": found is not None,
        "error": None if found else "NRC format parsed, but township code was not found in the NRC table.",
    }


def _invalid(
    raw: str,
    state: str | None,
    township: str | None,
    citizenship: str | None,
    serial: str | None,
    error: str,
) -> dict[str, Any]:
    return {
        "raw": raw,
        "normalized": None,
        "state_region": state,
        "township_code": township,
        "citizenship_type": citizenship,
        "citizenship_code": None,
        "serial": serial,
        "serial_myanmar": myanmar_digits(serial) if serial else None,
        "matched_record": None,
        "valid": False,
        "error": error,
    }


def _record_json(found: Any) -> dict[str, Any] | None:
    if found is None:
        return None
    return {
        "No": found.no,
        "names": found.names,
        "code_myanmar": found.code_myanmar,
        "code_roman": found.code_roman,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parse Burmese NRC number strings into JSON.")
    parser.add_argument("nrc", nargs="+", help="NRC string(s) to parse.")
    parser.add_argument(
        "--codes",
        default="nrc_codes_unicode.json",
        help="Cleaned NRC code table JSON.",
    )
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args()
    records = load_json(Path(args.codes))
    results = [parse_nrc(item, records) for item in args.nrc]
    output: Any = results[0] if len(results) == 1 else results
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
