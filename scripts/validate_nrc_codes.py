from __future__ import annotations

import argparse
import collections
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from nrc_utils import LEGACY_ORDER_RE, build_lookup, has_myanmar, load_json


ALLOWED_ASCII = set(" /().-_abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")


def iter_strings(value: Any) -> Any:
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from iter_strings(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from iter_strings(item)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate cleaned NRC code JSON.")
    parser.add_argument("--codes", default="nrc_codes_unicode.json", help="NRC JSON file to validate.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    path = Path(args.codes)
    errors: list[str] = []
    warnings: list[str] = []

    try:
        records = load_json(path)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid JSON: {exc}") from exc

    if not isinstance(records, list):
        errors.append("Top-level JSON value must be a list.")
        records = []

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            errors.append(f"Record {index} is not an object.")
            continue
        for key in ("No", "names", "code_myanmar", "code_roman"):
            if key not in record:
                errors.append(f"Record {index} is missing {key!r}.")

    suspicious = collections.Counter()
    legacy_order_samples = []
    for text in iter_strings(records):
        if LEGACY_ORDER_RE.search(text):
            legacy_order_samples.append(text)
        for char in text:
            codepoint = ord(char)
            if not (0x1000 <= codepoint <= 0x109F or char in ALLOWED_ASCII):
                suspicious[(char, unicodedata.name(char, "?"))] += 1

    if suspicious:
        for (char, name), count in suspicious.most_common(20):
            warnings.append(f"Unexpected character U+{ord(char):04X} {name} appears {count} time(s).")

    if legacy_order_samples:
        sample = legacy_order_samples[0].encode("unicode_escape").decode("ascii")
        warnings.append(f"Found {len(legacy_order_samples)} possible legacy-order string(s), e.g. {sample}.")

    code_counts = collections.Counter()
    for record in records:
        if not isinstance(record, dict):
            continue
        for value in record.get("code_myanmar", {}).values():
            code_counts[value] += 1
    duplicates = [code for code, count in code_counts.items() if count > 6]
    if duplicates:
        warnings.append(f"Found repeated Myanmar code values beyond citizenship variants: {duplicates[:5]}")

    lookup = build_lookup(records)
    if not lookup:
        errors.append("Parser lookup is empty.")

    myanmar_strings = sum(1 for text in iter_strings(records) if has_myanmar(text))
    print(f"Validated {path}")
    print(f"Records: {len(records)}")
    print(f"Myanmar strings: {myanmar_strings}")
    print(f"Lookup keys: {len(lookup)}")
    print(f"Errors: {len(errors)}")
    for error in errors:
        print(f"ERROR: {error}")
    print(f"Warnings: {len(warnings)}")
    for warning in warnings:
        print(f"WARNING: {warning}")

    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
