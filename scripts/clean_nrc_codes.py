from __future__ import annotations

import argparse
from pathlib import Path

from nrc_utils import clean_json_value, load_json, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean legacy/Zawgyi-style Burmese NRC codes into Unicode JSON."
    )
    parser.add_argument("--input", default="nrc_codes.json", help="Source NRC JSON file.")
    parser.add_argument(
        "--output",
        default="nrc_codes_unicode.json",
        help="Destination cleaned Unicode JSON file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    data = load_json(input_path)
    cleaned = clean_json_value(data)
    write_json(output_path, cleaned)
    print(f"Wrote {output_path} from {input_path}")


if __name__ == "__main__":
    main()
