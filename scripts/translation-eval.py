#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# ///
"""Validate Wavo's small, hand-written Russian-English smoke fixture.

The paired sentences were written for this repository. They are not FLEURS,
FLORES, audio transcripts, or a translation-quality benchmark.

    scripts/translation-eval.py check [--fixture PATH]
"""

import argparse
import csv
import sys
from pathlib import Path


FIXTURE = Path(__file__).resolve().parent / "translation/eval-v1.tsv"
FIELDS = ("id", "ru", "en")


def check(path: Path) -> None:
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        if reader.fieldnames != list(FIELDS):
            raise ValueError(f"expected columns {', '.join(FIELDS)}")

        seen = set()
        rows = 0
        for line, row in enumerate(reader, start=2):
            if None in row or any(row[field] is None for field in FIELDS):
                raise ValueError(f"line {line}: expected three tab-separated fields")
            identifier = row["id"]
            if not identifier or identifier in seen:
                raise ValueError(f"line {line}: missing or duplicate id {identifier!r}")
            seen.add(identifier)
            if any(not row[field].strip() for field in FIELDS[1:]):
                raise ValueError(f"line {line}: Russian and English text must be non-empty")
            rows += 1

    if rows == 0:
        raise ValueError("fixture has no examples")
    print(f"{path}: {rows} examples valid")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    check_parser = subparsers.add_parser("check", help="validate the example fixture")
    check_parser.add_argument("--fixture", type=Path, default=FIXTURE)
    args = parser.parse_args()

    try:
        check(args.fixture)
    except (OSError, UnicodeError, csv.Error, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
