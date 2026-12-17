"""Run all practical use cases for the DISSENT evidence controller."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from . import USE_CASE_REGISTRY, run_all_use_cases


def _format_human(entries: list[dict]) -> str:
    lines = ["DISSENT Evidence Controller - Practical Use Cases", "=" * 50]
    for entry in entries:
        lines.append("")
        lines.append(f"[{entry['slug']}] {entry['title']}")
        lines.append(f"Summary: {entry['summary']}")
        lines.append("Key metrics:")
        for key, value in entry["metrics"].items():
            lines.append(f"  - {key}: {value}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic integer seed (default: 42).",
    )
    parser.add_argument(
        "--use-case",
        choices=[slug for slug, _, _, _ in USE_CASE_REGISTRY],
        default=None,
        help="Optional single use-case slug to execute.",
    )
    args = parser.parse_args(argv)
    try:
        entries = run_all_use_cases(seed=args.seed, only=args.use_case)
    except ValueError as exc:
        parser.error(str(exc))

    if args.json:
        print(json.dumps({"use_cases": entries}, indent=2))
    else:
        print(_format_human(entries))
    return 0


if __name__ == "__main__":
    sys.exit(main())
