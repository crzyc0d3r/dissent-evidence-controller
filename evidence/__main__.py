"""Replay a UTF-8 JSON transcript or run the built-in demonstration."""

import argparse
import json
from pathlib import Path

from .control import monitor


DEMO = [
    {"id": "1", "agent": "Ada", "answer": "West",
     "evidence": [{"id": "map", "text": "The old map shows the west entrance"}]},
    {"id": "2", "agent": "Ben", "answer": "East",
     "evidence": [{"id": "sign", "text": "The east gate is open today"}]},
    {"id": "3", "agent": "Cam", "answer": "East", "citations": ["sign"]},
    {"id": "4", "agent": "Ada", "answer": "East",
     "evidence": [{"id": "notice", "text": "Construction closed the west entrance"}]},
    {"id": "5", "agent": "Ben", "answer": "West",
     "evidence": [{"id": "echo", "text": "The old map shows the west entrance again"}]},
    {"id": "6", "agent": "Cam", "answer": "West", "citations": ["map"]},
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", type=Path)
    parser.add_argument("--tau", type=float, default=0.8)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--cap", type=int, default=30)
    args = parser.parse_args()
    try:
        turns = json.loads(args.file.read_text(encoding="utf-8-sig")) if args.file else DEMO
        if not isinstance(turns, list):
            raise ValueError("expected an array of turns")
        result = monitor(turns, tau=args.tau, patience=args.patience, cap=args.cap)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
