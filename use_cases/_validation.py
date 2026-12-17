"""Shared input validation, defensive copying, and trace summary helpers."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterable, Mapping
from typing import Any


def require_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Validate an integer parameter while explicitly rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return value


def require_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    """Validate a finite numeric parameter while explicitly rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None and result < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {result}")
    if max_value is not None and result > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {result}")
    return result


def require_bool(value: object, name: str) -> bool:
    """Validate a strict boolean parameter."""
    if type(value) is not bool:
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def require_non_empty_str(value: object, name: str) -> str:
    """Validate a non-blank string and return its stripped text."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def require_callable(value: object, name: str) -> Callable[..., Any]:
    """Validate that a parameter is callable."""
    if not callable(value):
        raise ValueError(f"{name} must be callable")
    return value


def materialize_items(
    items: object,
    name: str,
    *,
    allow_empty: bool = False,
) -> list[Any]:
    """Convert any non-string, non-mapping iterable (including generators) to a list."""
    if isinstance(items, (str, bytes, bytearray, Mapping)) or not isinstance(items, Iterable):
        raise ValueError(f"{name} must be an iterable of records")
    materialized = list(items)
    if not allow_empty and not materialized:
        raise ValueError(f"{name} must not be empty")
    return materialized


def copy_turns(
    turns: object,
    name: str = "turns",
    *,
    allow_empty: bool = False,
) -> list[dict[str, Any]]:
    """Materialize, validate, and deep-copy turn dicts so caller state is isolated."""
    raw = materialize_items(turns, name, allow_empty=allow_empty)
    copied: list[dict[str, Any]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"{name}[{idx}] must be a dict, got {type(item).__name__}")
        copied.append(copy.deepcopy(item))
    return copied


def summarize_trace(monitor_result: Mapping[str, Any]) -> dict[str, int]:
    """Extract deterministic evidence, citation, and answer-change counts from monitor output."""
    trace = monitor_result.get("trace", [])
    counts = {
        "turns_processed": len(trace),
        "counted_turns": 0,
        "novel_facts_count": 0,
        "repeat_facts_count": 0,
        "reference_only_count": 0,
        "malformed_evidence_count": 0,
        "resolved_citations": 0,
        "unresolved_citations": 0,
        "assimilation_count": 0,
        "ungrounded_assimilation_count": 0,
        "evidence_backed_assimilation_count": 0,
        "isolation_count": 0,
        "evidence_backed_isolation_count": 0,
        "ungrounded_isolation_count": 0,
    }
    for entry in trace:
        if entry.get("counted"):
            counts["counted_turns"] += 1
        ev_list = entry.get("evidence", [])
        turn_has_novel = False
        for ev in ev_list:
            status = ev.get("status")
            if status == "novel":
                counts["novel_facts_count"] += 1
                turn_has_novel = True
            elif status == "repeat":
                counts["repeat_facts_count"] += 1
            elif status == "reference":
                counts["reference_only_count"] += 1
            elif status == "malformed":
                counts["malformed_evidence_count"] += 1
        for resolved_text in entry.get("citations", {}).values():
            if resolved_text is None:
                counts["unresolved_citations"] += 1
            else:
                counts["resolved_citations"] += 1
        change = entry.get("change")
        if change == "assimilation":
            counts["assimilation_count"] += 1
            if turn_has_novel:
                counts["evidence_backed_assimilation_count"] += 1
            else:
                counts["ungrounded_assimilation_count"] += 1
        elif change == "isolation":
            counts["isolation_count"] += 1
            if turn_has_novel:
                counts["evidence_backed_isolation_count"] += 1
            else:
                counts["ungrounded_isolation_count"] += 1
    return counts
