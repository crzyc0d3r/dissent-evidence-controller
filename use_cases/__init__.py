"""Practical offline use cases exercising the DISSENT evidence controller."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from . import (
    incident_triage_guard,
    novelty_threshold_calibration,
    peer_influence_audit,
)
from ._validation import require_int, require_non_empty_str

USE_CASE_REGISTRY: tuple[tuple[str, str, str, Callable[..., dict[str, Any]]], ...] = (
    (
        incident_triage_guard.SLUG,
        incident_triage_guard.TITLE,
        incident_triage_guard.SUMMARY,
        incident_triage_guard.run_use_case,
    ),
    (
        peer_influence_audit.SLUG,
        peer_influence_audit.TITLE,
        peer_influence_audit.SUMMARY,
        peer_influence_audit.run_use_case,
    ),
    (
        novelty_threshold_calibration.SLUG,
        novelty_threshold_calibration.TITLE,
        novelty_threshold_calibration.SUMMARY,
        novelty_threshold_calibration.run_use_case,
    ),
)

_BY_SLUG = {slug: fn for slug, _, _, fn in USE_CASE_REGISTRY}


def list_use_cases() -> list[dict[str, str]]:
    """Return metadata for every registered practical use case."""
    return [
        {
            "slug": slug,
            "title": title,
            "summary": summary,
            "module": f"use_cases/{slug}.py",
        }
        for slug, title, summary, _ in USE_CASE_REGISTRY
    ]


def run_all_use_cases(
    *,
    seed: int = 42,
    only: str | None = None,
) -> list[dict[str, Any]]:
    """Execute all registered use cases (or a single named slug) deterministically."""
    seed_val = require_int(seed, "seed")
    if only is not None:
        slug = require_non_empty_str(only, "only")
        if slug not in _BY_SLUG:
            raise ValueError(
                f"unknown use case {slug!r}; expected one of {sorted(_BY_SLUG)}"
            )
        return [_BY_SLUG[slug](seed=seed_val)]
    return [fn(seed=seed_val) for _, _, _, fn in USE_CASE_REGISTRY]


__all__ = [
    "USE_CASE_REGISTRY",
    "incident_triage_guard",
    "list_use_cases",
    "novelty_threshold_calibration",
    "peer_influence_audit",
    "run_all_use_cases",
]
