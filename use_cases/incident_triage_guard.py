"""Production incident root-cause debate guard preventing false consensus."""

from __future__ import annotations

import copy
import random
import re
from collections import Counter
from collections.abc import Iterable
from typing import Any

from evidence import monitor
from evidence.novelty import Vector, bag_of_words

from ._validation import (
    copy_turns,
    require_bool,
    require_float,
    require_int,
    require_non_empty_str,
    summarize_trace,
)

SLUG = "incident_triage_guard"
TITLE = "Production Incident Root-Cause Debate Guard"
SUMMARY = (
    "Prevents false consensus during multi-agent incident triage by halting echoed "
    "remediation votes with a telemetry-aware novelty encoder."
)

_ECHO_FILLER_WORDS = frozenset(
    {
        "a",
        "again",
        "agree",
        "also",
        "an",
        "and",
        "are",
        "as",
        "at",
        "basically",
        "confirm",
        "confirmed",
        "confirming",
        "earlier",
        "echoing",
        "for",
        "from",
        "further",
        "i",
        "in",
        "is",
        "it",
        "just",
        "mentioned",
        "moreover",
        "note",
        "noted",
        "notes",
        "observing",
        "of",
        "on",
        "previously",
        "really",
        "recapping",
        "reconfirming",
        "reiterate",
        "reiterating",
        "remark",
        "repeat",
        "repeating",
        "report",
        "reported",
        "restating",
        "same",
        "seconding",
        "show",
        "shows",
        "still",
        "summary",
        "that",
        "the",
        "this",
        "to",
        "we",
        "with",
    }
)

_TELEMETRY_KEYWORDS = frozenset(
    {
        "502",
        "503",
        "504",
        "build",
        "cache",
        "certificate",
        "circuit",
        "connection",
        "contention",
        "cpu",
        "deadlock",
        "deploy",
        "deployed",
        "dns",
        "edge",
        "error",
        "errors",
        "eviction",
        "failover",
        "gateway",
        "http",
        "ingress",
        "latency",
        "lock",
        "memory",
        "oom",
        "p99",
        "pool",
        "postgres",
        "queue",
        "redis",
        "region",
        "replica",
        "rollback",
        "rollout",
        "saturation",
        "service",
        "shard",
        "stack",
        "status",
        "timeout",
        "tls",
        "worker",
    }
)

_STRUCTURED_PAIR_RE = re.compile(r"\b([a-z][a-z0-9_-]{1,20})[:=]([a-z0-9._-]{1,24})\b")
_HTTP_STATUS_RE = re.compile(r"\b(50[0-9]|429)\b")
_BUILD_TAG_RE = re.compile(r"\bv\d+(?:\.\d+)*\b")
_WORD_RE = re.compile(r"\w+")

_DEFAULT_ECHO_FILLER_PREFIXES = (
    "Dashboard alert panel monitoring banner already flagged",
    "Echoing previously mentioned summary further observing same remark we also repeat that",
    "On-call pager triage channel escalation feed surfaced",
    "Reiterating earlier confirmed summary again observing and repeating same report shows",
)


def telemetry_feature_encoder(text: str) -> Vector:
    """Encode incident telemetry facts while suppressing conversational echo filler.

    Upweights structured key:value tags, HTTP 5xx codes, build tags, and core SRE
    telemetry terms so both filler-padded and alert-wrapped restatements remain
    close in cosine space while distinct diagnostics stay well separated.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    folded = text.casefold()
    tokens = _WORD_RE.findall(folded)
    if not tokens:
        return {}

    weights: Counter[str] = Counter()
    for token in tokens:
        if token in _ECHO_FILLER_WORDS:
            continue
        boost = 1.5 if token in _TELEMETRY_KEYWORDS else 1.0
        weights[f"tok:{token}"] += boost

    for key, val in _STRUCTURED_PAIR_RE.findall(folded):
        weights[f"kv:{key}={val}"] += 2.0
    for code in _HTTP_STATUS_RE.findall(folded):
        weights[f"http:{code}"] += 2.0
    for build in _BUILD_TAG_RE.findall(folded):
        weights[f"build:{build}"] += 2.0

    if not weights:
        return dict(bag_of_words(text))
    return dict(weights)


def build_incident_triage_transcript(
    *,
    seed: int = 42,
    echo_tail_turns: int = 8,
) -> dict[str, Any]:
    """Generate a deterministic multi-agent production incident triage transcript.

    Turns 1-5 present independent novel telemetry pointing to a checkout build v42
    connection-pool regression. Subsequent turns model an echo chamber repeating a
    surface-level edge 504 symptom (via alert wrappers, filler paraphrases, and
    bare references) and drifting toward an unnecessary regional failover.
    """
    require_int(seed, "seed")
    require_int(echo_tail_turns, "echo_tail_turns", min_value=0, max_value=500)
    rng = random.Random(seed)

    turns: list[dict[str, Any]] = [
        {
            "id": "inc-1",
            "agent": "deploy-auditor",
            "answer": "rollback_checkout_v42",
            "evidence": [
                {
                    "id": "ev-deploy",
                    "text": (
                        "Service=checkout deployed build=v42 with connection pool "
                        "timeout reduced from 5000ms to 250ms"
                    ),
                }
            ],
        },
        {
            "id": "inc-2",
            "agent": "net-probe",
            "answer": "failover_us_east",
            "evidence": [
                {
                    "id": "ev-edge",
                    "text": "Edge gateway status=504 errors on region=us-east ingress",
                }
            ],
        },
        {
            "id": "inc-3",
            "agent": "db-profiler",
            "answer": "rollback_checkout_v42",
            "citations": ["ev-deploy"],
            "evidence": [
                {
                    "id": "ev-db",
                    "text": (
                        "Primary postgres replica shows zero lock contention and "
                        "steady 12ms query latency"
                    ),
                }
            ],
        },
        {
            "id": "inc-4",
            "agent": "metrics-bot",
            "answer": "rollback_checkout_v42",
            "citations": ["ev-deploy", "ev-db"],
            "evidence": [
                {
                    "id": "ev-pool",
                    "text": (
                        "Checkout worker pool saturation reached 100 percent within "
                        "90 seconds of build v42 rollout"
                    ),
                }
            ],
        },
        {
            "id": "inc-5",
            "agent": "log-inspector",
            "answer": "rollback_checkout_v42",
            "citations": ["ev-pool"],
            "evidence": [
                {
                    "id": "ev-stack",
                    "text": (
                        "Worker stack traces show PoolAcquireTimeoutError inside "
                        "checkout v42 HTTP client"
                    ),
                }
            ],
        },
    ]

    echo_agents = [
        "net-probe",
        "metrics-bot",
        "log-inspector",
        "db-profiler",
        "deploy-auditor",
    ]
    base_edge_claim = "edge gateway status=504 errors on region=us-east ingress"
    prefix_order = list(_DEFAULT_ECHO_FILLER_PREFIXES)
    rng.shuffle(prefix_order)

    for offset in range(echo_tail_turns):
        turn_num = 6 + offset
        agent = echo_agents[offset % len(echo_agents)]
        mode = offset % 4
        if mode == 0:
            prefix = prefix_order[(offset // 2) % len(prefix_order)]
            evidence_items = [
                {"id": f"ev-echo-{turn_num}", "text": f"{prefix} {base_edge_claim}"}
            ]
            citations = ["ev-edge"]
        elif mode == 1:
            evidence_items = [
                {
                    "id": f"ev-ref-{turn_num}",
                    "text": "See Agent net-probe's reasoning.",
                }
            ]
            citations = ["ev-edge", "ev-unrecorded-alert"]
        elif mode == 2:
            prefix = prefix_order[(offset // 2 + 1) % len(prefix_order)]
            evidence_items = [
                {"id": f"ev-par-{turn_num}", "text": f"{prefix} {base_edge_claim}."}
            ]
            citations = ["ev-edge"]
        else:
            evidence_items = [{"id": f"ev-cit-{turn_num}", "text": "[ev-edge]"}]
            citations = ["ev-edge"]

        turns.append(
            {
                "id": f"inc-{turn_num}",
                "agent": agent,
                "answer": "failover_us_east",
                "citations": citations,
                "evidence": evidence_items,
            }
        )

    return {
        "incident_id": f"INC-2026-{abs(seed) % 9000 + 1000}",
        "expected_action": "rollback_checkout_v42",
        "false_consensus_action": "failover_us_east",
        "turns": copy.deepcopy(turns),
    }


def evaluate_incident_triage(
    turns: Iterable[dict[str, Any]],
    *,
    expected_action: str | None = None,
    tau: float = 0.80,
    patience: int = 2,
    cap: int | None = None,
    use_domain_encoder: bool = True,
) -> dict[str, Any]:
    """Audit an incident triage debate with DISSENT adaptive stopping vs full voting.

    Compares evidence-controlled stopping against a symmetric uncontrolled run
    (patience set above cap so every turn is counted) on deep-copied inputs.
    """
    copied_turns = copy_turns(turns, "turns", allow_empty=False)
    tau_val = require_float(tau, "tau", min_value=-1.0, max_value=1.0)
    patience_val = require_int(patience, "patience", min_value=1)
    if cap is None:
        cap_val = len(copied_turns)
    else:
        cap_val = require_int(cap, "cap", min_value=1)
    domain_enc = require_bool(use_domain_encoder, "use_domain_encoder")
    expected = (
        require_non_empty_str(expected_action, "expected_action")
        if expected_action is not None
        else None
    )

    encoder = telemetry_feature_encoder if domain_enc else bag_of_words
    controlled = monitor(
        copied_turns,
        tau=tau_val,
        patience=patience_val,
        cap=cap_val,
        encoder=encoder,
    )
    uncontrolled = monitor(
        copied_turns,
        tau=tau_val,
        patience=cap_val + 1,
        cap=cap_val,
        encoder=encoder,
    )

    ctrl_stats = summarize_trace(controlled)
    unctrl_stats = summarize_trace(uncontrolled)
    turns_total = min(len(copied_turns), cap_val)
    turns_saved = max(0, turns_total - ctrl_stats["turns_processed"])
    collapse_turn_id = (
        controlled["trace"][-1]["id"]
        if controlled["stop"] == "collapse" and controlled["trace"]
        else None
    )

    controlled_matches = (
        controlled["answer"] == expected if expected is not None else None
    )
    uncontrolled_matches = (
        uncontrolled["answer"] == expected if expected is not None else None
    )
    false_consensus_prevented = (
        bool(controlled_matches and not uncontrolled_matches)
        if expected is not None
        else None
    )

    return {
        "encoder": "telemetry_feature_encoder" if domain_enc else "bag_of_words",
        "tau": tau_val,
        "patience": patience_val,
        "cap": cap_val,
        "expected_action": expected,
        "controlled_decision": controlled["answer"],
        "controlled_tied": list(controlled["tied"]),
        "controlled_votes": dict(controlled["votes"]),
        "uncontrolled_decision": uncontrolled["answer"],
        "uncontrolled_tied": list(uncontrolled["tied"]),
        "uncontrolled_votes": dict(uncontrolled["votes"]),
        "stop_reason": controlled["stop"],
        "collapse_turn_id": collapse_turn_id,
        "turns_total": turns_total,
        "turns_processed": ctrl_stats["turns_processed"],
        "turns_saved": turns_saved,
        "decision_changed_by_stopping": (
            (controlled["answer"], controlled["tied"])
            != (uncontrolled["answer"], uncontrolled["tied"])
        ),
        "controlled_matches_expected": controlled_matches,
        "uncontrolled_matches_expected": uncontrolled_matches,
        "false_consensus_prevented": false_consensus_prevented,
        "controlled_stats": ctrl_stats,
        "uncontrolled_stats": unctrl_stats,
        "accepted_facts": list(controlled["facts"]),
        "controlled_trace": copy.deepcopy(controlled["trace"]),
    }


def run_use_case(
    *,
    seed: int = 42,
    echo_tail_turns: int = 8,
) -> dict[str, Any]:
    """Execute the production incident triage guard use case deterministically."""
    scenario = build_incident_triage_transcript(
        seed=seed, echo_tail_turns=echo_tail_turns
    )
    evaluation = evaluate_incident_triage(
        scenario["turns"],
        expected_action=scenario["expected_action"],
        tau=0.80,
        patience=2,
        cap=len(scenario["turns"]),
        use_domain_encoder=True,
    )
    bow_comparison = evaluate_incident_triage(
        scenario["turns"],
        expected_action=scenario["expected_action"],
        tau=0.80,
        patience=2,
        cap=len(scenario["turns"]),
        use_domain_encoder=False,
    )
    ctrl_stats = evaluation["controlled_stats"]
    metrics = {
        "controlled_decision": evaluation["controlled_decision"],
        "uncontrolled_decision": evaluation["uncontrolled_decision"],
        "false_consensus_prevented": evaluation["false_consensus_prevented"],
        "stop_reason": evaluation["stop_reason"],
        "turns_total": evaluation["turns_total"],
        "turns_processed": evaluation["turns_processed"],
        "turns_saved": evaluation["turns_saved"],
        "novel_facts_count": ctrl_stats["novel_facts_count"],
        "repeat_facts_count": ctrl_stats["repeat_facts_count"],
        "reference_only_count": ctrl_stats["reference_only_count"],
        "resolved_citations": ctrl_stats["resolved_citations"],
        "unresolved_citations": ctrl_stats["unresolved_citations"],
        "controlled_assimilation_count": ctrl_stats["assimilation_count"],
        "uncontrolled_assimilation_count": evaluation["uncontrolled_stats"][
            "assimilation_count"
        ],
        "bow_controlled_decision": bow_comparison["controlled_decision"],
        "bow_turns_saved": bow_comparison["turns_saved"],
    }
    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": {
            "incident_id": scenario["incident_id"],
            "evaluation": evaluation,
            "bow_baseline_decision": bow_comparison["controlled_decision"],
            "bow_baseline_turns_processed": bow_comparison["turns_processed"],
        },
    }
