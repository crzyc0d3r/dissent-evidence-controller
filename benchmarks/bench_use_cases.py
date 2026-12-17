"""Offline performance, memory, and scaling benchmarks for practical use cases."""

from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import statistics
import sys
import time
import tracemalloc
from collections.abc import Callable, Sequence
from typing import Any

from evidence import monitor
from evidence.novelty import bag_of_words
from use_cases import (
    incident_triage_guard,
    novelty_threshold_calibration,
    peer_influence_audit,
)
from use_cases._validation import require_int, summarize_trace


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        raise ValueError("cannot compute percentile of empty sample list")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _measure_callable(
    fn: Callable[[], Any],
    *,
    runs: int,
    warmup: int = 2,
) -> dict[str, Any]:
    """Measure wall-clock latency with perf_counter and peak memory via isolated tracemalloc."""
    gc.collect()
    result = None
    for _ in range(warmup):
        result = fn()

    samples_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        result = fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        samples_ms.append(max(elapsed_ms, 1e-6))

    samples_ms.sort()
    mean_raw = statistics.fmean(samples_ms)
    p50_raw = _percentile(samples_ms, 50.0)
    p95_raw = max(p50_raw, _percentile(samples_ms, 95.0))

    mean_ms = max(round(mean_raw, 4), 0.0001)
    p50_ms = max(round(p50_raw, 4), 0.0001)
    p95_ms = max(p50_ms, round(p95_raw, 4))
    ops_per_sec = round(1000.0 / mean_raw, 2)

    gc.collect()
    already_tracing = tracemalloc.is_tracing()
    if not already_tracing:
        tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base_cur, _ = tracemalloc.get_traced_memory()
        fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not already_tracing:
            tracemalloc.stop()

    delta_peak = peak_bytes - base_cur if already_tracing else peak_bytes
    peak_memory_kb = round(max(delta_peak, 1) / 1024.0, 2)
    return {
        "mean_ms": mean_ms,
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "ops_per_sec": ops_per_sec,
        "peak_memory_kb": peak_memory_kb,
        "last_result": result,
    }


def _benchmark_incident_triage(*, runs: int, seed: int) -> dict[str, Any]:
    """Compare DISSENT early stopping against symmetric uncontrolled monitoring."""
    scenario = incident_triage_guard.build_incident_triage_transcript(
        seed=seed, echo_tail_turns=60
    )
    turns = scenario["turns"]
    cap = len(turns)
    encoder = incident_triage_guard.telemetry_feature_encoder

    def run_controlled() -> dict[str, Any]:
        return monitor(turns, tau=0.80, patience=2, cap=cap, encoder=encoder)

    def run_uncontrolled() -> dict[str, Any]:
        return monitor(turns, tau=0.80, patience=cap + 1, cap=cap, encoder=encoder)

    ctrl_m = _measure_callable(run_controlled, runs=runs)
    base_m = _measure_callable(run_uncontrolled, runs=runs)

    ctrl_res = ctrl_m["last_result"]
    base_res = base_m["last_result"]
    if ctrl_res["stop"] != "collapse" or ctrl_res["answer"] != scenario["expected_action"]:
        raise RuntimeError("incident_triage_guard benchmark sanity check failed")
    if base_res["answer"] != scenario["false_consensus_action"]:
        raise RuntimeError("incident_triage_guard baseline sanity check failed")

    ctrl_stats = summarize_trace(ctrl_res)
    base_stats = summarize_trace(base_res)

    scale_runs = max(1, min(runs, 10))
    scaling: list[dict[str, Any]] = []
    for echo_tail in (10, 40, 100):
        sc = incident_triage_guard.build_incident_triage_transcript(
            seed=seed, echo_tail_turns=echo_tail
        )
        sc_turns = sc["turns"]
        sc_cap = len(sc_turns)
        c_m = _measure_callable(
            lambda t=sc_turns, c=sc_cap: monitor(
                t, tau=0.80, patience=2, cap=c, encoder=encoder
            ),
            runs=scale_runs,
        )
        u_m = _measure_callable(
            lambda t=sc_turns, c=sc_cap: monitor(
                t, tau=0.80, patience=c + 1, cap=c, encoder=encoder
            ),
            runs=scale_runs,
        )
        c_res = c_m["last_result"]
        u_res = u_m["last_result"]
        if (
            c_res["stop"] != "collapse"
            or c_res["answer"] != sc["expected_action"]
            or u_res["answer"] != sc["false_consensus_action"]
            or len(u_res["trace"]) != sc_cap
        ):
            raise RuntimeError(
                f"incident_triage_guard scaling sanity check failed at turns={sc_cap}"
            )
        scaling.append(
            {
                "turns_total": sc_cap,
                "controlled_turns_processed": len(c_res["trace"]),
                "uncontrolled_turns_processed": len(u_res["trace"]),
                "false_consensus_prevented": (
                    c_res["answer"] == sc["expected_action"]
                    and u_res["answer"] != sc["expected_action"]
                ),
                "controlled_mean_ms": c_m["mean_ms"],
                "uncontrolled_mean_ms": u_m["mean_ms"],
                "speedup": round(u_m["mean_ms"] / c_m["mean_ms"], 2),
            }
        )

    return {
        "slug": incident_triage_guard.SLUG,
        "runs": runs,
        "seed": seed,
        "workload": f"{cap} turns (5 novel + 60 echo tail)",
        "mean_ms": ctrl_m["mean_ms"],
        "p50_ms": ctrl_m["p50_ms"],
        "p95_ms": ctrl_m["p95_ms"],
        "ops_per_sec": ctrl_m["ops_per_sec"],
        "peak_memory_kb": ctrl_m["peak_memory_kb"],
        "baseline": {
            "name": "uncontrolled_full_transcript_monitor",
            "mean_ms": base_m["mean_ms"],
            "p50_ms": base_m["p50_ms"],
            "p95_ms": base_m["p95_ms"],
            "ops_per_sec": base_m["ops_per_sec"],
            "peak_memory_kb": base_m["peak_memory_kb"],
        },
        "speedup_vs_baseline": round(base_m["mean_ms"] / ctrl_m["mean_ms"], 2),
        "scaling": scaling,
        "quality_metrics": {
            "controlled_decision": ctrl_res["answer"],
            "uncontrolled_decision": base_res["answer"],
            "false_consensus_prevented": (
                ctrl_res["answer"] == scenario["expected_action"]
                and base_res["answer"] != scenario["expected_action"]
            ),
            "turns_total": cap,
            "turns_processed": ctrl_stats["turns_processed"],
            "turns_saved": cap - ctrl_stats["turns_processed"],
            "novel_facts_count": ctrl_stats["novel_facts_count"],
            "controlled_assimilation_count": ctrl_stats["assimilation_count"],
            "uncontrolled_assimilation_count": base_stats["assimilation_count"],
        },
    }


def _benchmark_peer_influence(*, runs: int, seed: int) -> dict[str, Any]:
    """Benchmark 4-topology retrospective visibility audit vs single full_mesh baseline."""
    debate = peer_influence_audit.build_security_review_debate(
        seed=seed, num_agents=8, rounds=5
    )
    turns = debate["turns"]
    groups = debate["groups"]
    blind_prefix = debate["blind_prefix_turns"]
    cap = len(turns)

    def run_all_topologies() -> dict[str, Any]:
        return peer_influence_audit.audit_peer_influence(
            turns,
            topologies=peer_influence_audit.BUILTIN_TOPOLOGIES,
            tau=0.80,
            patience=8,
            cap=cap,
            blind_prefix_turns=blind_prefix,
            groups=groups,
        )

    def run_single_baseline() -> dict[str, Any]:
        return peer_influence_audit.audit_peer_influence(
            turns,
            topologies=("full_mesh",),
            tau=0.80,
            patience=8,
            cap=cap,
            blind_prefix_turns=blind_prefix,
            groups=groups,
        )

    sol_m = _measure_callable(run_all_topologies, runs=runs)
    base_m = _measure_callable(run_single_baseline, runs=runs)

    audit = sol_m["last_result"]
    full_mesh_rep = audit["topology_reports"]["full_mesh"]
    rec_rep = audit["topology_reports"][audit["recommended_topology"]]
    if (
        audit["recommended_topology"] != "blind_deliberation"
        or audit["ungrounded_assimilation_reduction"] <= 0
        or rec_rep["answer"] != debate["expected_verdict"]
        or rec_rep["turns_processed"] <= blind_prefix
        or rec_rep["peer_visibility_mean"] <= 0.0
        or rec_rep["evidence_backed_assimilation_count"] <= 0
    ):
        raise RuntimeError("peer_influence_audit benchmark sanity check failed")

    scale_runs = max(1, min(runs, 10))
    scaling: list[dict[str, Any]] = []
    for n_agents, n_rounds in ((4, 4), (8, 5), (12, 6)):
        sc = peer_influence_audit.build_security_review_debate(
            seed=seed, num_agents=n_agents, rounds=n_rounds
        )
        sc_m = _measure_callable(
            lambda d=sc, na=n_agents: peer_influence_audit.audit_peer_influence(
                d["turns"],
                topologies=peer_influence_audit.BUILTIN_TOPOLOGIES,
                tau=0.80,
                patience=na,
                cap=len(d["turns"]),
                blind_prefix_turns=d["blind_prefix_turns"],
                groups=d["groups"],
            ),
            runs=scale_runs,
        )
        sc_res = sc_m["last_result"]
        scaling.append(
            {
                "num_agents": n_agents,
                "turns_total": len(sc["turns"]),
                "turns_processed": sc_res["transcript_turns_processed"],
                "topologies": len(peer_influence_audit.BUILTIN_TOPOLOGIES),
                "mean_ms": sc_m["mean_ms"],
                "matches_expected_verdict": (
                    sc_res["transcript_decision"] == sc["expected_verdict"]
                ),
                "ungrounded_assimilation_reduction": sc_res[
                    "ungrounded_assimilation_reduction"
                ],
            }
        )

    return {
        "slug": peer_influence_audit.SLUG,
        "runs": runs,
        "seed": seed,
        "workload": f"8 agents x 5 rounds ({cap} turns) across 4 topologies",
        "mean_ms": sol_m["mean_ms"],
        "p50_ms": sol_m["p50_ms"],
        "p95_ms": sol_m["p95_ms"],
        "ops_per_sec": sol_m["ops_per_sec"],
        "peak_memory_kb": sol_m["peak_memory_kb"],
        "baseline": {
            "name": "single_full_mesh_topology_audit",
            "mean_ms": base_m["mean_ms"],
            "p50_ms": base_m["p50_ms"],
            "p95_ms": base_m["p95_ms"],
            "ops_per_sec": base_m["ops_per_sec"],
            "peak_memory_kb": base_m["peak_memory_kb"],
        },
        "speedup_vs_baseline": round(base_m["mean_ms"] / sol_m["mean_ms"], 2),
        "scaling": scaling,
        "quality_metrics": {
            "topologies_evaluated": len(audit["topology_reports"]),
            "turns_total": cap,
            "turns_processed": audit["transcript_turns_processed"],
            "matches_expected_verdict": (
                audit["transcript_decision"] == debate["expected_verdict"]
            ),
            "recommended_topology": audit["recommended_topology"],
            "total_ungrounded_switches": audit["total_ungrounded_switches"],
            "full_mesh_ungrounded_assimilations": full_mesh_rep[
                "ungrounded_assimilation_count"
            ],
            "recommended_ungrounded_assimilations": rec_rep[
                "ungrounded_assimilation_count"
            ],
            "ungrounded_assimilation_reduction": audit[
                "ungrounded_assimilation_reduction"
            ],
            "evidence_backed_switch_retention": audit[
                "evidence_backed_switch_retention"
            ],
        },
    }


def _benchmark_novelty_calibration(*, runs: int, seed: int) -> dict[str, Any]:
    """Compare canonical negation encoder calibration against bag_of_words baseline."""
    suite = novelty_threshold_calibration.build_compliance_calibration_suite(
        seed=seed, extra_paraphrase_pairs=12
    )
    stream = suite["labeled_stream"]
    scenarios = suite["scenarios"]
    canonical_encoder = novelty_threshold_calibration.make_canonical_encoder()
    tau_grid = (0.55, 0.70, 0.80, 0.90)
    patience_grid = (1, 2, 3)

    def run_canonical_grid() -> dict[str, Any]:
        return novelty_threshold_calibration.calibrate_controller(
            stream,
            scenarios,
            tau_grid=tau_grid,
            patience_grid=patience_grid,
            cap=30,
            encoders={"canonical_negation": canonical_encoder},
        )

    def run_bow_grid() -> dict[str, Any]:
        return novelty_threshold_calibration.calibrate_controller(
            stream,
            scenarios,
            tau_grid=tau_grid,
            patience_grid=patience_grid,
            cap=30,
            encoders={"bag_of_words": bag_of_words},
        )

    canon_m = _measure_callable(run_canonical_grid, runs=runs)
    bow_m = _measure_callable(run_bow_grid, runs=runs)

    canon_best = canon_m["last_result"]["best_overall"]
    bow_best = bow_m["last_result"]["best_overall"]
    if (
        canon_best["novelty_f1"] <= bow_best["novelty_f1"]
        or canon_best["scenario_decision_accuracy"]
        <= bow_best["scenario_decision_accuracy"]
    ):
        raise RuntimeError("novelty_threshold_calibration benchmark sanity check failed")

    # Hold the primary-suite calibrated operating thresholds fixed across stream sizes
    # to isolate EvidencePool scan scaling behavior at a fixed deployment configuration.
    canon_tau = canon_best["tau"]
    bow_tau = bow_best["tau"]
    scale_runs = max(1, min(runs, 10))
    scaling: list[dict[str, Any]] = []
    for extra_pairs in (0, 12, 30):
        sc_suite = novelty_threshold_calibration.build_compliance_calibration_suite(
            seed=seed, extra_paraphrase_pairs=extra_pairs
        )
        sc_stream = sc_suite["labeled_stream"]
        c_s = _measure_callable(
            lambda st=sc_stream, t=canon_tau: novelty_threshold_calibration.evaluate_evidence_stream(
                st, tau=t, encoder=canonical_encoder
            ),
            runs=scale_runs,
        )
        b_s = _measure_callable(
            lambda st=sc_stream, t=bow_tau: novelty_threshold_calibration.evaluate_evidence_stream(
                st, tau=t, encoder=bag_of_words
            ),
            runs=scale_runs,
        )
        scaling.append(
            {
                "stream_items": len(sc_stream),
                "canonical_tau": canon_tau,
                "bow_tau": bow_tau,
                "canonical_mean_ms": c_s["mean_ms"],
                "bow_mean_ms": b_s["mean_ms"],
                "canonical_f1": c_s["last_result"]["f1"],
                "bow_f1": b_s["last_result"]["f1"],
            }
        )

    return {
        "slug": novelty_threshold_calibration.SLUG,
        "runs": runs,
        "seed": seed,
        "workload": f"{len(stream)} labeled facts + {len(scenarios)} debates x 12 (tau, patience) configs",
        "mean_ms": canon_m["mean_ms"],
        "p50_ms": canon_m["p50_ms"],
        "p95_ms": canon_m["p95_ms"],
        "ops_per_sec": canon_m["ops_per_sec"],
        "peak_memory_kb": canon_m["peak_memory_kb"],
        "baseline": {
            "name": "bag_of_words_grid_calibration",
            "mean_ms": bow_m["mean_ms"],
            "p50_ms": bow_m["p50_ms"],
            "p95_ms": bow_m["p95_ms"],
            "ops_per_sec": bow_m["ops_per_sec"],
            "peak_memory_kb": bow_m["peak_memory_kb"],
        },
        "speedup_vs_baseline": round(bow_m["mean_ms"] / canon_m["mean_ms"], 2),
        "scaling": scaling,
        "quality_metrics": {
            "best_tau": canon_tau,
            "best_patience": canon_best["patience"],
            "bow_best_tau": bow_tau,
            "canonical_novelty_f1": canon_best["novelty_f1"],
            "bow_novelty_f1": bow_best["novelty_f1"],
            "f1_gain_over_bow": round(
                canon_best["novelty_f1"] - bow_best["novelty_f1"], 4
            ),
            "canonical_decision_accuracy": canon_best["scenario_decision_accuracy"],
            "bow_decision_accuracy": bow_best["scenario_decision_accuracy"],
            "decision_accuracy_gain_over_bow": round(
                canon_best["scenario_decision_accuracy"]
                - bow_best["scenario_decision_accuracy"],
                4,
            ),
            "canonical_negation_recall": canon_best["negation_recall"],
            "bow_negation_recall": bow_best["negation_recall"],
        },
    }


def run_benchmarks(*, runs: int = 25, seed: int = 42) -> dict[str, Any]:
    """Run all offline use-case benchmarks and return structured results."""
    runs_val = require_int(runs, "runs", min_value=1, max_value=500)
    seed_val = require_int(seed, "seed")
    benchmarks = [
        _benchmark_incident_triage(runs=runs_val, seed=seed_val),
        _benchmark_peer_influence(runs=runs_val, seed=seed_val),
        _benchmark_novelty_calibration(runs=runs_val, seed=seed_val),
    ]
    return {
        "environment": {
            "python_version": platform.python_version(),
            "runs": runs_val,
            "seed": seed_val,
        },
        "benchmarks": benchmarks,
    }


def _format_human(payload: dict[str, Any]) -> str:
    env = payload["environment"]
    lines = [
        f"DISSENT Evidence Controller Benchmarks (Python {env['python_version']}, "
        f"runs={env['runs']}, seed={env['seed']})",
        "=" * 88,
        f"{'Use Case':<30} {'Mean ms':>9} {'P50 ms':>9} {'P95 ms':>9} "
        f"{'Ops/s':>9} {'Peak KB':>9} {'vs Base':>8}",
        "-" * 88,
    ]
    for entry in payload["benchmarks"]:
        lines.append(
            f"{entry['slug']:<30} {entry['mean_ms']:>9.3f} {entry['p50_ms']:>9.3f} "
            f"{entry['p95_ms']:>9.3f} {entry['ops_per_sec']:>9.1f} "
            f"{entry['peak_memory_kb']:>9.2f} {entry['speedup_vs_baseline']:>7.2f}x"
        )
    lines.append("-" * 88)
    for entry in payload["benchmarks"]:
        lines.append(
            f"[{entry['slug']}] baseline={entry['baseline']['name']} "
            f"(mean={entry['baseline']['mean_ms']:.3f} ms) | "
            f"quality={json.dumps(entry['quality_metrics'], sort_keys=True)}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=25,
        help="Timed iterations per benchmark (default: 25, range 1..500).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic integer seed (default: 42).",
    )
    args = parser.parse_args(argv)
    try:
        payload = run_benchmarks(runs=args.runs, seed=args.seed)
    except ValueError as exc:
        parser.error(str(exc))

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(_format_human(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
