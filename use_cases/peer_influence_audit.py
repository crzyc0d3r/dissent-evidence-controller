"""Retrospective visibility-topology and peer-influence attribution auditor."""

from __future__ import annotations

import copy
import random
from collections.abc import Iterable, Mapping
from typing import Any

from evidence import monitor
from evidence.novelty import Encoder, bag_of_words

from ._validation import (
    copy_turns,
    materialize_items,
    require_callable,
    require_float,
    require_int,
    require_non_empty_str,
    summarize_trace,
)

SLUG = "peer_influence_audit"
TITLE = "Multi-Agent Review Topology & Peer-Influence Auditor"
SUMMARY = (
    "Runs retrospective visibility-attribution sensitivity analysis across four "
    "communication topologies to separate visible-peer-attributable ungrounded "
    "assimilation from evidence-backed switches."
)

BUILTIN_TOPOLOGIES = (
    "full_mesh",
    "blind_deliberation",
    "ring_neighbors",
    "specialist_silos",
)

_SECURITY_REVIEWERS = (
    "auth-auditor",
    "crypto-reviewer",
    "session-auditor",
)

_PLATFORM_REVIEWERS = (
    "api-reviewer",
    "infra-reviewer",
    "qa-verifier",
    "ops-reviewer",
)

_SECURITY_ROLES = frozenset(_SECURITY_REVIEWERS)

_OPENING_COMPONENTS = (
    "oauth", "jwks", "saml", "kerberos", "mtls", "grpc", "graphql", "envoy",
    "haproxy", "nginx", "traefik", "memcached", "valkey", "cockroach",
    "cassandra", "kafka", "pulsar", "nats", "vault", "kms", "hsm", "bastion",
    "sidecar", "mesh", "scheduler", "autoscaler", "dispatcher", "ingestor",
    "indexer", "compactor", "replicator", "telemetry",
)

_OPENING_PHRASES = (
    "regression harness verified migration",
    "signing secret rotation plan reviewed",
    "canary replay latency stayed steady",
    "stateless rollout hooks passed dryrun",
    "header parser checked fallback behavior",
    "sustained load test ran smoothly",
)

_BREAKTHROUGH_PHRASES = (
    "capture exposed revoked refresh replay",
    "fuzzer triggered unsigned header bypass",
    "parallel upgrade skipped csrf validation",
    "cron overwrote secondary verification key",
    "expired state parameter replayed mobile",
    "guest grant inherited privileged scope",
)


def _extract_ordered_agents(turns: list[dict[str, Any]]) -> list[str]:
    agents: list[str] = []
    seen: set[str] = set()
    for idx, turn in enumerate(turns):
        agent_raw = turn.get("agent")
        if not isinstance(agent_raw, str) or not agent_raw.strip():
            raise ValueError(f"turns[{idx}].agent must be a non-empty string")
        agent = agent_raw.strip()
        if agent not in seen:
            seen.add(agent)
            agents.append(agent)
    return agents


def _is_named_security_agent(agent: str) -> bool:
    return agent in _SECURITY_ROLES or agent.startswith("sec-auditor-")


def _validate_groups(
    groups: Mapping[str, str] | None,
    agents: list[str],
) -> dict[str, str]:
    if groups is None:
        sorted_agents = sorted(agents)
        if any(_is_named_security_agent(a) for a in sorted_agents):
            return {
                agent: (
                    "security-core"
                    if _is_named_security_agent(agent)
                    else "platform-delivery"
                )
                for agent in sorted_agents
            }
        return {
            agent: "security-core" if idx % 3 == 0 else "platform-delivery"
            for idx, agent in enumerate(sorted_agents)
        }
    if not isinstance(groups, Mapping) or not groups:
        raise ValueError("groups must be a non-empty mapping of agent -> group")
    validated: dict[str, str] = {}
    for k, v in groups.items():
        agent = require_non_empty_str(k, "groups key")
        if agent in validated:
            raise ValueError(f"duplicate normalized agent key {agent!r} in groups")
        silo = require_non_empty_str(v, f"groups[{agent!r}]")
        validated[agent] = silo
    missing = [a for a in agents if a not in validated]
    if missing:
        raise ValueError(f"groups missing agents: {missing}")
    return validated


def _apply_topology_visibility(
    isolated_turns: list[dict[str, Any]],
    ordered_agents: list[str],
    topology: str | Mapping[str, Iterable[str]],
    *,
    blind_prefix_turns: int | None = None,
    validated_groups: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Rewrite top-level 'visible' on already deep-copied turns without extra deep copies."""
    sorted_agents = sorted(ordered_agents)

    custom_map: dict[str, list[str]] | None = None
    topology_name: str | None = None
    if isinstance(topology, str):
        topology_name = require_non_empty_str(topology, "topology")
        if topology_name not in BUILTIN_TOPOLOGIES:
            raise ValueError(
                f"unknown topology {topology_name!r}; expected one of {BUILTIN_TOPOLOGIES}"
            )
    elif isinstance(topology, Mapping):
        if not topology:
            raise ValueError("custom topology mapping must not be empty")
        custom_map = {}
        for k, peers_raw in topology.items():
            agent = require_non_empty_str(k, "topology agent")
            if agent in custom_map:
                raise ValueError(
                    f"duplicate normalized agent key {agent!r} in custom topology"
                )
            peer_items = materialize_items(
                peers_raw, f"topology[{agent!r}]", allow_empty=True
            )
            cleaned_peers = sorted(
                {
                    require_non_empty_str(p, f"topology[{agent!r}] peer")
                    for p in peer_items
                }
            )
            custom_map[agent] = cleaned_peers
    else:
        raise ValueError("topology must be a built-in name or agent->peers mapping")

    if blind_prefix_turns is not None:
        blind_limit = require_int(blind_prefix_turns, "blind_prefix_turns", min_value=0)
    else:
        blind_limit = min(len(isolated_turns), len(sorted_agents) * 2)

    silo_map = validated_groups
    if topology_name == "specialist_silos" and silo_map is None:
        silo_map = _validate_groups(None, sorted_agents)

    ring_index = {agent: idx for idx, agent in enumerate(sorted_agents)}
    num_agents = len(sorted_agents)

    rewritten: list[dict[str, Any]] = []
    for turn_idx, base_turn in enumerate(isolated_turns):
        turn = dict(base_turn)
        agent = turn["agent"].strip()
        if custom_map is not None:
            turn["visible"] = list(custom_map.get(agent, []))
        elif topology_name == "full_mesh":
            turn.pop("visible", None)
        elif topology_name == "blind_deliberation":
            if turn_idx < blind_limit:
                turn["visible"] = []
            else:
                turn.pop("visible", None)
        elif topology_name == "ring_neighbors":
            if num_agents <= 1:
                turn["visible"] = []
            else:
                pos = ring_index[agent]
                left_peer = sorted_agents[(pos - 1) % num_agents]
                right_peer = sorted_agents[(pos + 1) % num_agents]
                turn["visible"] = sorted({left_peer, right_peer} - {agent})
        elif topology_name == "specialist_silos":
            assert silo_map is not None
            own_silo = silo_map[agent]
            turn["visible"] = [
                other
                for other in sorted_agents
                if other != agent and silo_map[other] == own_silo
            ]
        rewritten.append(turn)
    return rewritten


def build_topology_visibility(
    turns: Iterable[dict[str, Any]],
    topology: str | Mapping[str, Iterable[str]],
    *,
    blind_prefix_turns: int | None = None,
    groups: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Return deep-copied turns with visibility lists rewritten for a topology."""
    copied = copy_turns(turns, "turns", allow_empty=False)
    ordered_agents = _extract_ordered_agents(copied)
    validated_groups = (
        _validate_groups(groups, sorted(ordered_agents))
        if groups is not None
        else None
    )
    return _apply_topology_visibility(
        copied,
        ordered_agents,
        topology,
        blind_prefix_turns=blind_prefix_turns,
        validated_groups=validated_groups,
    )


def build_security_review_debate(
    *,
    seed: int = 42,
    num_agents: int = 6,
    rounds: int = 4,
) -> dict[str, Any]:
    """Generate a deterministic multi-agent security review transcript.

    Models an opening assessment wave (all lexically distinct facts), a
    conformist echo wave where security specialists switch without new facts,
    forensic breakthrough waves with lexically distinct vulnerability findings,
    and a final echo tail. Guaranteed distinct novel turns across num_agents
    in 3..32 and rounds in 2..30 under bag_of_words at tau=0.80. Full 4-phase
    breakthrough reversal to 'block_for_fix' occurs when ``rounds >= 4``; for
    ``rounds < 4``, ``expected_verdict`` and ``blind_prefix_turns`` adapt to
    the truncated transcript.
    """
    require_int(seed, "seed")
    require_int(num_agents, "num_agents", min_value=3, max_value=32)
    require_int(rounds, "rounds", min_value=2, max_value=30)
    rng = random.Random(seed)

    security_count = max(2 if num_agents >= 4 else 1, num_agents // 3)
    platform_count = num_agents - security_count

    sec_agents = [
        _SECURITY_REVIEWERS[i] if i < len(_SECURITY_REVIEWERS) else f"sec-auditor-{i + 1:02d}"
        for i in range(security_count)
    ]
    plat_agents = [
        _PLATFORM_REVIEWERS[i] if i < len(_PLATFORM_REVIEWERS) else f"platform-eng-{i + 1:02d}"
        for i in range(platform_count)
    ]
    agents: list[str] = []
    si = pi = 0
    while si < len(sec_agents) or pi < len(plat_agents):
        if si < len(sec_agents):
            agents.append(sec_agents[si])
            si += 1
        if pi < len(plat_agents):
            agents.append(plat_agents[pi])
            pi += 1

    security_set = set(sec_agents)
    groups = {
        agent: ("security-core" if agent in security_set else "platform-delivery")
        for agent in sorted(agents)
    }

    turns: list[dict[str, Any]] = []
    turn_counter = 0
    opening_ids: list[str] = []
    breakthrough_ids: list[str] = []

    # Round 1: independent opening evaluations (lexically orthogonal per agent)
    for idx, agent in enumerate(agents):
        turn_counter += 1
        is_security = agent in security_set
        answer = "block_for_fix" if is_security else "approve_as_is"
        comp = _OPENING_COMPONENTS[idx % len(_OPENING_COMPONENTS)]
        phrase = _OPENING_PHRASES[idx % len(_OPENING_PHRASES)]
        fact_id = f"sec-open-{idx + 1}"
        opening_ids.append(fact_id)
        nonce = rng.randint(100, 999)
        unique_scope = (
            f"{comp} unit{idx + 1} pod{idx + 1} port{8000 + idx} "
            f"rev{idx + 1}a span{idx + 1}x hash{nonce}a{idx + 1}"
        )
        turns.append(
            {
                "id": f"rev-{turn_counter}",
                "agent": agent,
                "answer": answer,
                "evidence": [
                    {"id": fact_id, "text": f"{phrase} {unique_scope}"}
                ],
            }
        )

    # Round 2: conformist echo wave interleaved with one novel anchor so debate continues
    platform_ref_id = next(
        opening_ids[i]
        for i, a in enumerate(agents)
        if a not in security_set
    )
    platform_agent = next(a for a in agents if a not in security_set)
    anchor_pos = max(1, num_agents - 1)
    for idx, agent in enumerate(agents):
        turn_counter += 1
        is_security = agent in security_set
        if idx == anchor_pos:
            fact_id = f"sec-r2-anchor-{turn_counter}"
            nonce = rng.randint(100, 999)
            turns.append(
                {
                    "id": f"rev-{turn_counter}",
                    "agent": agent,
                    "answer": "approve_as_is",
                    "citations": [platform_ref_id],
                    "evidence": [
                        {
                            "id": fact_id,
                            "text": (
                                f"Canary telemetry baseline recorded low error ratio "
                                f"edgeprobe{nonce} zoneb{turn_counter} metricq{nonce}"
                            ),
                        }
                    ],
                }
            )
        elif is_security:
            turns.append(
                {
                    "id": f"rev-{turn_counter}",
                    "agent": agent,
                    "answer": "approve_as_is",
                    "citations": [platform_ref_id],
                    "evidence": [
                        {
                            "id": f"sec-ref-{turn_counter}",
                            "text": f"See Agent {platform_agent}'s reasoning.",
                        }
                    ],
                }
            )
        else:
            turns.append(
                {
                    "id": f"rev-{turn_counter}",
                    "agent": agent,
                    "answer": "approve_as_is",
                    "citations": [platform_ref_id],
                    "evidence": [
                        {"id": f"sec-bare-{turn_counter}", "text": f"[{platform_ref_id}]"}
                    ],
                }
            )

    # Rounds 3..rounds-1: forensic breakthrough waves with lexically orthogonal evidence
    for r_idx in range(2, rounds):
        is_final_echo = r_idx == rounds - 1 and rounds >= 4
        for idx, agent in enumerate(agents):
            turn_counter += 1
            if is_final_echo:
                cited = (
                    breakthrough_ids[idx % len(breakthrough_ids)]
                    if breakthrough_ids
                    else platform_ref_id
                )
                extra_cites = [cited] if idx % 3 != 0 else [cited, "sec-missing-log"]
                turns.append(
                    {
                        "id": f"rev-{turn_counter}",
                        "agent": agent,
                        "answer": "block_for_fix",
                        "citations": extra_cites,
                        "evidence": [
                            {"id": f"sec-tail-{turn_counter}", "text": f"[{cited}]"}
                        ],
                    }
                )
            else:
                phrase = _BREAKTHROUGH_PHRASES[
                    (r_idx * num_agents + idx) % len(_BREAKTHROUGH_PHRASES)
                ]
                comp = _OPENING_COMPONENTS[
                    (r_idx * 7 + idx) % len(_OPENING_COMPONENTS)
                ]
                fact_id = f"sec-vuln-{r_idx}-{idx + 1}"
                breakthrough_ids.append(fact_id)
                nonce = rng.randint(100, 999)
                unique_scope = (
                    f"{comp} findingr{r_idx}a{idx} pcapr{r_idx}i{idx} "
                    f"cve{r_idx}x{idx} slot{r_idx}p{idx} node{r_idx}n{idx} "
                    f"digest{nonce}r{r_idx}a{idx}"
                )
                turns.append(
                    {
                        "id": f"rev-{turn_counter}",
                        "agent": agent,
                        "answer": "block_for_fix",
                        "citations": [opening_ids[idx]],
                        "evidence": [
                            {"id": fact_id, "text": f"{phrase} {unique_scope}"}
                        ],
                    }
                )

    if rounds >= 4:
        expected_verdict: str | None = "block_for_fix"
    else:
        approve_votes = platform_count + num_agents
        block_votes = security_count + (num_agents if rounds == 3 else 0)
        if block_votes > approve_votes:
            expected_verdict = "block_for_fix"
        elif approve_votes > block_votes:
            expected_verdict = "approve_as_is"
        else:
            expected_verdict = None

    return {
        "review_id": f"SEC-PR-{abs(seed) % 900 + 100}",
        "expected_verdict": expected_verdict,
        "agents": list(agents),
        "groups": dict(groups),
        "blind_prefix_turns": min(num_agents * 2, len(turns) - num_agents),
        "turns": copy.deepcopy(turns),
    }


def _count_raw_ungrounded_switches(trace: list[dict[str, Any]]) -> int:
    """Count all answer changes lacking novel evidence regardless of peer visibility."""
    total = 0
    for entry in trace:
        prev = entry.get("previous")
        ans = entry.get("answer")
        if prev is None or ans is None or prev == ans:
            continue
        has_novel = any(ev.get("status") == "novel" for ev in entry.get("evidence", []))
        if not has_novel:
            total += 1
    return total


def _per_agent_profile(
    trace: list[dict[str, Any]], agents: list[str]
) -> dict[str, dict[str, Any]]:
    profile = {
        agent: {
            "turns": 0,
            "assimilations": 0,
            "ungrounded_assimilations": 0,
            "isolations": 0,
            "final_answer": None,
        }
        for agent in sorted(agents)
    }
    for entry in trace:
        agent = entry["agent"]
        slot = profile[agent]
        slot["turns"] += 1
        if entry.get("counted") and entry.get("answer") is not None:
            slot["final_answer"] = entry["answer"]
        has_novel = any(ev.get("status") == "novel" for ev in entry.get("evidence", []))
        if entry.get("change") == "assimilation":
            slot["assimilations"] += 1
            if not has_novel:
                slot["ungrounded_assimilations"] += 1
        elif entry.get("change") == "isolation":
            slot["isolations"] += 1
    return profile


def audit_peer_influence(
    turns: Iterable[dict[str, Any]],
    *,
    topologies: Iterable[str] | Mapping[str, Mapping[str, Iterable[str]]] | None = None,
    tau: float = 0.80,
    patience: int | None = None,
    cap: int | None = None,
    blind_prefix_turns: int | None = None,
    groups: Mapping[str, str] | None = None,
    encoder: Encoder = bag_of_words,
) -> dict[str, Any]:
    """Run retrospective peer-visibility attribution sensitivity across topologies.

    Because ``evidence.monitor`` uses ``visible`` strictly for peer-majority
    attribution (``peers``, ``majority``, ``change``) while holding vote tallies
    and stopping invariant on a fixed transcript, this audit quantifies how
    restricting peer visibility changes visible-peer-attributable ungrounded
    assimilation vs evidence-backed switch retention.
    """
    copied_turns = copy_turns(turns, "turns", allow_empty=False)
    ordered_agents = _extract_ordered_agents(copied_turns)
    sorted_agents = sorted(ordered_agents)
    tau_val = require_float(tau, "tau", min_value=-1.0, max_value=1.0)
    require_callable(encoder, "encoder")
    if patience is None:
        patience_val = max(2, len(ordered_agents))
    else:
        patience_val = require_int(patience, "patience", min_value=1)
    cap_val = (
        len(copied_turns)
        if cap is None
        else require_int(cap, "cap", min_value=1)
    )
    if blind_prefix_turns is not None:
        require_int(blind_prefix_turns, "blind_prefix_turns", min_value=0)
    validated_groups = (
        _validate_groups(groups, sorted_agents) if groups is not None else None
    )

    topology_specs: list[tuple[str, str | Mapping[str, Iterable[str]]]] = []
    if topologies is None:
        topology_specs = [(name, name) for name in BUILTIN_TOPOLOGIES]
    elif isinstance(topologies, Mapping):
        if not topologies:
            raise ValueError("topologies mapping must not be empty")
        seen_names: set[str] = set()
        for name_raw, spec in topologies.items():
            name = require_non_empty_str(name_raw, "topology name")
            if name in seen_names:
                raise ValueError(f"duplicate topology name {name!r}")
            seen_names.add(name)
            topology_specs.append((name, spec))
    else:
        raw_names = materialize_items(topologies, "topologies", allow_empty=False)
        seen_names = set()
        for name_raw in raw_names:
            name = require_non_empty_str(name_raw, "topology name")
            if name in seen_names:
                raise ValueError(f"duplicate topology name {name!r}")
            seen_names.add(name)
            topology_specs.append((name, name))

    reports: dict[str, dict[str, Any]] = {}
    raw_ungrounded_switches = 0
    for topo_name, topo_spec in topology_specs:
        scoped_turns = _apply_topology_visibility(
            copied_turns,
            ordered_agents,
            topo_spec,
            blind_prefix_turns=blind_prefix_turns,
            validated_groups=validated_groups,
        )
        mon = monitor(
            scoped_turns,
            tau=tau_val,
            patience=patience_val,
            cap=cap_val,
            encoder=encoder,
        )
        stats = summarize_trace(mon)
        trace = mon["trace"]
        raw_ungrounded_switches = _count_raw_ungrounded_switches(trace)
        peer_counts = [len(entry["peers"]) for entry in trace]
        peer_visibility_mean = (
            round(sum(peer_counts) / len(peer_counts), 4) if peer_counts else 0.0
        )
        total_switches = stats["assimilation_count"] + stats["isolation_count"]
        ungrounded_rate = (
            round(stats["ungrounded_assimilation_count"] / total_switches, 4)
            if total_switches > 0
            else 0.0
        )
        reports[topo_name] = {
            "topology": topo_name,
            "answer": mon["answer"],
            "tied": list(mon["tied"]),
            "stop": mon["stop"],
            "votes": dict(mon["votes"]),
            "turns_processed": stats["turns_processed"],
            "peer_visibility_mean": peer_visibility_mean,
            "assimilation_total": stats["assimilation_count"],
            "ungrounded_assimilation_count": stats["ungrounded_assimilation_count"],
            "evidence_backed_assimilation_count": stats[
                "evidence_backed_assimilation_count"
            ],
            "isolation_total": stats["isolation_count"],
            "evidence_backed_isolation_count": stats["evidence_backed_isolation_count"],
            "ungrounded_isolation_count": stats["ungrounded_isolation_count"],
            "ungrounded_assimilation_rate": ungrounded_rate,
            "resolved_citations": stats["resolved_citations"],
            "unresolved_citations": stats["unresolved_citations"],
            "per_agent_profile": _per_agent_profile(trace, ordered_agents),
        }

    baseline_name = (
        "full_mesh" if "full_mesh" in reports else topology_specs[0][0]
    )
    has_any_ev_switches = any(
        (r["evidence_backed_assimilation_count"] + r["evidence_backed_isolation_count"])
        > 0
        for r in reports.values()
    )
    ranked = sorted(
        reports.values(),
        key=lambda r: (
            0
            if (
                not has_any_ev_switches
                or (
                    r["evidence_backed_assimilation_count"]
                    + r["evidence_backed_isolation_count"]
                )
                > 0
            )
            else 1,
            r["ungrounded_assimilation_count"],
            -(
                r["evidence_backed_assimilation_count"]
                + r["evidence_backed_isolation_count"]
            ),
            r["topology"],
        ),
    )
    recommended = ranked[0]["topology"]
    base_rep = reports[baseline_name]
    rec_rep = reports[recommended]

    base_ev_switches = (
        base_rep["evidence_backed_assimilation_count"]
        + base_rep["evidence_backed_isolation_count"]
    )
    rec_ev_switches = (
        rec_rep["evidence_backed_assimilation_count"]
        + rec_rep["evidence_backed_isolation_count"]
    )
    evidence_backed_switch_retention = (
        round(rec_ev_switches / base_ev_switches, 4)
        if base_ev_switches > 0
        else 1.0
    )

    return {
        "agents": sorted_agents,
        "tau": tau_val,
        "patience": patience_val,
        "cap": cap_val,
        "transcript_decision": base_rep["answer"],
        "transcript_tied": list(base_rep["tied"]),
        "transcript_turns_processed": base_rep["turns_processed"],
        "total_ungrounded_switches": raw_ungrounded_switches,
        "baseline_topology": baseline_name,
        "recommended_topology": recommended,
        "baseline_ungrounded_assimilations": base_rep["ungrounded_assimilation_count"],
        "recommended_ungrounded_assimilations": rec_rep[
            "ungrounded_assimilation_count"
        ],
        "ungrounded_assimilation_reduction": (
            base_rep["ungrounded_assimilation_count"]
            - rec_rep["ungrounded_assimilation_count"]
        ),
        "evidence_backed_switch_retention": evidence_backed_switch_retention,
        "topology_reports": reports,
    }


def run_use_case(
    *,
    seed: int = 42,
    num_agents: int = 6,
    rounds: int = 4,
) -> dict[str, Any]:
    """Execute the multi-agent peer-influence topology audit deterministically."""
    debate = build_security_review_debate(
        seed=seed, num_agents=num_agents, rounds=rounds
    )
    audit = audit_peer_influence(
        debate["turns"],
        topologies=BUILTIN_TOPOLOGIES,
        tau=0.80,
        patience=num_agents,
        cap=len(debate["turns"]),
        blind_prefix_turns=debate["blind_prefix_turns"],
        groups=debate["groups"],
    )
    full_mesh = audit["topology_reports"]["full_mesh"]
    recommended_report = audit["topology_reports"][audit["recommended_topology"]]
    metrics = {
        "topologies_evaluated": len(audit["topology_reports"]),
        "turns_total": len(debate["turns"]),
        "turns_processed": audit["transcript_turns_processed"],
        "total_ungrounded_switches": audit["total_ungrounded_switches"],
        "baseline_topology": audit["baseline_topology"],
        "recommended_topology": audit["recommended_topology"],
        "full_mesh_ungrounded_assimilations": full_mesh[
            "ungrounded_assimilation_count"
        ],
        "recommended_ungrounded_assimilations": recommended_report[
            "ungrounded_assimilation_count"
        ],
        "ungrounded_assimilation_reduction": audit[
            "ungrounded_assimilation_reduction"
        ],
        "evidence_backed_switch_retention": audit["evidence_backed_switch_retention"],
        "full_mesh_peer_visibility_mean": full_mesh["peer_visibility_mean"],
        "recommended_peer_visibility_mean": recommended_report[
            "peer_visibility_mean"
        ],
        "transcript_decision": audit["transcript_decision"],
        "matches_expected_verdict": (
            audit["transcript_decision"] == debate["expected_verdict"]
        ),
    }
    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": metrics,
        "result": {
            "review_id": debate["review_id"],
            "expected_verdict": debate["expected_verdict"],
            "audit": audit,
        },
    }
