"""Comprehensive offline unit tests for practical use cases, benchmarks, and core hardening."""

from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
import unittest
from pathlib import Path
from types import MappingProxyType

from benchmarks import bench_use_cases
from evidence import monitor
from evidence.novelty import EvidencePool, bag_of_words, cosine
from use_cases import (
    incident_triage_guard,
    list_use_cases,
    novelty_threshold_calibration,
    peer_influence_audit,
    run_all_use_cases,
)
from use_cases._validation import copy_turns

REPO_ROOT = Path(__file__).resolve().parent.parent


def _offline_env(**extra: str) -> dict[str, str]:
    env = dict(os.environ)
    for key in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "AZURE_OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
    ):
        env.pop(key, None)
    env["PYTHONUTF8"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(extra)
    return env


class CoreHardeningTests(unittest.TestCase):
    def test_evidence_pool_rejects_bool_non_numeric_tau_and_bad_encoder(self):
        for bad_tau in (True, False, "0.5", None, float("inf"), float("-inf"), float("nan")):
            with self.assertRaises(ValueError):
                EvidencePool(bad_tau)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            EvidencePool(0.8, encoder="not-callable")  # type: ignore[arg-type]

    def test_monitor_rejects_string_mapping_and_none_turns(self):
        for bad_turns in ("", "turns", b"turns", {}, {"id": "1"}, None, 123):
            with self.assertRaises(ValueError):
                monitor(bad_turns)  # type: ignore[arg-type]

    def test_cosine_and_encoder_reject_zero_norm_and_bool_weights(self):
        with self.assertRaises(ValueError):
            cosine({}, {})
        with self.assertRaises(ValueError):
            cosine({"a": 1e-200}, {"a": 1e-200})
        with self.assertRaises(ValueError):
            cosine({"a": True}, {"a": True})  # type: ignore[dict-item]
        pool_bool = EvidencePool(0.8, encoder=lambda _: {"w": True})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            pool_bool.observe([{"id": "e1", "text": "Valid fact"}])
        pool_non_map = EvidencePool(0.8, encoder=lambda _: ["not", "mapping"])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            pool_non_map.observe([{"id": "e1", "text": "Valid fact"}])


class IncidentTriageGuardTests(unittest.TestCase):
    def test_default_scenario_prevents_false_consensus_and_beats_bow(self):
        out = incident_triage_guard.run_use_case(seed=42)
        self.assertEqual(out["slug"], "incident_triage_guard")
        metrics = out["metrics"]
        self.assertEqual(metrics["controlled_decision"], "rollback_checkout_v42")
        self.assertEqual(metrics["uncontrolled_decision"], "failover_us_east")
        self.assertTrue(metrics["false_consensus_prevented"])
        self.assertEqual(metrics["stop_reason"], "collapse")
        self.assertEqual(metrics["turns_total"], 13)
        self.assertEqual(metrics["turns_processed"], 7)
        self.assertEqual(metrics["turns_saved"], 6)
        self.assertEqual(metrics["novel_facts_count"], 5)
        self.assertEqual(metrics["repeat_facts_count"], 1)
        self.assertEqual(metrics["reference_only_count"], 1)
        self.assertEqual(metrics["resolved_citations"], 6)
        self.assertEqual(metrics["unresolved_citations"], 1)
        self.assertEqual(metrics["controlled_assimilation_count"], 0)
        self.assertEqual(metrics["uncontrolled_assimilation_count"], 2)
        # Telemetry encoder outperforms plain bag_of_words on alert-wrapped & filler echoes
        self.assertEqual(metrics["bow_controlled_decision"], "failover_us_east")
        self.assertEqual(metrics["bow_turns_saved"], 3)

        ev = out["result"]["evaluation"]
        self.assertEqual(
            ev["controlled_votes"],
            {"rollback_checkout_v42": 4, "failover_us_east": 2},
        )
        self.assertEqual(
            ev["uncontrolled_votes"],
            {"rollback_checkout_v42": 4, "failover_us_east": 9},
        )
        self.assertEqual(ev["collapse_turn_id"], "inc-7")
        self.assertFalse(ev["controlled_trace"][-1]["counted"])
        self.assertTrue(ev["controlled_trace"][-2]["counted"])
        self.assertEqual(ev["controlled_trace"][-1]["change"], "isolation")
        self.assertTrue(ev["decision_changed_by_stopping"])
        self.assertTrue(ev["controlled_matches_expected"])
        self.assertFalse(ev["uncontrolled_matches_expected"])

    def test_telemetry_encoder_domain_weights_structured_tags_and_fallback(self):
        # Verify structured kv:, http:, build:, and boosted telemetry keyword weights
        structured_vec = incident_triage_guard.telemetry_feature_encoder(
            "service=checkout status=504 build=v42 gateway timeout banner"
        )
        self.assertEqual(structured_vec["kv:service=checkout"], 2.0)
        self.assertEqual(structured_vec["kv:status=504"], 2.0)
        self.assertEqual(structured_vec["kv:build=v42"], 2.0)
        self.assertEqual(structured_vec["http:504"], 2.0)
        self.assertEqual(structured_vec["build:v42"], 2.0)
        self.assertEqual(structured_vec["tok:gateway"], 1.5)
        self.assertEqual(structured_vec["tok:timeout"], 1.5)
        self.assertEqual(structured_vec["tok:banner"], 1.0)

        # Non-filler alert wrapper relies on domain/structured weighting to stay >= 0.80
        base = "Edge gateway status=504 errors on region=us-east ingress"
        alert_wrapped = (
            "Dashboard alert panel monitoring banner already flagged "
            "edge gateway status=504 errors on region=us-east ingress"
        )
        tel_sim = cosine(
            incident_triage_guard.telemetry_feature_encoder(base),
            incident_triage_guard.telemetry_feature_encoder(alert_wrapped),
        )
        bow_sim = cosine(bag_of_words(base), bag_of_words(alert_wrapped))
        self.assertGreaterEqual(tel_sim, 0.88)
        self.assertLess(bow_sim, 0.80)

        # Pure filler prefix collapses to exact 1.0 similarity
        filler_padded = (
            "Echoing previously mentioned summary further observing same remark "
            "we also repeat that edge gateway status=504 errors on region=us-east ingress"
        )
        self.assertAlmostEqual(
            cosine(
                incident_triage_guard.telemetry_feature_encoder(base),
                incident_triage_guard.telemetry_feature_encoder(filler_padded),
            ),
            1.0,
            places=6,
        )

        # Filler-only text falls back to non-empty bag_of_words vector
        fallback_vec = incident_triage_guard.telemetry_feature_encoder("the same again")
        self.assertEqual(fallback_vec, {"the": 1, "same": 1, "again": 1})
        self.assertEqual(incident_triage_guard.telemetry_feature_encoder("   "), {})

    def test_boundary_single_turn_cap_ties_and_generator_inputs(self):
        single = [
            {
                "id": "only-1",
                "agent": "ops",
                "answer": "rollback",
                "evidence": [{"id": "e1", "text": "Error spike on checkout v9"}],
            }
        ]
        res_list = incident_triage_guard.evaluate_incident_triage(
            single, expected_action="rollback", tau=0.8, patience=2, cap=1
        )
        res_gen = incident_triage_guard.evaluate_incident_triage(
            (t for t in single), expected_action="rollback", tau=0.8, patience=2, cap=1
        )
        self.assertEqual(res_list, res_gen)
        self.assertEqual(res_list["stop_reason"], "cap")
        self.assertEqual(res_list["controlled_decision"], "rollback")
        self.assertEqual(res_list["turns_saved"], 0)
        self.assertFalse(res_list["false_consensus_prevented"])

        full = incident_triage_guard.build_incident_triage_transcript(
            seed=42, echo_tail_turns=4
        )
        capped = incident_triage_guard.evaluate_incident_triage(
            full["turns"], cap=3, patience=2
        )
        self.assertEqual(capped["turns_total"], 3)
        self.assertEqual(capped["turns_processed"], 3)
        self.assertEqual(capped["stop_reason"], "cap")
        self.assertIsNone(capped["false_consensus_prevented"])

        tie_turns = [
            {
                "id": "m1",
                "agent": "a1",
                "answer": "rollback",
                "evidence": [{"id": "e1", "text": "Primary cache miss spike"}],
            },
            {
                "id": "m2",
                "agent": "a2",
                "answer": "failover",
                "evidence": [{"id": "e2", "text": "Regional BGP route flap"}],
            },
            {
                "id": "m3",
                "agent": "a3",
                "answer": None,
                "evidence": [{"id": "e3", "text": "   "}],
            },
        ]
        tie_res = incident_triage_guard.evaluate_incident_triage(
            tie_turns, expected_action="rollback", patience=3
        )
        self.assertIsNone(tie_res["controlled_decision"])
        self.assertEqual(tie_res["controlled_tied"], ["failover", "rollback"])
        self.assertEqual(tie_res["controlled_stats"]["malformed_evidence_count"], 1)
        self.assertFalse(tie_res["controlled_matches_expected"])
        self.assertFalse(tie_res["false_consensus_prevented"])

        # Stopping that shrinks a tie set (['A', 'B', 'C'] -> ['A', 'B']) flags decision change
        tie_shrink = [
            {"id": "t1", "agent": "a", "answer": "A", "evidence": [{"id": "e1", "text": "Alpha kernel panic"}]},
            {"id": "t2", "agent": "b", "answer": "B", "evidence": [{"id": "e2", "text": "Beta network partition"}]},
            {"id": "t3", "agent": "c", "answer": "C", "evidence": []},
        ]
        shrink_res = incident_triage_guard.evaluate_incident_triage(tie_shrink, patience=1)
        self.assertEqual(shrink_res["controlled_tied"], ["A", "B"])
        self.assertEqual(shrink_res["uncontrolled_tied"], ["A", "B", "C"])
        self.assertTrue(shrink_res["decision_changed_by_stopping"])

    def test_deep_copy_isolation_and_no_state_leakage(self):
        scenario = incident_triage_guard.build_incident_triage_transcript(
            seed=7, echo_tail_turns=4
        )
        turns_before = copy.deepcopy(scenario["turns"])
        res1 = incident_triage_guard.evaluate_incident_triage(
            scenario["turns"], expected_action=scenario["expected_action"]
        )
        self.assertEqual(scenario["turns"], turns_before)
        scenario["turns"][0]["evidence"][0]["text"] = "MUTATED CALLER INPUT"
        res1["controlled_trace"][0]["evidence"][0]["status"] = "CORRUPTED"
        res1["controlled_votes"]["injected"] = 999
        res1["accepted_facts"].append("injected")

        res2 = incident_triage_guard.evaluate_incident_triage(
            turns_before, expected_action=scenario["expected_action"]
        )
        self.assertEqual(res2["controlled_trace"][0]["evidence"][0]["status"], "novel")
        self.assertNotIn("injected", res2["controlled_votes"])
        self.assertEqual(len(res2["accepted_facts"]), 5)

    def test_invalid_inputs_rejected(self):
        valid_turns = incident_triage_guard.build_incident_triage_transcript(
            seed=1, echo_tail_turns=2
        )["turns"]
        for bad_turns in ([], "not-turns", {}, None, [123]):
            with self.assertRaises(ValueError):
                incident_triage_guard.evaluate_incident_triage(bad_turns)  # type: ignore[arg-type]
        for kwargs in (
            {"tau": True},
            {"tau": float("nan")},
            {"tau": float("inf")},
            {"tau": 1.01},
            {"tau": -1.01},
            {"patience": 0},
            {"patience": -1},
            {"patience": True},
            {"cap": 0},
            {"cap": False},
            {"use_domain_encoder": 1},
            {"expected_action": "   "},
            {"expected_action": ["rollback"]},
        ):
            with self.assertRaises(ValueError, msg=f"failed to reject {kwargs}"):
                incident_triage_guard.evaluate_incident_triage(valid_turns, **kwargs)  # type: ignore[arg-type]

        dup_turns = [valid_turns[0], copy.deepcopy(valid_turns[0])]
        with self.assertRaises(ValueError):
            incident_triage_guard.evaluate_incident_triage(dup_turns)
        unhashable_turn = [{"id": ["bad"], "agent": "ops", "answer": "x", "evidence": []}]
        with self.assertRaises(ValueError):
            incident_triage_guard.evaluate_incident_triage(unhashable_turn)
        with self.assertRaises(ValueError):
            incident_triage_guard.build_incident_triage_transcript(seed=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            incident_triage_guard.build_incident_triage_transcript(echo_tail_turns=-1)


class PeerInfluenceAuditTests(unittest.TestCase):
    def test_default_audit_differentiates_all_four_topologies(self):
        out = peer_influence_audit.run_use_case(seed=42, num_agents=6, rounds=4)
        self.assertEqual(out["slug"], "peer_influence_audit")
        metrics = out["metrics"]
        self.assertEqual(metrics["topologies_evaluated"], 4)
        self.assertEqual(metrics["turns_total"], 24)
        self.assertEqual(metrics["turns_processed"], 24)
        self.assertEqual(metrics["total_ungrounded_switches"], 2)
        self.assertEqual(metrics["baseline_topology"], "full_mesh")
        self.assertEqual(metrics["recommended_topology"], "blind_deliberation")
        self.assertEqual(metrics["full_mesh_ungrounded_assimilations"], 2)
        self.assertEqual(metrics["recommended_ungrounded_assimilations"], 0)
        self.assertEqual(metrics["ungrounded_assimilation_reduction"], 2)
        self.assertAlmostEqual(metrics["evidence_backed_switch_retention"], 1.0, places=4)
        self.assertAlmostEqual(metrics["full_mesh_peer_visibility_mean"], 4.375, places=4)
        self.assertAlmostEqual(metrics["recommended_peer_visibility_mean"], 2.5, places=4)
        self.assertEqual(metrics["transcript_decision"], "block_for_fix")
        self.assertTrue(metrics["matches_expected_verdict"])

        reports = out["result"]["audit"]["topology_reports"]
        self.assertEqual(reports["full_mesh"]["ungrounded_assimilation_count"], 2)
        self.assertEqual(reports["full_mesh"]["evidence_backed_assimilation_count"], 3)
        self.assertEqual(reports["full_mesh"]["isolation_total"], 3)

        self.assertEqual(reports["blind_deliberation"]["ungrounded_assimilation_count"], 0)
        self.assertEqual(reports["blind_deliberation"]["evidence_backed_assimilation_count"], 3)
        self.assertEqual(reports["blind_deliberation"]["isolation_total"], 3)

        self.assertEqual(reports["ring_neighbors"]["ungrounded_assimilation_count"], 1)
        self.assertEqual(reports["ring_neighbors"]["evidence_backed_assimilation_count"], 1)
        self.assertAlmostEqual(reports["ring_neighbors"]["peer_visibility_mean"], 1.75, places=4)

        self.assertEqual(reports["specialist_silos"]["ungrounded_assimilation_count"], 1)
        self.assertEqual(reports["specialist_silos"]["evidence_backed_assimilation_count"], 3)
        self.assertEqual(reports["specialist_silos"]["isolation_total"], 4)
        self.assertEqual(reports["specialist_silos"]["ungrounded_isolation_count"], 1)
        self.assertEqual(reports["full_mesh"]["unresolved_citations"], 2)

    def test_large_panel_and_multi_round_scaling_stays_novel_and_accurate(self):
        # Regression test: num_agents >= 7 and rounds >= 5 must never collapse early on template repeats
        for num_agents, rounds in ((6, 5), (8, 5), (12, 6), (20, 4)):
            debate = peer_influence_audit.build_security_review_debate(
                seed=42, num_agents=num_agents, rounds=rounds
            )
            # Security roles align cleanly with group assignment and default groups=None
            self.assertEqual(debate["groups"]["auth-auditor"], "security-core")
            self.assertEqual(debate["groups"]["api-reviewer"], "platform-delivery")
            for agent_name, group_name in debate["groups"].items():
                if agent_name.startswith("sec-auditor-"):
                    self.assertEqual(group_name, "security-core")
            default_group_audit = peer_influence_audit.audit_peer_influence(
                debate["turns"],
                topologies=("specialist_silos",),
                patience=num_agents,
                groups=None,
            )
            explicit_group_audit = peer_influence_audit.audit_peer_influence(
                debate["turns"],
                topologies=("specialist_silos",),
                patience=num_agents,
                groups=debate["groups"],
            )
            self.assertEqual(default_group_audit, explicit_group_audit)

            out = peer_influence_audit.run_use_case(
                seed=42, num_agents=num_agents, rounds=rounds
            )
            m = out["metrics"]
            reps = out["result"]["audit"]["topology_reports"]
            self.assertEqual(m["turns_processed"], num_agents * rounds)
            self.assertEqual(m["transcript_decision"], "block_for_fix")
            self.assertTrue(m["matches_expected_verdict"])
            self.assertEqual(m["recommended_topology"], "blind_deliberation")
            self.assertGreater(m["ungrounded_assimilation_reduction"], 0)
            self.assertGreater(reps["blind_deliberation"]["peer_visibility_mean"], 0.0)
            self.assertGreater(
                reps["full_mesh"]["evidence_backed_assimilation_count"], 0
            )

        # Truncated rounds < 4 keep expected_verdict and blind_prefix_turns consistent
        for na, nr in ((4, 2), (6, 2), (4, 3), (6, 3)):
            short_out = peer_influence_audit.run_use_case(
                seed=42, num_agents=na, rounds=nr
            )
            self.assertTrue(short_out["metrics"]["matches_expected_verdict"])
            self.assertGreater(
                short_out["result"]["audit"]["topology_reports"]["blind_deliberation"][
                    "peer_visibility_mean"
                ],
                0.0,
            )

    def test_custom_topology_all_tie_and_visibility_rewriting(self):
        turns = [
            {"id": "1", "agent": "a", "answer": "Y", "evidence": [{"id": "f1", "text": "Alpha log"}]},
            {"id": "2", "agent": "b", "answer": "N", "evidence": [{"id": "f2", "text": "Beta metric"}]},
            {"id": "3", "agent": "c", "answer": "N", "evidence": [{"id": "f3", "text": "Gamma trace"}]},
            {"id": "4", "agent": "a", "answer": "N", "evidence": []},
        ]
        custom = {
            "see_all": {"a": ["b", "c"], "b": ["a", "c"], "c": ["a", "b"]},
            "blind": {"a": [], "b": [], "c": []},
        }
        res_list = peer_influence_audit.audit_peer_influence(
            turns, topologies=custom, patience=5
        )
        res_gen = peer_influence_audit.audit_peer_influence(
            (t for t in turns), topologies=custom, patience=5
        )
        self.assertEqual(res_list, res_gen)
        self.assertEqual(
            res_list["topology_reports"]["see_all"]["ungrounded_assimilation_count"], 1
        )
        self.assertEqual(
            res_list["topology_reports"]["blind"]["ungrounded_assimilation_count"], 0
        )
        self.assertEqual(res_list["recommended_topology"], "blind")
        self.assertEqual(res_list["ungrounded_assimilation_reduction"], 1)
        self.assertEqual(res_list["total_ungrounded_switches"], 1)

        # All-tie transcript preserves None distinctly (never coerced to string 'None')
        tie_turns = [
            {"id": "1", "agent": "a", "answer": "Y", "evidence": [{"id": "f1", "text": "Alpha log"}]},
            {"id": "2", "agent": "b", "answer": "N", "evidence": [{"id": "f2", "text": "Beta metric"}]},
        ]
        tie_audit = peer_influence_audit.audit_peer_influence(tie_turns, patience=5)
        self.assertIsNone(tie_audit["transcript_decision"])
        self.assertEqual(tie_audit["transcript_tied"], ["N", "Y"])
        self.assertNotIn("decision_consensus_across_topologies", tie_audit)

        # Single-agent edge case for ring_neighbors produces empty visible list
        single_turn = [{"id": "solo-1", "agent": "solo", "answer": "Y", "evidence": []}]
        ring_solo = peer_influence_audit.build_topology_visibility(
            single_turn, "ring_neighbors"
        )
        self.assertEqual(ring_solo[0]["visible"], [])
        self.assertNotIn("visible", single_turn[0])

        # Exact ring_neighbors and specialist_silos visibility lists on 4 agents
        four = [
            {"id": str(i), "agent": name, "answer": "Y", "evidence": []}
            for i, name in enumerate(("a", "b", "c", "d"), 1)
        ]
        ring_4 = peer_influence_audit.build_topology_visibility(four, "ring_neighbors")
        self.assertEqual(ring_4[0]["visible"], ["b", "d"])
        self.assertEqual(ring_4[1]["visible"], ["a", "c"])
        silo_4 = peer_influence_audit.build_topology_visibility(
            four, "specialist_silos", groups={"a": "g1", "b": "g1", "c": "g2", "d": "g2"}
        )
        self.assertEqual(silo_4[0]["visible"], ["b"])
        self.assertEqual(silo_4[2]["visible"], ["d"])

        # Zero-visibility totally_blind topology must not beat a topology retaining evidence-backed switches
        full_debate = peer_influence_audit.build_security_review_debate(
            seed=42, num_agents=6, rounds=4
        )
        all_agents = full_debate["agents"]
        custom_with_blind = {
            "full_mesh_custom": {a: [p for p in all_agents if p != a] for a in all_agents},
            "totally_blind": {a: [] for a in all_agents},
        }
        blind_check = peer_influence_audit.audit_peer_influence(
            full_debate["turns"], topologies=custom_with_blind, patience=6
        )
        self.assertEqual(blind_check["recommended_topology"], "full_mesh_custom")
        self.assertGreater(blind_check["evidence_backed_switch_retention"], 0.0)

    def test_deep_copy_isolation_across_topology_rewrites(self):
        debate = peer_influence_audit.build_security_review_debate(
            seed=11, num_agents=4, rounds=3
        )
        original_turns = copy.deepcopy(debate["turns"])
        original_groups = copy.deepcopy(debate["groups"])

        # Direct copy_turns and build_topology_visibility nested mutation isolation
        copied = copy_turns(debate["turns"])
        copied[0]["evidence"][0]["text"] = "LEAKED_FROM_COPY_TURNS"
        self.assertEqual(debate["turns"], original_turns)

        rewritten = peer_influence_audit.build_topology_visibility(
            debate["turns"], "ring_neighbors"
        )
        rewritten[0]["evidence"][0]["text"] = "LEAKED_FROM_TOPOLOGY_REWRITE"
        rewritten[0].setdefault("citations", []).append("LEAKED_CITATION")
        self.assertEqual(debate["turns"], original_turns)

        audit1 = peer_influence_audit.audit_peer_influence(
            debate["turns"],
            topologies=peer_influence_audit.BUILTIN_TOPOLOGIES,
            groups=debate["groups"],
            blind_prefix_turns=debate["blind_prefix_turns"],
        )
        self.assertEqual(debate["turns"], original_turns)
        self.assertEqual(debate["groups"], original_groups)

        audit1["topology_reports"]["full_mesh"]["per_agent_profile"]["auth-auditor"][
            "turns"
        ] = -999
        audit1["topology_reports"]["full_mesh"]["votes"]["tampered"] = 42

        audit2 = peer_influence_audit.audit_peer_influence(
            original_turns,
            topologies=peer_influence_audit.BUILTIN_TOPOLOGIES,
            groups=original_groups,
            blind_prefix_turns=debate["blind_prefix_turns"],
        )
        self.assertGreater(
            audit2["topology_reports"]["full_mesh"]["per_agent_profile"]["auth-auditor"][
                "turns"
            ],
            0,
        )
        self.assertNotIn("tampered", audit2["topology_reports"]["full_mesh"]["votes"])

    def test_invalid_inputs_rejected(self):
        debate = peer_influence_audit.build_security_review_debate(
            seed=42, num_agents=3, rounds=2
        )
        turns = debate["turns"]
        for bad_kwargs in (
            {"topologies": []},
            {"topologies": {}},
            {"topologies": ["unknown_topo"]},
            {"topologies": ["full_mesh", "full_mesh"]},
            {"topologies": [["unhashable"]]},
            {"tau": True},
            {"tau": float("nan")},
            {"patience": 0},
            {"patience": False},
            {"cap": -2},
            {"blind_prefix_turns": -1},
            {"blind_prefix_turns": True},
            {"groups": {}},
            {"topologies": ["full_mesh"], "groups": {}},
            {"groups": {"auth-auditor": "only-one-agent"}},
            {
                "groups": {
                    "auth-auditor": "g1",
                    " auth-auditor ": "g2",
                    "api-reviewer": "g1",
                    "crypto-reviewer": "g1",
                }
            },
            {"topologies": {"dup_custom": {"a": ["b"], " a ": ["c"]}}},
            {"encoder": 123},
        ):
            with self.assertRaises(ValueError, msg=f"failed to reject {bad_kwargs}"):
                peer_influence_audit.audit_peer_influence(turns, **bad_kwargs)  # type: ignore[arg-type]

        with self.assertRaises(ValueError):
            peer_influence_audit.build_security_review_debate(num_agents=2)
        with self.assertRaises(ValueError):
            peer_influence_audit.build_security_review_debate(rounds=1)
        with self.assertRaises(ValueError):
            peer_influence_audit.build_security_review_debate(seed=False)  # type: ignore[arg-type]


class NoveltyThresholdCalibrationTests(unittest.TestCase):
    def test_canonical_encoder_resolves_negations_contractions_and_synonyms(self):
        enc = novelty_threshold_calibration.make_canonical_encoder()
        pos = "Backup encryption at rest is enabled across customer storage buckets"
        neg = "Backup encryption at rest is not enabled across customer storage buckets"
        neg_contraction = (
            "Backup encryption at rest isn't enabled across customer storage buckets"
        )
        self.assertGreater(cosine(bag_of_words(pos), bag_of_words(neg)), 0.90)
        self.assertLess(cosine(enc(pos), enc(neg)), 0.55)
        self.assertLess(cosine(enc(pos), enc(neg_contraction)), 0.55)

        # Verify additional contractions (doesn't, didn't, can't, won't)
        self.assertLess(
            cosine(
                enc("Vendor stores payroll records inside Frankfurt servers"),
                enc("Vendor doesn't store payroll records inside Frankfurt servers"),
            ),
            0.55,
        )
        self.assertLess(
            cosine(
                enc("Automated key rotation completed cleanly for certificates"),
                enc("Automated key rotation didn't complete cleanly for certificates"),
            ),
            0.55,
        )

        base = "Quarterly penetration test failed authentication checks on billing portal"
        para = "Quarterly pentest unsuccessful on auth verification for billing portal"
        self.assertLess(cosine(bag_of_words(base), bag_of_words(para)), 0.50)
        self.assertGreater(cosine(enc(base), enc(para)), 0.85)

        # Bigram emission and word-order sensitivity
        v_ab = enc("admin grants root")
        v_ba = enc("root grants admin")
        self.assertIn("bi:pos:admin|pos:grants", v_ab)
        self.assertIn("bi:pos:grants|pos:root", v_ab)
        self.assertLess(cosine(v_ab, v_ba), 0.85)

        # Configurable negation_window scoping (0 vs 1 vs 3)
        enc_w0 = novelty_threshold_calibration.make_canonical_encoder(negation_window=0)
        enc_w1 = novelty_threshold_calibration.make_canonical_encoder(negation_window=1)
        enc_w3 = novelty_threshold_calibration.make_canonical_encoder(negation_window=3)
        neg_sample = "Backup encryption is not enabled for customer storage buckets"
        pos_sample = "Backup encryption is enabled for customer storage buckets"
        neg_keys_0 = [k for k in enc_w0(neg_sample) if k.startswith("neg:")]
        neg_keys_1 = [k for k in enc_w1(neg_sample) if k.startswith("neg:")]
        neg_keys_3 = [k for k in enc_w3(neg_sample) if k.startswith("neg:")]
        self.assertEqual(neg_keys_0, [])
        self.assertEqual(neg_keys_1, ["neg:enabled"])
        self.assertEqual(len(neg_keys_3), 3)
        c0 = cosine(enc_w0(pos_sample), enc_w0(neg_sample))
        c1 = cosine(enc_w1(pos_sample), enc_w1(neg_sample))
        c3 = cosine(enc_w3(pos_sample), enc_w3(neg_sample))
        self.assertGreater(c0, 0.85)
        self.assertGreater(c0, c1)
        self.assertGreater(c1, c3)

        # Non-ASCII Unicode facts encode cleanly under EvidencePool
        uni_pool = EvidencePool(0.8, encoder=enc)
        uni_obs = uni_pool.observe(
            [
                {"id": "u1", "text": "\u65e5\u672c\u8a9e\u30c6\u30b9\u30c8"},
                {"id": "u2", "text": "M\u00fcnchen audit"},
            ]
        )
        self.assertEqual([r["status"] for r in uni_obs], ["novel", "novel"])

        # DEFAULT_SYNONYMS is immutable at module scope
        with self.assertRaises(TypeError):
            novelty_threshold_calibration.DEFAULT_SYNONYMS["new"] = "val"  # type: ignore[index]

        # Duplicate normalized synonym keys rejected
        with self.assertRaises(ValueError):
            novelty_threshold_calibration.make_canonical_encoder(
                {"auth": "authentication", " AUTH ": "login"}
            )

        # Mutating caller synonyms dict after factory creation must not leak
        custom_syns = {"pentest": "penetration"}
        custom_enc = novelty_threshold_calibration.make_canonical_encoder(custom_syns)
        before = custom_enc("pentest report")
        custom_syns["pentest"] = "mutated"
        after = custom_enc("pentest report")
        self.assertEqual(before, after)
        self.assertIn("pos:penetration", after)

    def test_default_calibration_beats_bow_on_stream_and_debates(self):
        out = novelty_threshold_calibration.run_use_case(seed=42)
        self.assertEqual(out["slug"], "novelty_threshold_calibration")
        metrics = out["metrics"]
        self.assertEqual(metrics["configs_evaluated"], 24)
        self.assertEqual(metrics["best_encoder"], "canonical_negation")
        self.assertEqual(metrics["best_tau"], 0.7)
        self.assertEqual(metrics["best_patience"], 2)
        self.assertEqual(metrics["best_novelty_f1"], 1.0)
        self.assertEqual(metrics["best_decision_accuracy"], 1.0)
        self.assertEqual(metrics["best_negation_recall"], 1.0)
        self.assertEqual(metrics["best_paraphrase_rejection_rate"], 1.0)
        self.assertAlmostEqual(metrics["bow_best_novelty_f1"], 0.7692, places=4)
        self.assertAlmostEqual(metrics["bow_best_decision_accuracy"], 0.5, places=4)
        self.assertAlmostEqual(metrics["f1_gain_over_bow"], 0.2308, places=4)
        self.assertAlmostEqual(metrics["decision_accuracy_gain_over_bow"], 0.5, places=4)

        cal = out["result"]["calibration"]
        row_055 = next(
            r
            for r in cal["grid_results"]
            if r["encoder"] == "canonical_negation"
            and r["tau"] == 0.55
            and r["patience"] == 2
        )
        row_070 = next(
            r
            for r in cal["grid_results"]
            if r["encoder"] == "canonical_negation"
            and r["tau"] == 0.70
            and r["patience"] == 2
        )
        self.assertLess(row_055["novelty_recall"], row_070["novelty_recall"])
        self.assertEqual(row_070["novelty_f1"], 1.0)

    def test_evidence_stream_threshold_equality_and_generator_inputs(self):
        items = [
            {"id": "i1", "text": "Alpha service", "expected_status": "novel"},
            {"id": "i2", "text": "Beta service", "expected_status": "repeat"},
        ]
        at_eq = novelty_threshold_calibration.evaluate_evidence_stream(
            (x for x in items), tau=0.5, encoder=bag_of_words
        )
        self.assertEqual(at_eq["details"][1]["similarity"], 0.5)
        self.assertEqual(at_eq["details"][1]["actual_status"], "repeat")
        self.assertEqual(at_eq["f1"], 1.0)

        above_eq = novelty_threshold_calibration.evaluate_evidence_stream(
            items, tau=0.51, encoder=bag_of_words
        )
        self.assertEqual(above_eq["details"][1]["actual_status"], "novel")
        self.assertEqual(above_eq["false_positives"], 1)

    def test_deep_copy_isolation_internal_aliasing_and_invalid_inputs(self):
        suite = novelty_threshold_calibration.build_compliance_calibration_suite(seed=42)
        orig_stream = copy.deepcopy(suite["labeled_stream"])
        orig_scenarios = copy.deepcopy(suite["scenarios"])

        cal1 = novelty_threshold_calibration.calibrate_controller(
            (x for x in suite["labeled_stream"]),
            (s for s in suite["scenarios"]),
            tau_grid=(0.7, 0.7),
            patience_grid=(2, 2),
        )
        self.assertEqual(suite["labeled_stream"], orig_stream)
        self.assertEqual(suite["scenarios"], orig_scenarios)
        self.assertEqual(cal1["tau_grid"], [0.7])
        self.assertEqual(cal1["patience_grid"], [2])

        # Mutate best_overall and verify ZERO internal aliasing into best_per_encoder or grid_results
        cal1["best_overall"]["scenario_outcomes"][0]["answer"] = "CORRUPTED"
        cal1["best_overall"]["novelty_f1"] = -99.0
        canon_grid_row = next(
            r for r in cal1["grid_results"] if r["encoder"] == "canonical_negation"
        )
        self.assertEqual(
            cal1["best_per_encoder"]["canonical_negation"]["scenario_outcomes"][0]["answer"],
            "non_compliant",
        )
        self.assertEqual(
            canon_grid_row["scenario_outcomes"][0]["answer"], "non_compliant"
        )
        self.assertEqual(canon_grid_row["novelty_f1"], 1.0)

        # Also verify mutating best_per_encoder does not corrupt grid_results
        cal1["best_per_encoder"]["canonical_negation"]["scenario_outcomes"][0][
            "answer"
        ] = "MUTATED_PER_ENC"
        self.assertEqual(
            canon_grid_row["scenario_outcomes"][0]["answer"], "non_compliant"
        )

        cal2 = novelty_threshold_calibration.calibrate_controller(
            orig_stream, orig_scenarios, tau_grid=(0.7,), patience_grid=(2,)
        )
        self.assertEqual(
            cal2["best_overall"]["scenario_outcomes"][0]["answer"], "non_compliant"
        )
        self.assertEqual(cal2["best_overall"]["novelty_f1"], 1.0)

        # MappingProxyType stream items handled cleanly without TypeError
        proxy_stream = [MappingProxyType(item) for item in orig_stream[:2]]
        proxy_cal = novelty_threshold_calibration.calibrate_controller(
            proxy_stream, orig_scenarios[:1], tau_grid=(0.7,), patience_grid=(2,)
        )
        self.assertEqual(proxy_cal["configs_evaluated"], 2)

        # Invalid expected_stop rejected strictly
        bad_stop_sc = copy.deepcopy(orig_scenarios[:1])
        bad_stop_sc[0]["expected_stop"] = "bogus_stop_reason"
        with self.assertRaises(ValueError):
            novelty_threshold_calibration.calibrate_controller(
                orig_stream, bad_stop_sc, tau_grid=(0.7,), patience_grid=(2,)
            )

        with self.assertRaises(ValueError):
            novelty_threshold_calibration.make_canonical_encoder(negation_window=-1)
        with self.assertRaises(ValueError):
            novelty_threshold_calibration.make_canonical_encoder(negation_window=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            novelty_threshold_calibration.make_canonical_encoder({"": "valid"})
        with self.assertRaises(ValueError):
            novelty_threshold_calibration.evaluate_evidence_stream([])
        with self.assertRaises(ValueError):
            novelty_threshold_calibration.evaluate_evidence_stream(
                [{"id": "1", "text": "abc", "expected_status": "bogus"}]
            )
        dup_scenarios = [orig_scenarios[0], copy.deepcopy(orig_scenarios[0])]
        with self.assertRaises(ValueError):
            novelty_threshold_calibration.calibrate_controller(orig_stream, dup_scenarios)
        for bad_kwargs in (
            {"tau_grid": []},
            {"tau_grid": [float("nan")]},
            {"tau_grid": [True]},
            {"patience_grid": []},
            {"patience_grid": [0]},
            {"patience_grid": [False]},
            {"cap": 0},
            {"encoders": {}},
            {"encoders": {"bad": 123}},
            {
                "encoders": {
                    "bow": bag_of_words,
                    " bow ": novelty_threshold_calibration.make_canonical_encoder(),
                }
            },
        ):
            with self.assertRaises(ValueError, msg=f"failed to reject {bad_kwargs}"):
                novelty_threshold_calibration.calibrate_controller(
                    orig_stream, orig_scenarios, **bad_kwargs  # type: ignore[arg-type]
                )


class RunnerDeterminismAndBenchmarkTests(unittest.TestCase):
    def test_registry_and_single_slug_runner(self):
        meta = list_use_cases()
        self.assertEqual(
            [m["slug"] for m in meta],
            [
                "incident_triage_guard",
                "peer_influence_audit",
                "novelty_threshold_calibration",
            ],
        )
        single = run_all_use_cases(seed=42, only="peer_influence_audit")
        self.assertEqual(len(single), 1)
        self.assertEqual(single[0]["slug"], "peer_influence_audit")
        with self.assertRaises(ValueError):
            run_all_use_cases(only="does_not_exist")
        with self.assertRaises(ValueError):
            run_all_use_cases(seed=True)  # type: ignore[arg-type]

    def test_use_cases_cli_determinism_across_pythonhashseed(self):
        proc1 = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--json", "--seed", "42"],
            cwd=str(REPO_ROOT),
            env=_offline_env(PYTHONHASHSEED="1"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        proc2 = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases", "--json", "--seed", "42"],
            cwd=str(REPO_ROOT),
            env=_offline_env(PYTHONHASHSEED="42"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(proc1.returncode, 0, proc1.stderr)
        self.assertEqual(proc2.returncode, 0, proc2.stderr)
        self.assertEqual(proc1.stdout, proc2.stdout)
        parsed = json.loads(proc1.stdout)
        self.assertEqual(len(parsed["use_cases"]), 3)

        human = subprocess.run(
            [sys.executable, "-B", "-m", "use_cases"],
            cwd=str(REPO_ROOT),
            env=_offline_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(human.returncode, 0, human.stderr)
        human.stdout.encode("cp437")

    def test_benchmark_harness_schema_cli_and_hashseed_invariance(self):
        single_run = bench_use_cases.run_benchmarks(runs=1, seed=7)
        self.assertEqual(len(single_run["benchmarks"]), 3)
        for entry in single_run["benchmarks"]:
            self.assertGreater(entry["mean_ms"], 0.0)
            self.assertTrue(math.isfinite(entry["mean_ms"]))
            self.assertEqual(entry["p95_ms"], entry["p50_ms"])
            self.assertGreater(entry["ops_per_sec"], 0.0)
            self.assertGreater(entry["peak_memory_kb"], 0.0)

        with self.assertRaises(ValueError):
            bench_use_cases.run_benchmarks(runs=0)
        with self.assertRaises(ValueError):
            bench_use_cases.run_benchmarks(runs=True)  # type: ignore[arg-type]

        p1 = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "benchmarks.bench_use_cases",
                "--json",
                "--runs",
                "3",
                "--seed",
                "42",
            ],
            cwd=str(REPO_ROOT),
            env=_offline_env(PYTHONHASHSEED="1"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        p2 = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "benchmarks.bench_use_cases",
                "--json",
                "--runs",
                "3",
                "--seed",
                "42",
            ],
            cwd=str(REPO_ROOT),
            env=_offline_env(PYTHONHASHSEED="42"),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(p1.returncode, 0, p1.stderr)
        self.assertEqual(p2.returncode, 0, p2.stderr)
        d1 = json.loads(p1.stdout)
        d2 = json.loads(p2.stdout)
        self.assertEqual(
            [b["slug"] for b in d1["benchmarks"]],
            [
                "incident_triage_guard",
                "peer_influence_audit",
                "novelty_threshold_calibration",
            ],
        )
        for b1, b2 in zip(d1["benchmarks"], d2["benchmarks"]):
            self.assertEqual(b1["quality_metrics"], b2["quality_metrics"])
            self.assertGreater(b1["mean_ms"], 0.0)
            self.assertGreater(b1["p50_ms"], 0.0)
            self.assertGreaterEqual(b1["p95_ms"], b1["p50_ms"])
            self.assertGreater(b1["ops_per_sec"], 0.0)
            self.assertGreater(b1["peak_memory_kb"], 0.0)
            self.assertGreater(b1["baseline"]["mean_ms"], 0.0)
            self.assertGreater(b1["speedup_vs_baseline"], 0.0)
            self.assertEqual(len(b1["scaling"]), 3)

        by_slug = {b["slug"]: b for b in d1["benchmarks"]}
        q_inc = by_slug["incident_triage_guard"]["quality_metrics"]
        self.assertEqual(q_inc["controlled_decision"], "rollback_checkout_v42")
        self.assertEqual(q_inc["uncontrolled_decision"], "failover_us_east")
        self.assertTrue(q_inc["false_consensus_prevented"])
        self.assertEqual(q_inc["turns_processed"], 7)
        self.assertEqual(q_inc["turns_saved"], 58)
        self.assertEqual(
            [s["turns_total"] for s in by_slug["incident_triage_guard"]["scaling"]],
            [15, 45, 105],
        )

        q_peer = by_slug["peer_influence_audit"]["quality_metrics"]
        self.assertEqual(q_peer["recommended_topology"], "blind_deliberation")
        self.assertEqual(q_peer["turns_total"], 40)
        self.assertEqual(q_peer["turns_processed"], 40)
        self.assertTrue(q_peer["matches_expected_verdict"])
        self.assertEqual(q_peer["total_ungrounded_switches"], 2)
        self.assertEqual(q_peer["full_mesh_ungrounded_assimilations"], 2)
        self.assertEqual(q_peer["recommended_ungrounded_assimilations"], 0)
        self.assertEqual(q_peer["ungrounded_assimilation_reduction"], 2)
        self.assertAlmostEqual(q_peer["evidence_backed_switch_retention"], 1.0, places=4)
        self.assertEqual(
            [s["turns_processed"] for s in by_slug["peer_influence_audit"]["scaling"]],
            [16, 40, 72],
        )
        self.assertTrue(
            all(
                s["matches_expected_verdict"]
                for s in by_slug["peer_influence_audit"]["scaling"]
            )
        )

        q_cal = by_slug["novelty_threshold_calibration"]["quality_metrics"]
        self.assertEqual(q_cal["best_tau"], 0.7)
        self.assertEqual(q_cal["best_patience"], 2)
        self.assertEqual(q_cal["canonical_novelty_f1"], 1.0)
        self.assertAlmostEqual(q_cal["bow_novelty_f1"], 0.6909, places=4)
        self.assertEqual(q_cal["canonical_decision_accuracy"], 1.0)
        self.assertEqual(q_cal["bow_decision_accuracy"], 0.5)
        self.assertEqual(q_cal["canonical_negation_recall"], 1.0)
        self.assertEqual(
            [s["canonical_f1"] for s in by_slug["novelty_threshold_calibration"]["scaling"]],
            [1.0, 1.0, 1.0],
        )

        bad_cli = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--runs", "0"],
            cwd=str(REPO_ROOT),
            env=_offline_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertNotEqual(bad_cli.returncode, 0)

        human = subprocess.run(
            [sys.executable, "-B", "-m", "benchmarks.bench_use_cases", "--runs", "2"],
            cwd=str(REPO_ROOT),
            env=_offline_env(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(human.returncode, 0, human.stderr)
        human.stdout.encode("cp437")


if __name__ == "__main__":
    unittest.main()
