import unittest

from evidence import monitor
from evidence.__main__ import DEMO
from evidence.novelty import EvidencePool


def turn(n, agent, answer, fact=None, **extra):
    evidence = [{"id": f"e{n}", "text": fact}] if fact else []
    return dict(id=str(n), agent=agent, answer=answer, evidence=evidence, **extra)


class MonitorTests(unittest.TestCase):
    def test_collapse_excludes_only_final_answer(self):
        result = monitor(DEMO)
        self.assertEqual(result["stop"], "collapse")
        self.assertEqual(result["votes"], {"East": 3, "West": 2})
        self.assertEqual(result["answer"], "East")
        self.assertFalse(result["trace"][-1]["counted"])
        self.assertEqual(result["trace"][-2]["evidence"][0]["status"], "repeat")
        self.assertEqual(result["trace"][-1]["citations"]["map"], result["facts"][0])

    def test_novelty_resets_patience(self):
        result = monitor(DEMO[:4])
        self.assertEqual([r["streak"] for r in result["trace"]], [0, 0, 1, 0])
        self.assertEqual(result["stop"], "exhausted")

    def test_switches(self):
        self.assertEqual([r["change"] for r in monitor(DEMO)["trace"]],
                         [None, None, None, "assimilation", "isolation", None])

    def test_visible_peers_only(self):
        turns = [turn(1, "a", "Y"), turn(2, "b", "N"), turn(3, "c", "Y"),
                 turn(4, "a", "N", visible=["b", "b", "a", "unknown"])]
        last = monitor(turns, patience=9)["trace"][-1]
        self.assertEqual(last["peers"], {"b": "N"})
        self.assertEqual(last["change"], "assimilation")

    def test_plurality_is_not_peer_majority(self):
        turns = [turn(i, str(i), a) for i, a in enumerate("AABCD")]
        turns.append(turn(5, "4", "A"))
        self.assertIsNone(monitor(turns, patience=8)["trace"][-1]["change"])

    def test_no_votes(self):
        for turns in ([], [turn(1, "a", "X")], [turn(1, "a", None)]):
            result = monitor(turns, patience=1)
            self.assertEqual(result["votes"], {})
            self.assertIsNone(result["answer"])
            self.assertEqual(result["tied"], [])

    def test_tie(self):
        result = monitor([turn(1, "a", "Y"), turn(2, "b", "N")], patience=3)
        self.assertIsNone(result["answer"])
        self.assertEqual(result["tied"], ["N", "Y"])

    def test_cap_does_not_consume_more_input(self):
        def turns():
            yield turn(1, "a", "East")
            self.fail("read after cap")
        result = monitor(turns(), cap=1)
        self.assertEqual(result["stop"], "cap")
        self.assertEqual(result["votes"], {"East": 1})

    def test_duplicate_turn(self):
        with self.assertRaises(ValueError):
            monitor([DEMO[0], DEMO[0]])

    def test_bad_limits(self):
        for opts in ({"tau": 1.1}, {"tau": float("nan")}, {"cap": 0}, {"patience": -1}):
            with self.assertRaises(ValueError):
                monitor([], **opts)


class NoveltyTests(unittest.TestCase):
    def test_threshold_equality_and_empty_pool(self):
        pool = EvidencePool(0.0)
        self.assertEqual(pool.observe([{"id": "1", "text": "Alpha"}])[0]["status"], "novel")
        self.assertEqual(pool.observe([{"id": "2", "text": "Beta"}])[0]["status"], "repeat")

    def test_max_over_prior_pool_and_custom_encoder(self):
        pool = EvidencePool(0.9, lambda text: {text[0]: 1.0})
        pool.observe([{"id": "a", "text": "Blue"}, {"id": "b", "text": "Red"}])
        scored = pool.observe([{"id": "c", "text": "Black"}])
        self.assertEqual(scored[0]["similarity"], 1.0)
        self.assertEqual(len(pool.vectors), 2)

    def test_invalid_and_reference_only(self):
        pool = EvidencePool(0.9)
        scored = pool.observe([None, {}, {"id": "x", "text": "  "},
                               {"id": "y", "text": "Agent A's reasoning."},
                               {"id": "z", "text": "[map]"}])
        self.assertEqual([r["status"] for r in scored],
                         ["malformed"] * 3 + ["reference"] * 2)
        self.assertFalse(pool.vectors)

    def test_duplicate_evidence_is_atomic(self):
        pool = EvidencePool(0.9)
        item = {"id": "a", "text": "The door is closed"}
        with self.assertRaises(ValueError):
            pool.observe([item, item])
        self.assertFalse(pool.sources)
        pool.observe([item])
        with self.assertRaises(ValueError):
            pool.observe([item])

    def test_exact_match_does_not_reencode(self):
        calls = []
        def encoder(text):
            calls.append(text)
            return {"weight": 1}
        pool = EvidencePool(1, encoder)
        pool.observe([{"id": "first", "text": "Gate open"}])
        pool.observe([{"id": "second", "text": "Gate  open"}])
        self.assertEqual(calls, ["Gate open"])
