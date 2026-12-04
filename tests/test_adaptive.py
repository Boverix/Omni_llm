"""Adaptive provider preference: judge scores per provider and task kind, stored as numbers only and used (opt-in) by routing."""
import json
import random
import sqlite3
import tempfile
import unittest
from pathlib import Path

from mie.orchestrator import run_chat
from mie.recording import open_telemetry
from mie.routing import ADAPTIVE_MAX, PREFER_BONUS, classify, rank
from mie.schemas import ChatRequest, ChatResponse
from mie.store import Store
from mie.telemetry import Telemetry, judged_scores
from tests.helpers import FakeProvider
from tests.test_orchestrator_consensus import judge_reply


def resp(method="judge", judge="j", participant=False, scores=None, kinds=("code",)):
    return ChatResponse("consensus", "x", [], [], routing={"profile": {"kinds": list(kinds)}},
                        consensus={"method": method, "judge": judge, "judge_is_participant": participant,
                                   "labels": {"R1": "a", "R2": "b"},
                                   "scores": scores if scores is not None else {"R1": {"relevance": 9, "completeness": 9, "evidence": 6},
                                                                              "R2": {"relevance": 3}}})


class ScoreExtractionTests(unittest.TestCase):
    def test_labels_become_providers_and_scores_are_averaged_to_0_1(self):
        rows = dict(((p, k), s) for p, k, s in judged_scores(resp()))
        self.assertAlmostEqual(rows[("a", "code")], 0.8)
        self.assertAlmostEqual(rows[("b", "code")], 0.3)

    def test_one_row_per_task_kind(self):
        self.assertEqual({k for _, k, _ in judged_scores(resp(kinds=("code", "reasoning")))}, {"code", "reasoning"})

    def test_only_judged_consensus_counts(self):
        self.assertEqual(judged_scores(resp(method="heuristic")), [])
        self.assertEqual(judged_scores(ChatResponse("single", "x", [], [])), [])

    def test_a_judge_that_also_answered_does_not_rate_itself(self):
        rows = judged_scores(resp(judge="a", participant=True))
        self.assertEqual({p for p, _, _ in rows}, {"b"})

    def test_malformed_scores_are_ignored(self):
        self.assertEqual(judged_scores(resp(scores={"R9": {"relevance": 5}, "R1": {}, "R2": {"relevance": "x"}})), [])


class StoreTests(unittest.TestCase):
    def test_skill_aggregates_and_respects_the_window(self):
        s = Store()
        s.add_judgments([("a", "code", 0.9), ("a", "code", 0.7), ("b", "code", 0.5)], ts=1000.0)
        s.add_judgments([("a", "code", 0.1)], ts=10.0)
        self.assertEqual(s.skill(500.0), {("a", "code"): (0.8, 2), ("b", "code"): (0.5, 1)})

    def test_purge_removes_judgments_without_changing_the_reported_shape(self):
        s = Store()
        s.add_judgments([("a", "code", 0.9)], ts=1.0)
        self.assertEqual(set(s.purge()), {"runs", "calls"})
        self.assertEqual(s.skill(0), {})


class TelemetryTests(unittest.TestCase):
    def test_record_run_stores_numbers_only(self):
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "t.db")
            tel = Telemetry(Store(path, store_content=False))
            req = ChatRequest(prompt="SENTINEL-PROMPT-TEXT", mode="consensus")
            r = resp()
            r.answer = "SENTINEL-ANSWER-TEXT"
            tel.record_run(req, r, "rid", 3)
            tel.store.close()
            raw = Path(path).read_bytes()
            self.assertNotIn(b"SENTINEL", raw)
            self.assertEqual(sqlite3.connect(path).execute("SELECT COUNT(*) FROM judgments").fetchone()[0], 2)

    def test_the_probe_is_attached_only_when_adaptive(self):
        p = FakeProvider("a")
        Telemetry(Store(), adaptive=False).attach({"a": p})
        self.assertIsNone(p.skill_probe)
        q = FakeProvider("a")
        tel = Telemetry(Store(), adaptive=True)
        tel.store.add_judgments([("a", "code", 0.8)])
        tel.attach({"a": q})
        self.assertEqual(q.skill_probe("code"), (0.8, 1))
        self.assertIsNone(q.skill_probe("data"))
        tel.detach()

    def test_metrics_show_the_table(self):
        tel = Telemetry(Store())
        tel.store.add_judgments([("a", "code", 0.8)])
        self.assertEqual(tel.metrics()["skill"], [{"provider": "a", "kind": "code", "mean_score": 0.8, "judged": 1, "used_for_routing": False}])

    def test_the_env_switch(self):
        self.assertTrue(open_telemetry({"MIE_DB": "off", "MIE_ADAPTIVE": "1"}).adaptive)
        self.assertFalse(open_telemetry({"MIE_DB": "off"}).adaptive)


def probe(table):
    return lambda kind: table.get(kind)


class RoutingTests(unittest.TestCase):
    def providers(self, a=None, b=None, **kw):
        ps = {"a": FakeProvider("a"), "b": FakeProvider("b")}
        ps["a"].skill_probe, ps["b"].skill_probe = probe(a or {}), probe(b or {})
        return ps

    def order(self, ps, prompt="fix this python function", **req):
        r = ChatRequest(prompt=prompt, **req)
        routing = rank(classify(r), ps, r)
        return [p.name for p in routing.ranked], routing

    def test_the_better_judged_provider_ranks_first_for_that_kind(self):
        ps = self.providers(a={"code": (0.6, 30)}, b={"code": (0.9, 30)})
        order, routing = self.order(ps)
        self.assertEqual(order, ["b", "a"])
        self.assertTrue(any("judged" in why for why in routing.reasons["b"]))

    def test_other_kinds_are_not_affected(self):
        ps = self.providers(a={"code": (0.6, 30)}, b={"code": (0.9, 30)})
        self.assertEqual(self.order(ps, prompt="hello")[0], ["a", "b"])

    def test_too_few_judged_answers_change_nothing(self):
        ps = self.providers(a={"code": (0.6, 4)}, b={"code": (0.9, 4)})
        self.assertEqual(self.order(ps)[0], ["a", "b"])

    def test_one_rated_provider_alone_proves_nothing(self):
        ps = self.providers(a={"code": (0.3, 30)})
        self.assertEqual(self.order(ps)[0], ["a", "b"])

    def test_the_effect_grows_with_the_sample_and_is_bounded(self):
        small = self.order(self.providers(a={"code": (0.5, 5)}, b={"code": (1.0, 5)}))[1].scores
        large = self.order(self.providers(a={"code": (0.5, 40)}, b={"code": (1.0, 40)}))[1].scores
        self.assertLess(small["b"] - small["a"], large["b"] - large["a"])
        self.assertLessEqual(large["b"] - large["a"], 2 * ADAPTIVE_MAX + 1e-9)

    def test_a_preference_you_set_still_wins(self):
        ps = self.providers(a={"code": (0.2, 40)}, b={"code": (1.0, 40)})
        ps["a"].priority = 0
        self.assertEqual(self.order(ps)[0], ["a", "b"])
        self.assertGreater(PREFER_BONUS, 4 * ADAPTIVE_MAX)

    def test_without_probes_routing_is_unchanged(self):
        ps = {"a": FakeProvider("a"), "b": FakeProvider("b")}
        self.assertEqual(self.order(ps)[0], ["a", "b"])


class EndToEndTests(unittest.IsolatedAsyncioTestCase):
    async def test_consensus_runs_feed_routing(self):
        tel = Telemetry(Store(), adaptive=True)
        ps = {"a": FakeProvider("a", text="one"), "b": FakeProvider("b", text="two"),
              "j": FakeProvider("j", text=lambda m: json.dumps({
                  "final_answer": "x", "scores": {"R1": {"relevance": 10, "completeness": 10, "evidence": 10},
                                                  "R2": {"relevance": 2, "completeness": 2, "evidence": 2}}}))}
        tel.attach(ps)
        req = ChatRequest(prompt="fix this python function", mode="consensus", max_providers=2, providers=["a", "b", "j"])
        for i in range(8):
            r = await run_chat(req, ps, rng=random.Random(i))
            self.assertEqual(r.consensus["method"], "judge")
            tel.record_run(req, r, f"r{i}", 1)
        table = tel.store.skill(0)
        self.assertEqual({p for p, _ in table}, {"a", "b"})                   # the judge j answered nothing, so is not rated
        self.assertEqual(sum(n for _, n in table.values()), 16)
        tel._skill_at = float("-inf")
        self.assertTrue(ps["a"].skill_probe("code"))
        tel.detach()


if __name__ == "__main__":
    unittest.main()
