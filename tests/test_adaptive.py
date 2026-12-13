"""Learning from outcomes: what is recorded, how it is estimated, and how routing, drafter, judge and `auto` use it."""
import json
import os
import random
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mie.consensus import judge_order
from mie.learning import (HALF_LIFE_DAYS, JUDGE_KIND, LEARNED_MAX, adjustment, aggregate, bias, estimate, outcomes_of)
from mie.orchestrator import run_chat
from mie.recording import open_telemetry
from mie.routing import PREFER_BONUS, classify, rank
from mie.schemas import ChatRequest, ChatResponse, ProviderResult
from mie.store import Store
from mie.telemetry import Telemetry
from tests.helpers import FakeProvider
from tests.test_orchestrator_consensus import judge_reply, req
from tests.test_workflows import team


def result(provider, ok=True, kind=None):
    return ProviderResult(provider, "m", ok, text="x" if ok else "", error_kind=kind)


def consensus_resp(scores=None, judge="j", participant=False, attempts=None, kinds=("code",)):
    scores = scores if scores is not None else {"R1": {"relevance": 9, "completeness": 9, "evidence": 6}, "R2": {"relevance": 3}}
    return ChatResponse("consensus", "x", [result("a"), result("b")], ["a", "b"], routing={"profile": {"kinds": list(kinds)}},
                        consensus={"method": "judge", "judge": judge, "judge_is_participant": participant,
                                   "labels": {"R1": "a", "R2": "b"}, "scores": scores,
                                   "judge_attempts": attempts if attempts is not None else [{"provider": judge, "ok": True}]})


class OutcomeExtractionTests(unittest.TestCase):
    def test_answers_and_running_out_of_tokens_are_outcomes_but_outages_are_not(self):
        r = ChatResponse("multi", None, [result("a"), result("b", False, "truncated"), result("c", False, "rate_limit"),
                                         result("d", False, "auth"), result("e", False, "timeout")], [],
                         routing={"profile": {"kinds": ["code"]}})
        self.assertEqual(sorted(outcomes_of(r)), [("a", "code", "answered", 1), ("b", "code", "answered", 0)])

    def test_nothing_without_a_routing_profile(self):
        self.assertEqual(outcomes_of(ChatResponse("single", "x", [result("a")], [])), [])

    def test_the_judge_ranks_answers_against_each_other_not_against_a_scale(self):
        rows = {(p, s): g for p, k, s, g in outcomes_of(consensus_resp()) if s == "judge"}
        self.assertEqual(rows, {("a", "judge"): 1, ("b", "judge"): 0})

    def test_a_tie_or_a_single_rated_answer_says_nothing(self):
        tie = {"R1": {"relevance": 8}, "R2": {"relevance": 8}}
        self.assertEqual([o for o in outcomes_of(consensus_resp(scores=tie)) if o[2] == "judge"], [])
        self.assertEqual([o for o in outcomes_of(consensus_resp(scores={"R1": {"relevance": 8}})) if o[2] == "judge"], [])

    def test_a_judge_that_also_answered_does_not_rate_itself(self):
        rows = [o for o in outcomes_of(consensus_resp(judge="a", participant=True)) if o[2] == "judge"]
        self.assertEqual(rows, [])                      # only b is left: nothing to rank it against

    def test_one_row_per_task_kind(self):
        kinds = {o[1] for o in outcomes_of(consensus_resp(kinds=("code", "reasoning"))) if o[2] == "judge"}
        self.assertEqual(kinds, {"code", "reasoning"})

    def test_the_judge_role_is_tracked_separately(self):
        r = consensus_resp(attempts=[{"provider": "x", "ok": False}, {"provider": "j", "ok": True}])
        self.assertEqual(sorted(o for o in outcomes_of(r) if o[1] == JUDGE_KIND),
                         [("j", JUDGE_KIND, "answered", 1), ("x", JUDGE_KIND, "answered", 0)])

    def test_unjudged_consensus_adds_no_judge_outcomes(self):
        r = consensus_resp()
        r.consensus["method"] = "heuristic"
        self.assertEqual([o for o in outcomes_of(r) if o[2] == "judge" or o[1] == JUDGE_KIND], [])

    def test_calculator_outcomes_belong_to_the_drafter(self):
        wf = {"draft_agent": "reasoning", "tool_checks": [{"match": True}, {"match": None}],
              "stages": [{"agent": "reasoning", "provider": "a", "ok": True}, {"agent": "critic", "provider": "b", "ok": True}]}
        r = ChatResponse("verify", "x", [], [], workflow=wf, routing={"profile": {"kinds": ["reasoning"]}})
        self.assertEqual(outcomes_of(r), [("a", "reasoning", "tool", 1)])
        wf["tool_checks"].append({"match": False})
        self.assertEqual(outcomes_of(r), [("a", "reasoning", "tool", 0)])
        wf["tool_checks"] = [{"match": None}]
        self.assertEqual(outcomes_of(r), [])             # unreadable claims prove nothing


class AggregationTests(unittest.TestCase):
    def test_old_outcomes_fade_and_signals_carry_their_weight(self):
        now = 100 * 86400.0
        rows = [("a", "code", "judge", 100, 1, 1), ("a", "code", "tool", 100, 1, 1),
                ("a", "code", "judge", 100 - int(HALF_LIFE_DAYS), 1, 1), ("a", "code", "answered", 100, 1, 1)]
        got = aggregate(rows, now)[("a", "code")]
        self.assertAlmostEqual(got["quality"][1], 1 + 3 + 0.5, delta=0.05)      # judge 1, tool 3, an old judge outcome 0.5
        self.assertEqual(got["reliability"], (1.0, 1.0))

    def test_unknown_signals_are_ignored(self):
        self.assertEqual(aggregate([("a", "code", "mystery", 100, 1, 1)], 100 * 86400.0), {})


def probe(table):
    return lambda kind: table.get(kind)


def providers(a=None, b=None):
    ps = {"a": FakeProvider("a"), "b": FakeProvider("b")}
    ps["a"].skill_probe, ps["b"].skill_probe = probe(a or {}), probe(b or {})
    return ps


def cell(wins, seen, group="quality"):
    return {group: (float(wins), float(seen))}


class EstimateTests(unittest.TestCase):
    def test_one_rated_provider_alone_proves_nothing(self):
        self.assertEqual(estimate(["code"], list(providers(a={"code": cell(20, 30)}).values()), "quality"), {})

    def test_too_few_outcomes_do_not_count(self):
        ps = list(providers(a={"code": cell(2, 4)}, b={"code": cell(1, 4)}).values())
        self.assertEqual(estimate(["code"], ps, "quality"), {})

    def test_a_small_record_is_pulled_toward_the_average(self):
        ps = list(providers(a={"code": cell(5, 5)}, b={"code": cell(5, 30)}).values())
        e = estimate(["code"], ps, "quality")
        self.assertLess(e["a"].rate, 1.0)                  # five wins out of five are not a certainty
        self.assertGreater(e["a"].rate, e["b"].rate)
        self.assertLess(e["a"].confidence, 1.0)

    def test_the_total_effect_is_bounded(self):
        ps = list(providers(a={"code": {**cell(0, 200), **cell(0, 200, "reliability")}},
                            b={"code": {**cell(200, 200), **cell(200, 200, "reliability")}}).values())
        q, r = estimate(["code"], ps, "quality"), estimate(["code"], ps, "reliability")
        for name in "ab":
            adj, _ = adjustment(q[name], r[name])
            self.assertLessEqual(abs(adj), LEARNED_MAX + 1e-9)
        self.assertGreater(PREFER_BONUS, 10 * LEARNED_MAX)

    def test_bias_orders_the_better_provider_first(self):
        ps = list(providers(a={"code": cell(5, 30)}, b={"code": cell(25, 30)}).values())
        b = bias(["code"], ps)
        self.assertGreater(b["b"], 0)
        self.assertLess(b["a"], 0)
        self.assertEqual(bias(["data"], ps), {})


class StoreAndTelemetryTests(unittest.TestCase):
    def test_outcomes_are_grouped_by_day_and_respect_the_window(self):
        s = Store()
        s.add_outcomes([("a", "code", "judge", 1), ("a", "code", "judge", 0)], ts=2 * 86400 + 5)
        s.add_outcomes([("a", "code", "judge", 1)], ts=10.0)
        self.assertEqual(s.outcomes(86400), [("a", "code", "judge", 2, 1, 2)])

    def test_purge_removes_outcomes_without_changing_the_reported_shape(self):
        s = Store()
        s.add_outcomes([("a", "code", "judge", 1)], ts=1.0)
        self.assertEqual(set(s.purge()), {"runs", "calls"})
        self.assertEqual(s.outcomes(0), [])

    def test_a_version_2_database_is_upgraded(self):
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "old.db")
            db = sqlite3.connect(path)
            from mie.store import MIGRATIONS
            for script in MIGRATIONS[:2]:
                db.executescript(script)
            db.execute("PRAGMA user_version = 2")
            db.execute("INSERT INTO judgments(ts, provider, kind, score) VALUES (1, 'a', 'code', 0.5)")
            db.commit()
            db.close()
            s = Store(path)
            s.add_outcomes([("a", "code", "judge", 1)])
            self.assertEqual(len(s.outcomes(0)), 1)
            s.close()
            tables = {r[0] for r in sqlite3.connect(path).execute("SELECT name FROM sqlite_master WHERE type='table'")}
            self.assertIn("outcomes", tables)
            self.assertNotIn("judgments", tables)

    def test_record_run_stores_numbers_only(self):
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "t.db")
            tel = Telemetry(Store(path, store_content=False))
            r = consensus_resp()
            r.answer = "SENTINEL-ANSWER-TEXT"
            tel.record_run(ChatRequest(prompt="SENTINEL-PROMPT-TEXT", mode="consensus"), r, "rid", 3)
            tel.store.close()
            self.assertNotIn(b"SENTINEL", Path(path).read_bytes())
            self.assertGreater(sqlite3.connect(path).execute("SELECT COUNT(*) FROM outcomes").fetchone()[0], 0)

    def test_a_cached_answer_is_not_a_new_outcome(self):
        tel = Telemetry(Store())
        for state in ("hit", "dedup"):
            tel.record_run(ChatRequest(prompt="q", mode="consensus"), consensus_resp(), "rid", 3, cache_state=state)
        self.assertEqual(tel.store.outcomes(0), [])
        tel.record_run(ChatRequest(prompt="q", mode="consensus"), consensus_resp(), "rid", 3, cache_state="miss")
        self.assertNotEqual(tel.store.outcomes(0), [])

    def test_the_probe_is_attached_only_when_adaptive(self):
        p = FakeProvider("a")
        Telemetry(Store(), adaptive=False).attach({"a": p})
        self.assertIsNone(p.skill_probe)
        q = FakeProvider("a")
        tel = Telemetry(Store(), adaptive=True)
        tel.store.add_outcomes([("a", "code", "judge", 1)] * 3 + [("a", "code", "answered", 1)])
        tel.attach({"a": q})
        got = q.skill_probe("code")
        self.assertAlmostEqual(got["quality"][0], 3.0, delta=0.1)
        self.assertIsNone(q.skill_probe("data"))
        tel.detach()

    def test_metrics_show_the_table(self):
        tel = Telemetry(Store())
        tel.store.add_outcomes([("a", "code", "judge", 1), ("a", "code", "judge", 0), ("a", "code", "answered", 1)])
        row = tel.metrics()["skill"][0]
        self.assertEqual((row["provider"], row["kind"], row["used_for_routing"]), ("a", "code", False))
        self.assertAlmostEqual(row["quality"]["rate"], 0.5)
        self.assertEqual(row["reliability"]["rate"], 1.0)

    def test_the_env_switch(self):
        self.assertTrue(open_telemetry({"MIE_DB": "off", "MIE_ADAPTIVE": "1"}).adaptive)
        self.assertFalse(open_telemetry({"MIE_DB": "off"}).adaptive)


class RoutingTests(unittest.TestCase):
    def order(self, ps, prompt="fix this python function", **kw):
        r = ChatRequest(prompt=prompt, **kw)
        routing = rank(classify(r), ps, r)
        return [p.name for p in routing.ranked], routing

    def test_the_provider_with_the_better_record_ranks_first_and_says_why(self):
        ps = providers(a={"code": cell(6, 30)}, b={"code": cell(24, 30)})
        order, routing = self.order(ps)
        self.assertEqual(order, ["b", "a"])
        self.assertTrue(any("quality" in why for why in routing.reasons["b"]))

    def test_reliability_counts_too(self):
        ps = providers(a={"code": cell(10, 30, "reliability")}, b={"code": cell(29, 30, "reliability")})
        self.assertEqual(self.order(ps)[0], ["b", "a"])

    def test_other_kinds_are_not_affected(self):
        ps = providers(a={"code": cell(6, 30)}, b={"code": cell(24, 30)})
        self.assertEqual(self.order(ps, prompt="hello")[0], ["a", "b"])

    def test_the_effect_grows_with_the_record_and_is_bounded(self):
        small = self.order(providers(a={"code": cell(0, 5)}, b={"code": cell(5, 5)}))[1].scores
        large = self.order(providers(a={"code": cell(0, 40)}, b={"code": cell(40, 40)}))[1].scores
        self.assertLess(small["b"] - small["a"], large["b"] - large["a"])
        self.assertLessEqual(large["b"] - large["a"], 2 * LEARNED_MAX + 1e-9)

    def test_a_preference_you_set_still_wins(self):
        ps = providers(a={"code": cell(0, 40)}, b={"code": cell(40, 40)})
        ps["a"].priority = 0
        self.assertEqual(self.order(ps)[0], ["a", "b"])

    def test_without_probes_routing_is_unchanged(self):
        self.assertEqual(self.order({"a": FakeProvider("a"), "b": FakeProvider("b")})[0], ["a", "b"])


class DraftAndJudgeChoiceTests(unittest.IsolatedAsyncioTestCase):
    def test_the_judge_with_the_better_record_is_tried_first_among_equals(self):
        a, b = FakeProvider("a"), FakeProvider("b")
        self.assertEqual([p.name for p in judge_order([a, b], set())], ["a", "b"])
        self.assertEqual([p.name for p in judge_order([a, b], set(), learned={"b": 0.2, "a": -0.1})], ["b", "a"])
        self.assertEqual(judge_order([a, b], {"b"}, learned={"b": 0.9})[0].name, "a")      # still not a participant

    async def test_the_drafter_of_a_verify_run_is_the_one_that_has_been_right(self):
        ps = {n: FakeProvider(n, text=team()) for n in "abc"}
        ps["a"].skill_probe = probe({"reasoning": cell(3, 30)})
        ps["b"].skill_probe = probe({"reasoning": cell(25, 30)})
        ps["c"].skill_probe = probe({"reasoning": cell(10, 30)})
        for p in ps.values():
            p.tags = frozenset()
        r = await run_chat(ChatRequest(prompt="calculate 17*23 step by step", mode="verify", max_calls=8), ps)
        draft = next(s for s in r.workflow["stages"] if s["agent"] == r.workflow["draft_agent"])
        self.assertEqual(draft["provider"], "b")

    async def test_without_a_record_the_ranking_decides_as_before(self):
        ps = {n: FakeProvider(n, text=team()) for n in "abc"}
        r = await run_chat(ChatRequest(prompt="calculate 17*23 step by step", mode="verify", max_calls=8), ps)
        draft = next(s for s in r.workflow["stages"] if s["agent"] == r.workflow["draft_agent"])
        self.assertEqual(draft["provider"], "a")


class AutoTrustTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.ps = {n: FakeProvider(n, text="Paris") for n in "abc"}
        self.ps["d"] = FakeProvider("d", text=judge_reply())

    def teach(self, **records):
        for name, c in records.items():
            self.ps[name].skill_probe = probe({"general": c, "reasoning": c, "code": c})

    async def test_a_proven_provider_answers_a_complex_task_alone(self):
        self.teach(a=cell(27, 30), b=cell(10, 30), c=cell(10, 30))
        r = await run_chat(req(mode="auto"), self.ps)
        self.assertEqual((r.mode, r.calls), ("single", 1))
        self.assertIn("proven record", r.routing["auto"]["why"])

    async def test_without_a_proven_provider_consensus_runs(self):
        self.teach(a=cell(16, 30), b=cell(14, 30), c=cell(15, 30))
        self.assertEqual((await run_chat(req(mode="auto"), self.ps)).mode, "consensus")

    async def test_a_thin_record_is_not_trusted(self):
        self.teach(a=cell(8, 8), b=cell(4, 8), c=cell(4, 8))
        self.assertEqual((await run_chat(req(mode="auto"), self.ps)).mode, "consensus")

    async def test_the_threshold_is_configurable(self):
        self.teach(a=cell(21, 30), b=cell(10, 30), c=cell(10, 30))
        self.assertEqual((await run_chat(req(mode="auto"), self.ps)).mode, "consensus")
        with mock.patch.dict(os.environ, {"MIE_AUTO_TRUST": "0.55"}):
            self.assertEqual((await run_chat(req(mode="auto"), self.ps)).mode, "single")
        with mock.patch.dict(os.environ, {"MIE_AUTO_TRUST": "nonsense"}):
            self.assertEqual((await run_chat(req(mode="auto"), self.ps)).mode, "consensus")


class EndToEndTests(unittest.IsolatedAsyncioTestCase):
    async def test_consensus_runs_feed_the_record(self):
        tel = Telemetry(Store(), adaptive=True)
        ps = {"a": FakeProvider("a", text="one"), "b": FakeProvider("b", text="two"),
              "j": FakeProvider("j", text=lambda m: json.dumps({
                  "final_answer": "x", "scores": {"R1": {"relevance": 10, "completeness": 10, "evidence": 10},
                                                  "R2": {"relevance": 2, "completeness": 2, "evidence": 2}}}))}
        tel.attach(ps)
        request = ChatRequest(prompt="fix this python function", mode="consensus", max_providers=2, providers=["a", "b", "j"])
        for i in range(8):
            r = await run_chat(request, ps, rng=random.Random(i))
            self.assertEqual(r.consensus["method"], "judge")
            tel.record_run(request, r, f"r{i}", 1)
        table = {(p, k, s) for p, k, s, *_ in tel.store.outcomes(0)}
        self.assertIn(("j", JUDGE_KIND, "answered"), table)
        self.assertNotIn(("j", "code", "judge"), table)          # the judge answered nothing, so it is not ranked as an answerer
        tel._skill_at = float("-inf")
        self.assertTrue(ps["a"].skill_probe("code"))
        order = [p.name for p in rank(classify(request), {k: ps[k] for k in "ab"}, ChatRequest(prompt="fix this python function")).ranked]
        self.assertEqual(len(order), 2)
        tel.detach()


class LearnCommandTests(unittest.TestCase):
    def run_cli(self, *args, answer="y"):
        import contextlib
        import io
        from mie import learn
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"MIE_DB": str(Path(d) / "m.db"), "MIE_ENV_FILE": str(Path(d) / "none")}), \
                mock.patch("builtins.input", return_value=answer), contextlib.redirect_stdout(out):
            first = learn.main(list(args))
            if not args:                      # create data, then show it
                s = Store(os.environ["MIE_DB"])
                s.add_outcomes([("a", "code", "judge", 1)] * 3 + [("a", "code", "answered", 1)] * 2)
                s.close()
                first = learn.main([])
            return first, out.getvalue()

    def test_without_a_database_it_says_so(self):
        code, text = self.run_cli("--yes")
        self.assertEqual(code, 0)
        self.assertIn("No database", text)

    def test_the_table_lists_rates_and_whether_routing_uses_them(self):
        code, text = self.run_cli()
        self.assertEqual(code, 0)
        self.assertIn("a", text)
        self.assertIn("100% of", text)
        self.assertIn("MIE_ADAPTIVE=1", text)

    def test_reset_asks_first_and_forgets(self):
        import contextlib
        import io
        from mie import learn
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"MIE_DB": str(Path(d) / "m.db"), "MIE_ENV_FILE": str(Path(d) / "none")}), \
                contextlib.redirect_stdout(io.StringIO()):
            s = Store(os.environ["MIE_DB"])
            s.add_outcomes([("a", "code", "judge", 1)])
            s.close()
            with mock.patch("builtins.input", return_value="n"):
                self.assertEqual(learn.main(["--reset"]), 1)
            s = Store(os.environ["MIE_DB"])
            self.assertEqual(len(s.outcomes(0)), 1)
            s.close()
            self.assertEqual(learn.main(["--reset", "--yes"]), 0)
            s = Store(os.environ["MIE_DB"])
            self.assertEqual(s.outcomes(0), [])
            s.close()


if __name__ == "__main__":
    unittest.main()
