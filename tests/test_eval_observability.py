import json
import unittest

from mie import evaluate as ev
from mie.calls import GROW_CAP, Budget, _call_grow, total_tokens
from mie.evalgen import generate
from mie.orchestrator import run_chat
from mie.providers.base import ProviderError
from mie.schemas import ChatRequest, ProviderResult
from tests.helpers import FakeProvider


class StatsTests(unittest.TestCase):
    def test_wilson_interval(self):
        lo, hi = ev.wilson(5, 5)
        self.assertAlmostEqual(lo, 0.566, places=2)
        self.assertEqual(hi, 1.0)
        lo, hi = ev.wilson(0, 5)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.434, places=2)
        lo, hi = ev.wilson(10, 20)
        self.assertTrue(0.29 < lo < 0.31 and 0.69 < hi < 0.71)
        self.assertEqual(ev.wilson(0, 0), (0.0, 1.0))
        lo, hi = ev.wilson(95, 100)
        self.assertTrue(lo < 0.95 < hi)

    def test_sign_test(self):
        self.assertEqual(ev.sign_test_p(0, 0), 1.0)
        self.assertAlmostEqual(ev.sign_test_p(5, 0), 0.0625)          # 2 * (1/32)
        self.assertAlmostEqual(ev.sign_test_p(6, 1), 0.125)           # 2 * (1 + 7) / 128
        self.assertEqual(ev.sign_test_p(3, 3), 1.0)                   # capped at 1
        self.assertEqual(ev.sign_test_p(2, 8), ev.sign_test_p(8, 2))  # two-sided
        self.assertLess(ev.sign_test_p(12, 1), 0.01)


class TruncatingProvider(FakeProvider):
    """A reasoning model: no answer text unless it is given at least `needs` tokens."""
    def __init__(self, name, needs=3000, **kw):
        super().__init__(name, **kw)
        self.needs, self.max_tokens_seen = needs, []

    async def complete(self, messages, *, temperature, max_tokens, timeout):
        self.max_tokens_seen.append(max_tokens)
        if max_tokens < self.needs:
            self.calls += 1
            raise ProviderError("truncated", "no answer text")
        return await super().complete(messages, temperature=temperature, max_tokens=max_tokens, timeout=timeout)


class GrowOnTruncatedTests(unittest.IsolatedAsyncioTestCase):
    async def test_retries_once_with_double_the_tokens_and_counts_both_calls(self):
        p = TruncatingProvider("r", needs=3000, text="done")
        b = Budget(10)
        res = await _call_grow(p, ChatRequest(prompt="x", max_tokens=2048), 5, b)
        self.assertTrue(res.ok)
        self.assertEqual(p.max_tokens_seen, [2048, 4096])
        self.assertEqual(b.used, 2)

    async def test_gives_up_after_one_growth_and_respects_the_cap(self):
        p = TruncatingProvider("r", needs=10**9)
        res = await _call_grow(p, ChatRequest(prompt="x", max_tokens=1000), 5)
        self.assertEqual((res.error_kind, p.max_tokens_seen), ("truncated", [1000, 2000]))
        p = TruncatingProvider("r", needs=10**9)
        await _call_grow(p, ChatRequest(prompt="x", max_tokens=GROW_CAP), 5)
        self.assertEqual(p.max_tokens_seen, [GROW_CAP])                      # already at the cap: no pointless retry

    async def test_other_failures_are_not_grown(self):
        p = FakeProvider("a", error=ProviderError("auth", "x"))
        await _call_grow(p, ChatRequest(prompt="x"), 5)
        self.assertEqual(p.calls, 1)

    async def test_consensus_judge_that_needs_more_tokens_still_judges(self):
        judge_json = json.dumps({"final_answer": "ANSWER: 7", "agreements": [], "contradictions": [], "unsupported_claims": [],
                                 "scores": {}, "uncertainties": []})
        answerer = lambda m: judge_json if "impartial evaluator" in m[0].content else "ANSWER: 7"
        ps = {"a": FakeProvider("a", text=answerer), "b": FakeProvider("b", text=answerer),
              "judge": TruncatingProvider("judge", needs=3000, text=answerer, tags=["judge"])}
        r = await run_chat(ChatRequest(prompt="Design a comprehensive comparison", mode="consensus", providers=["a", "b", "judge"],
                                       max_providers=2), ps)
        self.assertEqual(r.consensus["method"], "judge")
        self.assertEqual(ps["judge"].max_tokens_seen, [2048, 4096])
        self.assertEqual(r.calls, 4)                                          # 2 answers + the judge's two attempts

    async def test_reviewer_that_needs_more_tokens_still_reviews(self):
        def team(messages):
            role = messages[0].content.split("\n")[0]
            if role == "ROLE: verification":
                return json.dumps({"verdict": "pass", "issues": [], "checks": [], "notes": ""})
            if role == "ROLE: critic":
                return json.dumps({"severity": "none", "weaknesses": [], "missing": []})
            return "17*23 = 391"
        ps = {"a": FakeProvider("a", text=team), "b": TruncatingProvider("b", needs=2000, text=team),
              "c": TruncatingProvider("c", needs=2000, text=team)}
        r = await run_chat(ChatRequest(prompt="What is 17*23?", mode="verify"), ps)
        self.assertFalse(any("unreviewed" in w for w in r.workflow["warnings"]))
        self.assertIsNotNone(r.workflow["verification"])
        self.assertEqual(r.calls, 5)                                          # draft + 2 reviewers x (truncated, retried)


class CountingTests(unittest.IsolatedAsyncioTestCase):
    async def test_calls_count_retries_and_tokens_are_summed(self):
        ps = {"a": FakeProvider("a", error=ProviderError("server", "x")), "b": FakeProvider("b", text="ok", tokens=11)}
        r = await run_chat(ChatRequest(prompt="x", providers=["a", "b"]), ps)
        self.assertEqual(r.calls, 3)                                          # a, a again (one retry), then b
        self.assertEqual(r.tokens, 11)

    async def test_total_tokens_helper(self):
        self.assertEqual(total_tokens([ProviderResult("a", "m", True, usage={"total_tokens": 5}), ProviderResult("b", "m", False),
                                       ProviderResult("c", "m", True, usage={"total_tokens": None})]), 5)

    async def test_workflow_and_consensus_report_tokens(self):
        ps = {n: FakeProvider(n, text="ANSWER: 1", tokens=10) for n in "abc"}
        r = await run_chat(ChatRequest(prompt="Design a comprehensive comparison", mode="consensus"), ps)
        self.assertEqual(r.tokens, 10 * (len(r.results) + len(r.consensus["judge_attempts"])))
        r = await run_chat(ChatRequest(prompt="What is 17*23?", mode="verify"), ps)
        self.assertEqual(r.tokens, 10 * r.calls)


class RowDiagnosticsTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_judge_that_never_judges_is_reported_not_hidden(self):
        qs = generate(3, 1)
        ps = {n: FakeProvider(n, text="ANSWER: nope", tokens=5) for n in "ab"}     # reply is not JSON, so the judge fails
        rep = await ev.evaluate(ps, qs, ["consensus"])
        d = rep["consensus"]["diagnostics"]
        self.assertEqual((d["judged"], d["heuristic_fallbacks"]), (0, 3))
        self.assertEqual(d["judge_participant"], 0)
        text = ev.format_table(rep)
        self.assertIn("similarity fallback 3", text)
        self.assertIn("3 answers were NOT judged", text)
        self.assertEqual(rep["consensus"]["rows"][0]["method"], "heuristic")

    async def test_unreviewed_drafts_and_truncation_are_reported(self):
        qs = generate(2, 1)
        ps = {n: TruncatingProvider(n, needs=10**9, text="ANSWER: 1") for n in "abc"}
        rep = await ev.evaluate(ps, qs, ["verify"])
        # every provider is out of tokens, so nothing answers at all
        self.assertEqual(rep["verify"]["answered"], 0)
        self.assertGreater(rep["verify"]["diagnostics"]["truncated_calls"], 0)

    async def test_draft_without_usable_reviews_is_flagged(self):
        qs = generate(2, 1)
        ps = {n: FakeProvider(n, text="ANSWER: 1") for n in "abc"}                    # reviewers answer in prose, not JSON
        rep = await ev.evaluate(ps, qs, ["verify"])
        self.assertEqual(rep["verify"]["diagnostics"]["unreviewed"], 2)
        self.assertIn("never reviewed", ev.format_table(rep))

    async def test_healthy_run_has_no_warnings_and_shows_cost(self):
        qs = generate(2, 1)
        judge = lambda m: (json.dumps({"final_answer": "ANSWER: 1", "agreements": [], "contradictions": [], "unsupported_claims": [],
                                       "scores": {}, "uncertainties": []}) if "impartial evaluator" in m[0].content else "ANSWER: 1")
        ps = {n: FakeProvider(n, text=judge, tokens=20) for n in "ab"}
        rep = await ev.evaluate(ps, qs, ["consensus"])
        text = ev.format_table(rep)
        self.assertNotIn("WARNING", text)
        self.assertIn("judge decided 2/2", text)
        self.assertGreater(rep["consensus"]["diagnostics"]["tokens_per_question"], 0)
        self.assertIn("95% CI", text)

    async def test_repeat_multiplies_rows_and_keeps_ids_pairable(self):
        qs = generate(3, 1)
        rep = await ev.evaluate({"a": FakeProvider("a", text="ANSWER: 1")}, qs, [], repeat=2)
        rows = rep["single:a"]["rows"]
        self.assertEqual((len(rows), rep["single:a"]["questions"]), (6, 6))
        self.assertEqual({r["id"] for r in rows}, {f"{q['id']}#{i}" for q in qs for i in (1, 2)})

    def test_old_report_rows_without_new_fields_still_summarise(self):
        old = [{"id": "q1", "category": "x", "correct": True, "answered": True, "calls": 1, "latency_s": 1.0, "answer": ""}]
        self.assertEqual(ev._diagnostics(old)["judged"], 0)


class PreflightReasonTests(unittest.IsolatedAsyncioTestCase):
    async def test_cooling_down_and_capped_providers_are_skipped_without_a_request(self):
        from mie.providers.base import ProviderHealth
        cooling = FakeProvider("cooling")
        cooling.health.record_failure(ProviderError("billing", "no credits"))
        capped = FakeProvider("capped")
        capped.health = ProviderHealth(rpd_limit=5, usage_probe=lambda: {"calls_today": 5, "tokens_today": 0})
        ok = FakeProvider("ok", text="OK")
        usable, dropped = await ev.preflight({"cooling": cooling, "capped": capped, "ok": ok}, 5)
        self.assertEqual(set(usable), {"ok"})
        self.assertIn("cooling down", dropped["cooling"])
        self.assertIn("daily request cap", dropped["capped"])
        self.assertEqual((cooling.calls, capped.calls), (0, 0))


if __name__ == "__main__":
    unittest.main()
