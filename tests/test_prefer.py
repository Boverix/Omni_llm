import unittest

from mie import evaluate as ev
from mie.orchestrator import run_chat
from mie.providers.base import ProviderError, ProviderHealth
from mie.providers.registry import build_providers
from mie.routing import classify, rank
from mie.schemas import ChatRequest
from tests.helpers import FakeProvider


def keyed(*names, **extra):
    env = {}
    for n in names:
        env[f"{n.upper()}_API_KEY"], env[f"{n.upper()}_MODEL"] = "k", "m"
    env.update(extra)
    return build_providers(env)


class RegistryTests(unittest.TestCase):
    def test_priorities_follow_the_list(self):
        ps = keyed("gemini", "groq", "nvidia", MIE_PREFER="groq, NVIDIA ,groq,unknown")
        self.assertEqual({n: p.priority for n, p in ps.items()}, {"groq": 0, "nvidia": 1, "gemini": None})

    def test_unset_means_no_priorities(self):
        self.assertTrue(all(p.priority is None for p in keyed("gemini", "groq").values()))


class RoutingTests(unittest.TestCase):
    def order(self, ps, **req):
        r = ChatRequest(prompt="hello", **req)
        return [p.name for p in rank(classify(r), ps, r).ranked]

    def test_without_a_preference_ties_break_alphabetically(self):
        self.assertEqual(self.order(keyed("gemini", "groq", "nvidia")), ["gemini", "groq", "nvidia"])

    def test_preference_decides_the_order(self):
        self.assertEqual(self.order(keyed("gemini", "groq", "nvidia", MIE_PREFER="groq,nvidia")), ["groq", "nvidia", "gemini"])

    def test_preference_outranks_tags_and_latency(self):
        ps = keyed("gemini", "groq", MIE_PREFER="groq", GEMINI_TAGS="fast,strong,code,reasoning")
        ps["gemini"].health.last_latency_ms = 50
        self.assertEqual(self.order(ps), ["groq", "gemini"])

    def test_an_explicit_provider_list_keeps_the_callers_order(self):
        ps = keyed("gemini", "groq", MIE_PREFER="groq")
        self.assertEqual(self.order(ps, providers=["gemini", "groq"]), ["gemini", "groq"])

    def test_a_preferred_provider_near_its_daily_cap_yields(self):
        ps = keyed("gemini", "groq", MIE_PREFER="groq")
        ps["groq"].health = ProviderHealth(rpd_limit=100, usage_probe=lambda: {"calls_today": 95, "tokens_today": 0})
        self.assertEqual(self.order(ps), ["gemini", "groq"])
        ps["groq"].health = ProviderHealth(rpd_limit=100, usage_probe=lambda: {"calls_today": 10, "tokens_today": 0})
        self.assertEqual(self.order(ps), ["groq", "gemini"])

    def test_an_unavailable_preferred_provider_is_simply_excluded(self):
        ps = keyed("gemini", "groq", MIE_PREFER="groq")
        ps["groq"].health.record_failure(ProviderError("auth", "x"))
        r = ChatRequest(prompt="hello")
        out = rank(classify(r), ps, r)
        self.assertEqual([p.name for p in out.ranked], ["gemini"])
        self.assertIn("groq", out.excluded)

    def test_the_reason_is_visible_in_the_routing_explanation(self):
        ps = keyed("gemini", "groq", MIE_PREFER="groq")
        r = ChatRequest(prompt="hello")
        self.assertTrue(any("preferred (MIE_PREFER #1)" in x for x in rank(classify(r), ps, r).reasons["groq"]))


class EndToEndTests(unittest.IsolatedAsyncioTestCase):
    async def test_single_mode_uses_the_preferred_provider_and_falls_back_when_it_fails(self):
        fakes = {n: FakeProvider(n, text=f"from {n}") for n in ("a", "b", "c")}
        fakes["c"].priority, fakes["b"].priority = 0, 1
        r = await run_chat(ChatRequest(prompt="hello"), fakes)
        self.assertEqual((r.answer, fakes["a"].calls, fakes["b"].calls), ("from c", 0, 0))
        fakes["c"].error = ProviderError("auth", "x")
        r = await run_chat(ChatRequest(prompt="hello"), fakes)
        self.assertEqual(r.answer, "from b")                                    # next preference, not alphabetical

    async def test_consensus_asks_the_preferred_providers(self):
        fakes = {n: FakeProvider(n, text="x") for n in ("a", "b", "c", "d")}
        fakes["d"].priority, fakes["c"].priority, fakes["b"].priority = 0, 1, 2
        r = await run_chat(ChatRequest(prompt="Design a comprehensive comparison", mode="consensus", max_providers=2), fakes)
        self.assertEqual(sorted(r.attempted), ["c", "d"])


def report_with(**accuracy):
    out = {}
    for name, (acc, calls, lo, hi) in accuracy.items():
        out[f"single:{name}"] = {"accuracy": acc, "ci95": [lo, hi], "calls": calls, "avg_latency_s": 1.0, "answered": 32, "questions": 32,
                                 "by_category": {}, "diagnostics": ev._diagnostics([]), "rows": []}
    return out


class SuggestionTests(unittest.TestCase):
    def test_orders_by_accuracy_then_calls(self):
        text = "\n".join(ev.suggest(report_with(gemini=(0.69, 32, 0.51, 0.82), groq=(0.91, 32, 0.76, 0.97), nvidia=(0.875, 32, 0.72, 0.95))))
        self.assertIn("MIE_PREFER=groq,nvidia,gemini", text)
        self.assertIn("JUDGE_PROVIDER=groq", text)

    def test_close_results_are_flagged_as_a_hint(self):
        text = "\n".join(ev.suggest(report_with(groq=(0.91, 32, 0.76, 0.97), nvidia=(0.875, 32, 0.72, 0.95))))
        self.assertIn("within each other's confidence interval", text)

    def test_clear_gap_is_not_hedged_and_ties_prefer_fewer_calls(self):
        clear = "\n".join(ev.suggest(report_with(a=(0.95, 32, 0.85, 0.99), b=(0.30, 32, 0.17, 0.47))))
        self.assertNotIn("confidence interval", clear)
        tie = "\n".join(ev.suggest(report_with(a=(0.9, 40, 0.8, 0.95), b=(0.9, 32, 0.8, 0.95))))
        self.assertIn("MIE_PREFER=b,a", tie)

    def test_nothing_to_suggest_with_fewer_than_two_providers_and_it_appears_in_the_table(self):
        self.assertEqual(ev.suggest(report_with(a=(0.9, 32, 0.8, 0.95))), [])
        rep = report_with(a=(0.9, 32, 0.8, 0.95), b=(0.5, 32, 0.3, 0.7))
        self.assertIn("MIE_PREFER=a,b", ev.format_table(rep))


if __name__ == "__main__":
    unittest.main()
