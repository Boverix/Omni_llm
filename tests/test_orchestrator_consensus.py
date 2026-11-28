import json
import random
import unittest

from mie.orchestrator import run_chat
from mie.providers.base import ProviderError
from mie.schemas import ChatRequest
from tests.helpers import FakeProvider


def judge_reply(final="Paris", contradict=True):
    def f(messages):
        return json.dumps({
            "final_answer": final, "agreements": ["a"], "uncertainties": ["u"],
            "contradictions": [{"topic": "t", "positions": [{"responses": ["R1"], "claim": "x"}],
                                "resolved": True, "resolution": "r"}] if contradict else [],
            "unsupported_claims": [], "scores": {"R1": {"relevance": 9}},
        })
    return f


def req(**kw):
    return ChatRequest(prompt="Design a comprehensive comparison: capital of France, and explain why", **kw)


class ConsensusFlowTests(unittest.IsolatedAsyncioTestCase):
    async def test_explicit_list_restricts_judge_pool(self):
        ps = {"a": FakeProvider("a", text="Paris"), "b": FakeProvider("b", text="Paris, France"),
              "j": FakeProvider("j", text=judge_reply(), tags=["judge"])}
        r = await run_chat(req(mode="consensus", providers=["a", "b"]), ps, rng=random.Random(0))
        self.assertEqual(ps["j"].calls, 0)  # data never leaves the user's chosen providers
        self.assertEqual(r.consensus["method"], "heuristic")

    async def test_participant_judge_is_flagged(self):
        def smart(messages):
            return judge_reply()(messages) if "impartial evaluator" in messages[0].content else "Paris"
        ps = {"a": FakeProvider("a", text=smart), "b": FakeProvider("b", text=smart)}
        r = await run_chat(req(mode="consensus", providers=["a", "b"]), ps, rng=random.Random(0))
        self.assertEqual(r.consensus["method"], "judge")
        self.assertTrue(r.consensus["judge_is_participant"])
        self.assertTrue(any("self-preference" in w for w in r.consensus["warnings"]))
        self.assertEqual(r.calls, 3)

    async def test_non_participant_judge_from_pool(self):
        ps = {n: FakeProvider(n, text="Paris") for n in "abc"}
        ps["j"] = FakeProvider("j", text=judge_reply(), tags=["judge"])
        r = await run_chat(req(mode="consensus", max_providers=2), ps, rng=random.Random(0))
        self.assertEqual(r.consensus["judge"], "j")
        self.assertFalse(r.consensus["judge_is_participant"])
        self.assertEqual(r.calls, 3)
        self.assertEqual(set(r.consensus["labels"].values()), set(r.attempted))

    async def test_judge_failover_to_second_then_heuristic(self):
        bad = lambda m: "I refuse to output JSON"
        ps = {"a": FakeProvider("a", text="paris is the capital"), "b": FakeProvider("b", text="the capital is paris"),
              "j1": FakeProvider("j1", text=bad), "j2": FakeProvider("j2", text=bad)}
        r = await run_chat(req(mode="consensus", max_providers=2, providers=["a", "b", "j1", "j2"]), ps)
        # explicit list of 4 with k=2 -> a,b answer, j1/j2 are the judge pool
        self.assertEqual(r.consensus["method"], "heuristic")
        self.assertIn("NOT a verification", r.consensus["warnings"][-1])
        self.assertEqual(len(r.consensus["judge_attempts"]), 2)
        self.assertIn(r.answer, ("paris is the capital", "the capital is paris"))

    async def test_single_responder_skips_judge(self):
        ps = {"a": FakeProvider("a", text="Paris"), "b": FakeProvider("b", error=ProviderError("auth", "x"))}
        r = await run_chat(req(mode="consensus"), ps)
        self.assertEqual(r.consensus["method"], "single-response")
        self.assertEqual(r.answer, "Paris")
        self.assertTrue(r.consensus["warnings"])

    async def test_top_up_when_a_provider_fails(self):
        ps = {"a": FakeProvider("a", error=ProviderError("auth", "x"), tags=["strong"]),
              "b": FakeProvider("b", text="Paris"), "c": FakeProvider("c", text="Paris"),
              "d": FakeProvider("d", text="Paris"), "e": FakeProvider("e", text=judge_reply())}
        r = await run_chat(req(mode="consensus", max_providers=2), ps, rng=random.Random(0))
        self.assertGreaterEqual(sum(x.ok for x in r.results), 2)
        self.assertEqual(len(r.attempted), 3)  # 2 chosen + 1 top-up, bounded

    async def test_privacy_applies_to_judge_too(self):
        ps = {"a": FakeProvider("a", text="x1", privacy="no-training"), "b": FakeProvider("b", text="x2", privacy="no-training"),
              "leaky": FakeProvider("leaky", text=judge_reply(), privacy="may-train", tags=["judge"])}
        r = await run_chat(req(mode="consensus", privacy="no-training"), ps)
        self.assertEqual(ps["leaky"].calls, 0)
        self.assertEqual(r.consensus["method"], "heuristic")

    async def test_judge_prompt_hides_provider_names(self):
        ps = {"alpha": FakeProvider("alpha", text="one"), "beta": FakeProvider("beta", text="two"),
              "j": FakeProvider("j", text=judge_reply(), tags=["judge"])}
        await run_chat(req(mode="consensus", max_providers=2), ps)
        sent = ps["j"].last_messages[1].content
        self.assertNotIn("alpha", sent)
        self.assertNotIn("beta", sent)

    async def test_no_responders(self):
        r = await run_chat(req(mode="consensus"), {"a": FakeProvider("a", error=ProviderError("auth", "x"))})
        self.assertIsNone(r.answer)
        self.assertEqual(r.consensus["method"], "none")


class AutoAndMultiTests(unittest.IsolatedAsyncioTestCase):
    async def test_auto_simple_uses_one_provider(self):
        ps = {n: FakeProvider(n) for n in "abc"}
        r = await run_chat(ChatRequest(prompt="hello", mode="auto"), ps)
        self.assertEqual((r.mode, r.requested_mode, r.calls), ("single", "auto", 1))
        self.assertEqual(sum(p.calls for p in ps.values()), 1)

    async def test_auto_complex_escalates_to_consensus(self):
        ps = {n: FakeProvider(n, text="Paris") for n in "abcd"}
        ps["d"] = FakeProvider("d", text=judge_reply())
        r = await run_chat(req(mode="auto"), ps)
        self.assertEqual(r.mode, "consensus")
        self.assertEqual(len(r.attempted), 3)

    async def test_auto_complex_with_one_provider_stays_single(self):
        r = await run_chat(req(mode="auto"), {"a": FakeProvider("a")})
        self.assertEqual(r.mode, "single")

    async def test_multi_respects_max_providers(self):
        ps = {n: FakeProvider(n) for n in "abcde"}
        r = await run_chat(ChatRequest(prompt="x", mode="multi", max_providers=2), ps)
        self.assertEqual(len(r.results), 2)


if __name__ == "__main__":
    unittest.main()
