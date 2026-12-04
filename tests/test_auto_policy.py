"""`auto` mode: complexity scoring and the quota-aware escalation to consensus."""
import os
import time
import unittest
from unittest import mock

from mie import orchestrator
from mie.orchestrator import run_chat
from mie.ratelimit import Limits
from mie.routing import classify
from mie.schemas import ChatRequest
from tests.helpers import FakeProvider
from tests.test_orchestrator_consensus import judge_reply, req


def profile(text):
    return classify(ChatRequest(prompt=text))


class ComplexityTests(unittest.TestCase):
    def test_the_original_strong_signals_still_decide_alone(self):
        self.assertEqual(profile("x" * 900).complexity, "high")
        self.assertEqual(profile("Design a cache").complexity, "high")
        self.assertEqual(profile("calculate the average of this csv in python").complexity, "high")   # two kinds
        self.assertEqual(profile("hello there").complexity, "low")

    def test_weak_signals_add_up(self):
        steps = "Do these:\n1. read the file\n2. list the names\n3. sort them\nFirst, count; then report. Finally, summarise."
        p = profile(steps)
        self.assertEqual(p.complexity, "high")
        self.assertGreaterEqual(p.score, 1.0)
        self.assertTrue(any("list" in s for s in p.signals))

    def test_one_weak_signal_is_not_enough(self):
        self.assertEqual(profile("what is a cat? what is a dog? what is a cow?").complexity, "low")
        self.assertEqual(profile("y" * 500).complexity, "low")

    def test_the_reasons_are_reported(self):
        d = profile("Design a cache").to_dict()
        self.assertEqual(d["complexity"], "high")
        self.assertIn("+1 design/proof wording", d["complexity_signals"])

    def test_scoring_hostile_text_is_fast(self):
        start = time.perf_counter()
        for text in ("\n" * 100_000, "1. " * 40_000, "- " * 50_000, "?" * 100_000, "1+1" * 30_000):
            profile(text)
        self.assertLess(time.perf_counter() - start, 3.0)


class AutoPolicyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        orchestrator.reset_auto_history()
        self.addCleanup(orchestrator.reset_auto_history)
        self.ps = {n: FakeProvider(n, text="Paris") for n in "abc"}
        self.ps["d"] = FakeProvider("d", text=judge_reply())

    async def test_default_escalates_a_complex_task(self):
        r = await run_chat(req(mode="auto"), self.ps)
        self.assertEqual(r.mode, "consensus")
        self.assertEqual(r.routing["auto"]["chose"], "consensus")

    async def test_a_nearly_exhausted_participant_keeps_auto_on_one_provider(self):
        self.ps["a"].health.observe_limits(Limits(remaining_requests=1, limit_requests=100, reset_requests=60))
        r = await run_chat(req(mode="auto"), self.ps)
        self.assertEqual((r.mode, r.calls), ("single", 1))
        self.assertIn("quota low", r.routing["auto"]["why"])

    async def test_the_floor_is_configurable(self):
        self.ps["a"].health.observe_limits(Limits(remaining_requests=10, limit_requests=100, reset_requests=60))
        with mock.patch.dict(os.environ, {"MIE_AUTO_MIN_HEADROOM": "0.05"}):
            self.assertEqual((await run_chat(req(mode="auto"), self.ps)).mode, "consensus")
        with mock.patch.dict(os.environ, {"MIE_AUTO_MIN_HEADROOM": "0.5"}):
            self.assertEqual((await run_chat(req(mode="auto"), self.ps)).mode, "single")

    async def test_an_invalid_setting_falls_back_to_the_default(self):
        with mock.patch.dict(os.environ, {"MIE_AUTO_MIN_HEADROOM": "lots", "MIE_AUTO_CONSENSUS_SHARE": "7"}):
            self.assertEqual((await run_chat(req(mode="auto"), self.ps)).mode, "consensus")

    async def test_the_share_cap_limits_how_often_consensus_is_used(self):
        with mock.patch.dict(os.environ, {"MIE_AUTO_CONSENSUS_SHARE": "0.5"}):
            modes = [(await run_chat(req(mode="auto"), self.ps)).mode for _ in range(6)]
        self.assertEqual(modes[0], "consensus")
        self.assertLessEqual(modes.count("consensus"), 3)
        self.assertIn("single", modes)

    async def test_simple_requests_dilute_the_share(self):
        with mock.patch.dict(os.environ, {"MIE_AUTO_CONSENSUS_SHARE": "0.5"}):
            for _ in range(3):
                await run_chat(ChatRequest(prompt="hello", mode="auto"), self.ps)
            self.assertEqual((await run_chat(req(mode="auto"), self.ps)).mode, "consensus")

    async def test_an_explicit_consensus_request_is_never_throttled(self):
        with mock.patch.dict(os.environ, {"MIE_AUTO_CONSENSUS_SHARE": "0"}):
            self.assertEqual((await run_chat(req(mode="consensus"), self.ps)).mode, "consensus")


if __name__ == "__main__":
    unittest.main()
