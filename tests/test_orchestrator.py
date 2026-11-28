import time
import unittest

from mie.orchestrator import run_chat
from mie.providers.base import ProviderError
from mie.schemas import ChatRequest
from tests.helpers import FakeProvider


def req(**kw):
    return ChatRequest(prompt="q", **kw)


class OrchestratorTests(unittest.IsolatedAsyncioTestCase):
    async def test_single_failover_to_next(self):
        a, b = FakeProvider("a", error=ProviderError("auth", "bad key")), FakeProvider("b", text="from b")
        r = await run_chat(req(mode="single"), {"a": a, "b": b})
        self.assertEqual((r.answer, r.attempted), ("from b", ["a", "b"]))
        self.assertEqual([x.ok for x in r.results], [False, True])

    async def test_single_all_fail(self):
        r = await run_chat(req(mode="single"), {"a": FakeProvider("a", error=ProviderError("auth", "x"))})
        self.assertIsNone(r.answer)
        self.assertFalse(r.results[0].ok)

    async def test_multi_runs_in_parallel(self):
        ps = {n: FakeProvider(n, delay=0.3) for n in "abcd"}
        t = time.monotonic()
        r = await run_chat(req(mode="multi"), ps)
        self.assertLess(time.monotonic() - t, 0.9)  # sequential would take >= 1.2s
        self.assertTrue(len(r.results) == 4 and all(x.ok for x in r.results))

    async def test_multi_partial_failure(self):
        ps = {"a": FakeProvider("a"), "b": FakeProvider("b", error=ProviderError("auth", "x"))}
        r = await run_chat(req(mode="multi"), ps)
        self.assertEqual(sorted(x.ok for x in r.results), [False, True])

    async def test_skips_unavailable_and_unknown(self):
        a = FakeProvider("a")
        a.health.record_failure(ProviderError("auth", "x"))
        r = await run_chat(req(mode="multi", providers=["a", "zzz", "b"]), {"a": a, "b": FakeProvider("b")})
        self.assertEqual(r.attempted, ["b"])
        self.assertEqual(set(r.skipped), {"a", "zzz"})
        self.assertEqual(a.calls, 0)

    async def test_retry_is_bounded_for_transient_errors(self):
        a = FakeProvider("a", error=ProviderError("server", "boom"))
        await run_chat(req(mode="single"), {"a": a})
        self.assertEqual(a.calls, 2)  # one try + one retry, never more

    async def test_no_retry_for_rate_limit(self):
        a = FakeProvider("a", error=ProviderError("rate_limit", "slow", retry_after=5))
        await run_chat(req(mode="single"), {"a": a})
        self.assertEqual(a.calls, 1)


if __name__ == "__main__":
    unittest.main()
