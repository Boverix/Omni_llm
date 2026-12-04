"""Learning the provider's real remaining quota from its response headers."""
import time
import unittest

from mie.providers.base import ProviderError, ProviderHealth
from mie.providers.openai_compat import OpenAICompatProvider
from mie.ratelimit import Limits, parse_limits, parse_reset
from mie.routing import classify, headroom, rank
from mie.schemas import ChatRequest, Message
from tests.helpers import FakeProvider, FakeUpstream

OK_BODY = {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}], "usage": {"total_tokens": 3}}


class ParseResetTests(unittest.TestCase):
    def test_the_formats_providers_use(self):
        now = 1_700_000_000.0
        cases = {"30": 30, "1.5": 1.5, "250ms": 0.25, "20s": 20, "1m30s": 90, "2m59.56s": 179.56, "1h": 3600,
                 str(int(now) + 45): 45, str(int(now) * 1000 + 45_000): 45}
        for text, want in cases.items():
            self.assertAlmostEqual(parse_reset(text, now), want, places=1, msg=text)

    def test_iso_timestamps(self):
        now = 1_700_000_000.0
        iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now + 120))
        self.assertAlmostEqual(parse_reset(iso, now), 120, delta=1)

    def test_junk_is_ignored_and_values_are_bounded(self):
        for bad in (None, 5, "", "soon", "1m30", "-5", "nan", "inf", "1e999", "x" * 500, "1s2"):
            self.assertIsNone(parse_reset(bad), repr(bad))
        self.assertEqual(parse_reset("99999999d"), 86400.0)       # capped: a reset further than a day is not believed
        self.assertEqual(parse_reset("1m30s", 0), 90)
        self.assertEqual(parse_reset("2000000000", 2_000_000_100), 0.0)   # already in the past -> now

    def test_hostile_text_is_linear(self):
        start = time.perf_counter()
        for text in ("1" * 60 + "!", "1s" * 30 + "!", "." * 63, "1" * 5000):
            parse_reset(text)
        self.assertLess(time.perf_counter() - start, 0.5)


class ParseLimitsTests(unittest.TestCase):
    def test_openai_style_headers(self):
        lim = parse_limits({"x-ratelimit-limit-requests": "14400", "x-ratelimit-remaining-requests": "14370",
                            "x-ratelimit-reset-requests": "2m59.56s", "x-ratelimit-limit-tokens": "6000",
                            "x-ratelimit-remaining-tokens": "5994", "x-ratelimit-reset-tokens": "7.66s"})
        self.assertEqual((lim.remaining_requests, lim.limit_requests, lim.remaining_tokens, lim.limit_tokens),
                         (14370, 14400, 5994, 6000))
        self.assertAlmostEqual(lim.reset_requests, 179.56, places=1)

    def test_plain_and_ietf_names_count_requests(self):
        self.assertEqual(parse_limits({"x-ratelimit-remaining": "7", "x-ratelimit-limit": "10"}).remaining_requests, 7)
        self.assertEqual(parse_limits({"ratelimit-remaining": "3", "ratelimit-reset": "30"}).reset_requests, 30)

    def test_nothing_reported_or_nonsense(self):
        self.assertIsNone(parse_limits({}))
        self.assertIsNone(parse_limits({"x-ratelimit-remaining-requests": "lots"}))
        self.assertIsNone(parse_limits({"x-ratelimit-remaining-requests": "-1"}))
        self.assertIsNone(parse_limits({"x-ratelimit-remaining-requests": "9" * 40}))
        self.assertIsNone(parse_limits({"x-ratelimit-remaining-requests": "\u0663"}))   # non-ASCII digits are not numbers here
        self.assertIsNone(parse_limits("not a dict"))


class HealthTests(unittest.TestCase):
    def make(self):
        self.t = [1000.0]
        return ProviderHealth(clock=lambda: self.t[0])

    def test_zero_remaining_keeps_the_provider_out_until_the_reset(self):
        h = self.make()
        h.observe_limits(Limits(remaining_requests=0, limit_requests=10, reset_requests=30))
        self.assertIn("no requests left", h.unavailable_reason())
        self.t[0] += 31
        self.assertIsNone(h.unavailable_reason())

    def test_a_later_reply_with_quota_clears_the_block(self):
        h = self.make()
        h.observe_limits(Limits(remaining_tokens=0, reset_tokens=50))
        self.assertIn("tokens", h.unavailable_reason())
        h.observe_limits(Limits(remaining_tokens=900, limit_tokens=1000, reset_tokens=50))
        self.assertIsNone(h.unavailable_reason())
        self.assertAlmostEqual(h.learned_headroom(), 0.9)

    def test_a_count_without_a_reset_goes_stale(self):
        h = self.make()
        h.observe_limits(Limits(remaining_requests=0))
        self.assertIsNotNone(h.unavailable_reason())
        self.t[0] += 61
        self.assertIsNone(h.unavailable_reason())
        self.assertIsNone(h.learned_headroom())

    def test_a_huge_reset_cannot_lock_a_provider_out_for_days(self):
        h = self.make()
        h.observe_limits(Limits(remaining_requests=0, reset_requests=86400))
        self.t[0] += 6 * 3600 + 1
        self.assertIsNone(h.unavailable_reason())

    def test_headroom_is_the_tighter_of_requests_and_tokens(self):
        h = self.make()
        h.observe_limits(Limits(remaining_requests=90, limit_requests=100, reset_requests=60,
                                remaining_tokens=100, limit_tokens=1000, reset_tokens=60))
        self.assertAlmostEqual(h.learned_headroom(), 0.1)
        self.assertEqual(h.snapshot()["reported"]["tokens"]["remaining"], 100)

    def test_no_limit_means_no_fraction(self):
        h = self.make()
        h.observe_limits(Limits(remaining_requests=5, reset_requests=60))
        self.assertIsNone(h.learned_headroom())


class AdapterTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.up = FakeUpstream()
        self.addCleanup(self.up.close)
        self.p = OpenAICompatProvider("x", self.up.url, "k", "m")

    async def call(self):
        return await self.p.complete([Message("user", "hi")], temperature=0, max_tokens=10, timeout=5)

    async def test_headers_of_a_success_are_learned(self):
        self.up.json(200, OK_BODY, {"x-ratelimit-remaining-requests": "5", "x-ratelimit-limit-requests": "10",
                                    "x-ratelimit-reset-requests": "30s"})
        await self.call()
        self.assertAlmostEqual(self.p.health.learned_headroom(), 0.5)

    async def test_a_429_with_zero_remaining_takes_the_provider_out_at_once(self):
        self.up.json(429, {"error": {"message": "slow down"}},
                     {"x-ratelimit-remaining-requests": "0", "x-ratelimit-reset-requests": "20"})
        with self.assertRaises(ProviderError):
            await self.call()
        self.assertIn("no requests left", self.p.health.unavailable_reason())

    async def test_hostile_headers_never_break_a_request(self):
        self.up.json(200, OK_BODY, {"x-ratelimit-remaining-requests": "lots", "x-ratelimit-reset-requests": "9" * 60})
        r = await self.call()
        self.assertTrue(r.ok)
        self.assertIsNone(self.p.health.learned_headroom())
        self.assertIsNone(self.p.health.unavailable_reason())


class RoutingTests(unittest.TestCase):
    def test_a_provider_with_more_reported_headroom_ranks_higher(self):
        a, b = FakeProvider("a"), FakeProvider("b")
        a.health.observe_limits(Limits(remaining_requests=10, limit_requests=100, reset_requests=60))
        b.health.observe_limits(Limits(remaining_requests=90, limit_requests=100, reset_requests=60))
        r = ChatRequest(prompt="hello")
        routing = rank(classify(r), {"a": a, "b": b}, r)
        self.assertEqual([p.name for p in routing.ranked], ["b", "a"])
        self.assertTrue(any("reported headroom" in why for why in routing.reasons["b"]))

    def test_a_provider_reporting_zero_is_excluded_with_the_reason(self):
        a = FakeProvider("a")
        a.health.observe_limits(Limits(remaining_requests=0, reset_requests=60))
        r = ChatRequest(prompt="hello")
        routing = rank(classify(r), {"a": a}, r)
        self.assertEqual(routing.ranked, [])
        self.assertIn("no requests left", routing.excluded["a"])

    def test_headroom_takes_the_tightest_source(self):
        p = FakeProvider("p")
        self.assertIsNone(headroom(p))
        p.health.rpm_limit = 10
        p.health.observe_limits(Limits(remaining_requests=2, limit_requests=10, reset_requests=60))
        self.assertAlmostEqual(headroom(p), 0.2)


class SmokeTests(unittest.IsolatedAsyncioTestCase):
    async def check(self, headers):
        from mie import smoke
        up = FakeUpstream()
        self.addCleanup(up.close)
        up.json(200, {**OK_BODY, "choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]}, headers)
        r = await smoke.check_provider(OpenAICompatProvider("groq", up.url, "k", "m"), check_models=False)
        return r, smoke.format_report([r])

    async def test_the_report_says_whether_limits_are_sent(self):
        r, table = await self.check({"x-ratelimit-remaining-requests": "5", "x-ratelimit-limit-requests": "10"})
        self.assertTrue(r["limits_reported"])
        r2, table2 = await self.check({})
        self.assertFalse(r2["limits_reported"])
        self.assertIn("limits", table.splitlines()[0])
        self.assertEqual(table.splitlines()[1].split()[-2:], ["yes", "yes"])      # usage, limits
        self.assertEqual(table2.splitlines()[1].split()[-2:], ["yes", "no"])
        self.assertEqual(r2["warnings"], [])        # a provider that sends no limits is not a problem


if __name__ == "__main__":
    unittest.main()
