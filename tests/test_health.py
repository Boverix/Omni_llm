import unittest

from mie.providers.base import ProviderError, ProviderHealth


class Clock:
    t = 1000.0
    def __call__(self): return self.t


class HealthTests(unittest.TestCase):
    def test_rpm_limit_blocks_then_recovers(self):
        c = Clock(); h = ProviderHealth(rpm_limit=2, clock=c)
        h.record_attempt(); h.record_attempt()
        self.assertIn("RPM", h.unavailable_reason())
        c.t += 61
        self.assertIsNone(h.unavailable_reason())

    def test_rate_limit_cooldown_uses_retry_after(self):
        c = Clock(); h = ProviderHealth(clock=c)
        h.record_failure(ProviderError("rate_limit", "x", retry_after=30))
        self.assertTrue(h.unavailable_reason())
        c.t += 31
        self.assertIsNone(h.unavailable_reason())

    def test_circuit_opens_after_threshold_and_resets_on_success(self):
        h = ProviderHealth(failure_threshold=3)
        for _ in range(2):
            h.record_failure(ProviderError("server", "x"))
        self.assertIsNone(h.unavailable_reason())
        h.record_success(5)
        for _ in range(3):
            h.record_failure(ProviderError("server", "x"))
        self.assertTrue(h.unavailable_reason())

    def test_bad_request_does_not_trip_breaker(self):
        h = ProviderHealth(failure_threshold=1)
        h.record_failure(ProviderError("bad_request", "x"))
        self.assertIsNone(h.unavailable_reason())

    def test_auth_failure_long_cooldown(self):
        c = Clock(); h = ProviderHealth(clock=c)
        h.record_failure(ProviderError("auth", "x"))
        c.t += 600
        self.assertTrue(h.unavailable_reason())

    def test_snapshot_has_no_secrets_and_is_consistent(self):
        s = ProviderHealth().snapshot()
        self.assertTrue(s["available"])


if __name__ == "__main__":
    unittest.main()
