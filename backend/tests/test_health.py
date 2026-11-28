from app.providers.base import ProviderError, ProviderHealth


class Clock:
    t = 1000.0
    def __call__(self): return self.t


def test_rpm_limit_blocks_then_recovers():
    c = Clock(); h = ProviderHealth(rpm_limit=2, clock=c)
    h.record_attempt(); h.record_attempt()
    assert "RPM" in h.unavailable_reason()
    c.t += 61
    assert h.unavailable_reason() is None


def test_rate_limit_cooldown_uses_retry_after():
    c = Clock(); h = ProviderHealth(clock=c)
    h.record_failure(ProviderError("rate_limit", "x", retry_after=30))
    assert h.unavailable_reason()
    c.t += 31
    assert h.unavailable_reason() is None


def test_circuit_opens_after_threshold_and_resets_on_success():
    c = Clock(); h = ProviderHealth(clock=c, failure_threshold=3)
    for _ in range(2):
        h.record_failure(ProviderError("server", "x"))
    assert h.unavailable_reason() is None
    h.record_success(5)
    for _ in range(3):
        h.record_failure(ProviderError("server", "x"))
    assert h.unavailable_reason()


def test_bad_request_does_not_trip_breaker():
    h = ProviderHealth(failure_threshold=1)
    h.record_failure(ProviderError("bad_request", "x"))
    assert h.unavailable_reason() is None


def test_auth_failure_long_cooldown():
    c = Clock(); h = ProviderHealth(clock=c)
    h.record_failure(ProviderError("auth", "x"))
    c.t += 600
    assert h.unavailable_reason()
