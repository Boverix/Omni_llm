import time

from app.orchestrator import run_chat
from app.providers.base import ProviderError
from app.schemas import ChatRequest, Mode


def req(**kw):
    return ChatRequest(prompt="q", **kw)


async def test_single_failover_to_next(fake):
    a = fake("a", error=ProviderError("auth", "bad key"))
    b = fake("b", text="from b")
    r = await run_chat(req(mode=Mode.single), {"a": a, "b": b})
    assert r.answer == "from b" and r.attempted == ["a", "b"]
    assert [x.ok for x in r.results] == [False, True]


async def test_single_all_fail(fake):
    r = await run_chat(req(mode=Mode.single), {"a": fake("a", error=ProviderError("auth", "x"))})
    assert r.answer is None and not r.results[0].ok


async def test_multi_runs_in_parallel(fake):
    ps = {n: fake(n, delay=0.3) for n in "abcd"}
    t = time.monotonic()
    r = await run_chat(req(mode=Mode.multi), ps)
    assert time.monotonic() - t < 0.9  # sequential would be >= 1.2s
    assert len(r.results) == 4 and all(x.ok for x in r.results)


async def test_multi_partial_failure_still_returns_others(fake):
    ps = {"a": fake("a"), "b": fake("b", error=ProviderError("auth", "x"))}
    r = await run_chat(req(mode=Mode.multi), ps)
    assert sorted(x.ok for x in r.results) == [False, True]


async def test_skips_unavailable_and_unknown(fake):
    a = fake("a")
    a.health.record_failure(ProviderError("auth", "x"))  # cooling down
    r = await run_chat(req(mode=Mode.multi, providers=["a", "zzz", "b"]), {"a": a, "b": fake("b")})
    assert r.attempted == ["b"]
    assert set(r.skipped) == {"a", "zzz"} and a.calls == 0


async def test_retry_is_bounded_for_transient_errors(fake):
    a = fake("a", error=ProviderError("server", "boom"))
    await run_chat(req(mode=Mode.single), {"a": a})
    assert a.calls == 2  # 1 try + 1 retry, never more


async def test_no_retry_for_rate_limit_or_bad_request(fake):
    a = fake("a", error=ProviderError("rate_limit", "slow", retry_after=5))
    await run_chat(req(mode=Mode.single), {"a": a})
    assert a.calls == 1
