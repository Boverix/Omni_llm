"""Shared call helpers: bounded retries, call budgets, fan-out and the consensus judge."""
from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import logging
import random
import time
from dataclasses import dataclass, field
from typing import Callable

from mie import consensus as cons
from mie.learning import JUDGE_KIND, bias
from mie.providers.base import Provider, ProviderError
from mie.retry import backoff_delay
from mie.schemas import ChatRequest, ProviderResult
from mie.streaming import CANCEL, WANT_TOKENS, emit

log = logging.getLogger("mie.calls")
RETRYABLE = {"timeout", "network", "server", "overloaded"}
MAX_RETRY_WAIT = 10.0  # if the provider asks for longer, fail over instead of blocking the request
_sleep = asyncio.sleep  # module-level so tests can replace it


REQUEST_ID: contextvars.ContextVar[str] = contextvars.ContextVar("mie_request_id", default="")


@dataclass
class CallEvent:
    """One attempt against one provider (success or failure, retries counted separately)."""
    provider: str
    model: str
    ok: bool
    latency_ms: int
    error_kind: str | None = None
    usage: dict = field(default_factory=dict)
    ts: float = field(default_factory=time.time)
    request_id: str = ""


_observers: list[Callable[[CallEvent], None]] = []


def add_observer(fn: Callable[[CallEvent], None]) -> Callable[[], None]:
    """Register a call observer; returns a function that unregisters it."""
    _observers.append(fn)
    return lambda: _observers.remove(fn) if fn in _observers else None


def _emit(ev: CallEvent) -> None:
    ev.request_id = REQUEST_ID.get()
    for fn in list(_observers):
        try:
            fn(ev)
        except Exception:  # an observer must never break a request
            log.exception("call observer failed")


GROW_CAP = 8192   # largest max_tokens an internal (judge/reviewer) call is retried with


def total_tokens(results) -> int:
    """Sum of reported token usage over provider results (unreported counts as 0)."""
    return sum(int((getattr(r, "usage", None) or {}).get("total_tokens") or 0) for r in results)


async def _call_grow(p: Provider, req: ChatRequest, timeout: float, budget: "Budget | None" = None,
                     role: str | None = None) -> ProviderResult:
    """_call, plus one retry with a doubled token budget when the model ran out of tokens before answering.

    Reasoning models spend max_tokens on hidden thinking; for calls we size ourselves (judge, reviewers) a too-small budget
    must not silently turn into a failed review. The retry is a real call: it is charged to the budget and counted in quotas.
    """
    res = await _call(p, req, timeout, budget=budget, role=role)
    if res.error_kind == "truncated" and req.max_tokens < GROW_CAP:
        res = await _call(p, dataclasses.replace(req, max_tokens=min(GROW_CAP, req.max_tokens * 2)), timeout, budget=budget, role=role)
    return res


async def list_models_tracked(p: Provider, timeout: float = 15.0) -> list[str]:
    """provider.list_models(), reported to call observers so the request counts towards quotas and metrics.

    Deliberately NOT charged to the provider's health: a provider without a /models endpoint is still a working provider.
    """
    start = time.monotonic()
    try:
        names = await p.list_models(timeout)
    except ProviderError as e:
        _emit(CallEvent(p.name, p.model, False, int((time.monotonic() - start) * 1000), error_kind=e.kind))
        raise
    _emit(CallEvent(p.name, p.model, True, int((time.monotonic() - start) * 1000)))
    return names


class Budget:
    """Hard cap on provider calls for one request (retries and judge calls included)."""
    def __init__(self, max_calls: int):
        self.max, self.used = max_calls, 0

    def remaining(self) -> int:
        return self.max - self.used

    def take(self) -> bool:
        if self.used >= self.max:
            return False
        self.used += 1
        return True

    def to_dict(self) -> dict:
        return {"max_calls": self.max, "used": self.used}


async def _call(
    p: Provider, req: ChatRequest, timeout: float, retries: int = 1, budget: "Budget | None" = None,
    role: str | None = None,
) -> ProviderResult:
    """Call one provider with bounded retries; always returns a result, never raises.

    Every attempt (retries included) is charged to `budget` when one is given.

    On a streamed request (see mie/streaming.py) a `status` event marks the start of each attempt. `role` names what the call
    is for ("answer", "reasoning", ...); when the request also asked for tokens, a call with a role is made in streaming mode
    and each piece of its text is sent as a `token` event. Calls without a role (judge, reviewers: JSON for machines) never
    stream tokens. A cancelled request makes no further attempts and costs nothing."""
    messages = req.to_messages()
    last: ProviderError | None = None
    cancel = CANCEL.get()
    live = role is not None and WANT_TOKENS.get() and getattr(p, "supports_stream", False)
    for attempt in range(retries + 1):
        if cancel is not None and cancel.is_set():
            emit("status", {"provider": p.name, "role": role, "state": "cancelled"})
            return ProviderResult(p.name, p.model, False, error="cancelled by the client", error_kind="cancelled")
        if budget is not None and not budget.take():
            if last is not None:
                break
            return ProviderResult(p.name, p.model, False, error="call budget exhausted", error_kind="budget")
        p.health.record_attempt()
        start = time.monotonic()
        emit("status", {"provider": p.name, "role": role, "state": "restarted" if attempt else "started"})
        extra = {}
        if live:
            first = []

            def on_delta(text: str, name=p.name) -> None:
                if not first:
                    first.append(1)
                    emit("status", {"provider": name, "role": role, "state": "streaming"})
                emit("token", {"provider": name, "role": role, "text": text})
            extra = {"on_delta": on_delta, "cancel": cancel}
        try:
            res = await p.complete(messages, temperature=req.temperature, max_tokens=req.max_tokens,
                                   timeout=p.timeout or timeout, **extra)
            p.health.record_success(res.latency_ms)
            _emit(CallEvent(p.name, p.model, True, res.latency_ms, usage=dict(res.usage or {})))
            return res
        except ProviderError as e:
            last = e
            p.health.record_failure(e)
            _emit(CallEvent(p.name, p.model, False, int((time.monotonic() - start) * 1000), error_kind=e.kind))
            log.warning("provider=%s attempt=%d kind=%s", p.name, attempt + 1, e.kind)
            if e.kind == "cancelled":
                emit("status", {"provider": p.name, "role": role, "state": "cancelled"})
            if attempt == retries or e.kind not in RETRYABLE or p.health.unavailable_reason():
                break  # out of attempts, not worth retrying, or the provider asked us to stay away
            delay = backoff_delay(attempt + 1, e.retry_after)
            if delay > MAX_RETRY_WAIT:
                break
            await _sleep(delay)
    assert last is not None
    return ProviderResult(p.name, p.model, False, error=str(last), error_kind=last.kind)


async def _fan_out(
    ps: list[Provider], req: ChatRequest, timeout: float, budget: "Budget | None" = None, grow: bool = False,
    role: str | None = "answer",
) -> list[ProviderResult]:
    call = _call_grow if grow else _call
    return list(await asyncio.gather(*(call(p, req, timeout, budget=budget, role=role) for p in ps)))


async def judge_results(
    req: ChatRequest, results: list[ProviderResult], pool: list[Provider], timeout: float,
    preferred: str | None, rng: random.Random | None, budget: "Budget | None" = None,
) -> tuple[dict, list[ProviderResult]]:
    """Consolidate responses. The report's `judge_calls` counts every attempt made, retries and token-growth retries included."""
    budget = budget or Budget(10**6)
    used_before = budget.used
    report, attempts = await _judge_inner(req, results, pool, timeout, preferred, rng, budget)
    report["judge_calls"] = budget.used - used_before
    return report, attempts


async def _judge_inner(
    req: ChatRequest, results: list[ProviderResult], pool: list[Provider], timeout: float,
    preferred: str | None, rng: random.Random | None, budget: "Budget",
) -> tuple[dict, list[ProviderResult]]:
    """Consolidate responses. Returns (consensus report, judge attempts)."""
    ok = [r for r in results if r.ok]
    texts = [r.text for r in ok]
    report: dict = {
        "responders": [r.provider for r in ok],
        "agreement": cons.mean_agreement(texts),
        "agreement_note": "lexical overlap between responses; a diagnostic, not a measure of correctness",
        "method": None, "judge": None, "judge_is_participant": None,
        "final_answer": None, "agreements": [], "contradictions": [], "unsupported_claims": [],
        "scores": {}, "uncertainties": [], "labels": {}, "warnings": [],
    }
    attempts: list[ProviderResult] = []
    if not ok:
        report["method"] = "none"
        return report, attempts
    if len(ok) == 1:
        report.update(method="single-response", final_answer=ok[0].text)
        report["warnings"].append("only one provider answered; nothing to compare or verify")
        return report, attempts

    labeled = cons.label_results(results, rng)
    report["labels"] = {k: r.provider for k, r in labeled.items()}
    judge_req = ChatRequest(messages=cons.build_judge_messages(req.to_messages(), labeled, req.judge_style),
                            temperature=0.0, max_tokens=2048)
    participants = {r.provider for r in ok}
    for j in cons.judge_order(pool, participants, preferred, bias([JUDGE_KIND], pool, "reliability"))[:2]:  # at most two judge attempts
        res = await _call_grow(j, judge_req, timeout, budget=budget)
        attempts.append(res)
        if not res.ok:
            continue
        try:
            parsed = cons.parse_judge(res.text, set(labeled))
        except (cons.JudgeParseError, RecursionError) as e:   # the reply is hostile input; nothing may escape
            report["warnings"].append(f"judge {j.name} returned unusable output ({type(e).__name__})")
            continue
        report.update(parsed, method="judge", judge=j.name, judge_is_participant=j.name in participants)
        if report["judge_is_participant"]:
            report["warnings"].append("judge also produced one of the compared answers (possible self-preference)")
        return report, attempts

    i = cons.heuristic_pick(texts)
    report.update(method="heuristic", final_answer=texts[i])
    report["warnings"].append(
        f"no judge available; picked the response most similar to the others ({ok[i].provider}). "
        "This is NOT a verification of correctness.")
    return report, attempts


