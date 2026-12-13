"""Orchestration: routing, Mode A (single+failover), B (multi), consensus (multi + judge), auto."""
from __future__ import annotations

import logging
import os
import random
import threading
from collections import deque

from mie.calls import Budget, _call, _call_grow, _fan_out, judge_results, total_tokens
from mie.assurance import build as build_assurance
from mie.history import fit_history
from mie.providers.base import Provider
from mie.research import augment, gather, map_claims
from mie.streaming import emit
from mie.learning import estimate
from mie.routing import classify, headroom, rank
from mie.schemas import ChatRequest, ChatResponse, ProviderResult
from mie.workflows import run_workflow

log = logging.getLogger("mie.orchestrator")

DEFAULT_MULTI, DEFAULT_CONSENSUS = 6, 3
AUTO_WINDOW = 20                        # how many recent `auto` decisions the escalation share is measured over
_auto_history: deque = deque(maxlen=AUTO_WINDOW)   # True = that request was escalated to consensus
_auto_lock = threading.Lock()


def reset_auto_history() -> None:
    with _auto_lock:
        _auto_history.clear()


def _env_float(name: str, default: float | None, lo: float, hi: float) -> float | None:
    try:
        v = float(os.environ.get(name, ""))
    except ValueError:
        return default
    return v if lo <= v <= hi else default


def _auto_decision(req: ChatRequest, routing) -> tuple[str, str]:
    """`auto`: one routed provider for simple tasks; consensus for complex ones - but only while that is affordable.

    Consensus costs several calls plus a judge. It is skipped (the best single provider answers instead) when
    * a provider that would take part is nearly out of quota (below MIE_AUTO_MIN_HEADROOM, default 0.2), or
    * the share of the last auto requests that already used consensus has reached MIE_AUTO_CONSENSUS_SHARE (off unless set), or
    * (with MIE_ADAPTIVE) the best provider has a proven record on this kind of task: it wins at least MIE_AUTO_TRUST
      (default 75%) of its comparisons, so the other answers would rarely change the result. Its outcomes fade with
      time, so consensus returns on its own and the record is refreshed.
    """
    mode, why = _auto_wanted(req, routing)
    with _auto_lock:
        share = _env_float("MIE_AUTO_CONSENSUS_SHARE", None, 0.0, 1.0)
        if mode == "consensus" and share is not None and _auto_history and sum(_auto_history) / len(_auto_history) >= share:
            mode, why = "single", f"{sum(_auto_history)} of the last {len(_auto_history)} auto requests used consensus (cap {share:.0%})"
        _auto_history.append(mode == "consensus")
    return mode, why


def _auto_wanted(req: ChatRequest, routing) -> tuple[str, str]:
    usable = routing.ranked
    if routing.profile.complexity != "high":
        return "single", "simple task"
    if len(usable) < 2:
        return "single", "fewer than two providers usable"
    floor = _env_float("MIE_AUTO_MIN_HEADROOM", 0.2, 0.0, 1.0)
    k = req.max_providers or DEFAULT_CONSENSUS
    low = [p.name for p in usable[:k] if (h := headroom(p)) is not None and h < floor]
    if low:
        return "single", f"quota low on {', '.join(low)} (below {floor:.0%} headroom): consensus would spend the rest"
    trust = _env_float("MIE_AUTO_TRUST", 0.75, 0.5, 1.0)
    top = estimate(routing.profile.kinds, usable, "quality").get(usable[0].name)
    if top and top.confidence >= 0.5 and top.rate >= trust:
        return "single", (f"{usable[0].name} has a proven record on '{'/'.join(routing.profile.kinds)}' tasks "
                          f"(wins {top.rate:.0%} of its comparisons, {top.seen:.0f} outcomes; MIE_AUTO_TRUST {trust:.0%})")
    return "consensus", "complex task with enough quota"


async def run_chat(
    req: ChatRequest, providers: dict[str, Provider], timeout: float = 45.0, rng: random.Random | None = None,
) -> ChatResponse:
    """One chat. With `max_history_tokens` the conversation is first fitted to the budget (a summary call, if asked for,
    is counted in `calls` and `tokens` and reported in `routing["history"]`)."""
    asked = req
    req, note, extra_calls, extra_tokens = await fit_history(req, providers, timeout)
    sources, research_note = [], None
    if req.research:      # the search uses the user's own words, not the trimmed or summarized history
        sources, research_note = await gather(asked, os.environ)
        if sources:
            req = augment(req, sources)
    resp = await _route_and_run(req, providers, timeout, rng)
    if resp.answer:
        emit("synthesis", {"mode": resp.mode, "text": resp.answer})      # the finished answer, for streams that showed pieces of it
    if research_note is not None:
        resp.research = {**research_note, **(map_claims(resp.answer, sources) if sources else {})}
    try:
        resp.assurance = build_assurance(req, resp)       # deterministic, no provider calls; it must never break an answer
    except Exception:
        log.exception("assurance failed")
    if note:
        resp.routing = {**(resp.routing or {}), "history": note}
    resp.calls += extra_calls
    resp.tokens += extra_tokens
    return resp


async def _route_and_run(req: ChatRequest, providers: dict[str, Provider], timeout: float, rng: random.Random | None
                         ) -> ChatResponse:
    routing = rank(classify(req), providers, req)
    usable = routing.ranked
    mode = req.mode
    auto_note = None
    if mode == "auto":
        mode, why = _auto_decision(req, routing)
        auto_note = {"chose": mode, "why": why}
    base = dict(requested_mode=req.mode, routing=routing.to_dict(), skipped=routing.excluded)
    if auto_note:
        base["routing"]["auto"] = auto_note

    if mode in ("debate", "verify", "agents"):
        resp = await run_workflow(req, routing, timeout, rng)
        resp.requested_mode, resp.routing, resp.skipped = req.mode, base["routing"], routing.excluded
        return resp

    counter = Budget(10**6)   # only counts: how many provider requests this chat really made (retries included)

    if mode == "single":
        results: list[ProviderResult] = []
        for p in usable:  # ranked order = failover order
            r = await (_call_grow if req.grow else _call)(p, req, timeout, budget=counter, role="answer")
            results.append(r)
            if r.ok:
                break
        ok = next((r for r in results if r.ok), None)
        return ChatResponse(mode, ok.text if ok else None, results, [r.provider for r in results],
                            calls=counter.used, tokens=total_tokens(results), **base)

    k = req.max_providers or (DEFAULT_CONSENSUS if mode == "consensus" else DEFAULT_MULTI)
    chosen, spare = usable[:k], usable[k:]
    results = await _fan_out(chosen, req, timeout, counter, req.grow)
    attempted = [p.name for p in chosen]

    if mode == "multi":
        return ChatResponse(mode, None, results, attempted, calls=counter.used, tokens=total_tokens(results), **base)

    # consensus: one bounded top-up round so the judge has at least two answers to compare
    missing = 2 - sum(r.ok for r in results)
    if missing > 0 and spare:
        extra = spare[:missing]
        results += await _fan_out(extra, req, timeout, counter, req.grow)
        attempted += [p.name for p in extra]
        spare = spare[missing:]
    report, judge_attempts = await judge_results(  # candidates are already privacy/health filtered
        req, results, usable, timeout, os.environ.get("JUDGE_PROVIDER") or None, rng, counter)
    report["judge_attempts"] = [{"provider": a.provider, "ok": a.ok, "error_kind": a.error_kind,
                                 "tokens": total_tokens([a])} for a in judge_attempts]
    return ChatResponse(mode, report["final_answer"], results, attempted, consensus=report,
                        calls=counter.used, tokens=total_tokens(results) + total_tokens(judge_attempts), **base)
