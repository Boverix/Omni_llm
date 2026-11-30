"""Orchestration: routing, Mode A (single+failover), B (multi), consensus (multi + judge), auto."""
from __future__ import annotations

import logging
import os
import random

from mie.calls import Budget, _call, _call_grow, _fan_out, judge_results, total_tokens
from mie.providers.base import Provider
from mie.routing import classify, rank
from mie.schemas import ChatRequest, ChatResponse, ProviderResult
from mie.workflows import run_workflow

log = logging.getLogger("mie.orchestrator")

DEFAULT_MULTI, DEFAULT_CONSENSUS = 6, 3


async def run_chat(
    req: ChatRequest, providers: dict[str, Provider], timeout: float = 45.0, rng: random.Random | None = None,
) -> ChatResponse:
    routing = rank(classify(req), providers, req)
    usable = routing.ranked
    mode = req.mode
    if mode == "auto":  # simple tasks -> one routed provider; complex -> consensus of the best few
        mode = "consensus" if routing.profile.complexity == "high" and len(usable) >= 2 else "single"
    base = dict(requested_mode=req.mode, routing=routing.to_dict(), skipped=routing.excluded)

    if mode in ("debate", "verify", "agents"):
        resp = await run_workflow(req, routing, timeout, rng)
        resp.requested_mode, resp.routing, resp.skipped = req.mode, base["routing"], routing.excluded
        return resp

    counter = Budget(10**6)   # only counts: how many provider requests this chat really made (retries included)

    if mode == "single":
        results: list[ProviderResult] = []
        for p in usable:  # ranked order = failover order
            r = await (_call_grow if req.grow else _call)(p, req, timeout, budget=counter)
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
