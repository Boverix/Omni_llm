"""Orchestration: routing, Mode A (single+failover), B (multi), consensus (multi + judge), auto."""
from __future__ import annotations

import asyncio
import logging
import os
import random

from mie import consensus as cons
from mie.providers.base import Provider, ProviderError
from mie.routing import classify, rank
from mie.schemas import ChatRequest, ChatResponse, ProviderResult

log = logging.getLogger("mie.orchestrator")

RETRYABLE = {"timeout", "network", "server"}
DEFAULT_MULTI, DEFAULT_CONSENSUS = 6, 3


async def _call(p: Provider, req: ChatRequest, timeout: float, retries: int = 1) -> ProviderResult:
    """Call one provider with bounded retries; always returns a result, never raises."""
    messages = req.to_messages()
    last: ProviderError | None = None
    for attempt in range(retries + 1):
        p.health.record_attempt()
        try:
            res = await p.complete(messages, temperature=req.temperature, max_tokens=req.max_tokens, timeout=timeout)
            p.health.record_success(res.latency_ms)
            return res
        except ProviderError as e:
            last = e
            p.health.record_failure(e)
            log.warning("provider=%s attempt=%d kind=%s", p.name, attempt + 1, e.kind)
            if e.kind not in RETRYABLE or p.health.unavailable_reason():
                break
            await asyncio.sleep(0.5 * (attempt + 1))
    assert last is not None
    return ProviderResult(p.name, p.model, False, error=str(last), error_kind=last.kind)


async def _fan_out(ps: list[Provider], req: ChatRequest, timeout: float) -> list[ProviderResult]:
    return list(await asyncio.gather(*(_call(p, req, timeout) for p in ps)))


async def _judge(
    req: ChatRequest, results: list[ProviderResult], pool: list[Provider], timeout: float,
    preferred: str | None, rng: random.Random | None,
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
    judge_req = ChatRequest(messages=cons.build_judge_messages(req.to_messages(), labeled),
                            temperature=0.0, max_tokens=2048)
    participants = {r.provider for r in ok}
    for j in cons.judge_order(pool, participants, preferred)[:2]:  # at most two judge attempts
        res = await _call(j, judge_req, timeout)
        attempts.append(res)
        if not res.ok:
            continue
        try:
            parsed = cons.parse_judge(res.text, set(labeled))
        except cons.JudgeParseError as e:
            report["warnings"].append(f"judge {j.name} returned unusable output ({e})")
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


async def run_chat(
    req: ChatRequest, providers: dict[str, Provider], timeout: float = 45.0, rng: random.Random | None = None,
) -> ChatResponse:
    routing = rank(classify(req), providers, req)
    usable = routing.ranked
    mode = req.mode
    if mode == "auto":  # simple tasks -> one routed provider; complex -> consensus of the best few
        mode = "consensus" if routing.profile.complexity == "high" and len(usable) >= 2 else "single"
    base = dict(requested_mode=req.mode, routing=routing.to_dict(), skipped=routing.excluded)

    if mode == "single":
        results: list[ProviderResult] = []
        for p in usable:  # ranked order = failover order
            r = await _call(p, req, timeout)
            results.append(r)
            if r.ok:
                break
        ok = next((r for r in results if r.ok), None)
        return ChatResponse(mode, ok.text if ok else None, results, [r.provider for r in results],
                            calls=len(results), **base)

    k = req.max_providers or (DEFAULT_CONSENSUS if mode == "consensus" else DEFAULT_MULTI)
    chosen, spare = usable[:k], usable[k:]
    results = await _fan_out(chosen, req, timeout)
    attempted = [p.name for p in chosen]

    if mode == "multi":
        return ChatResponse(mode, None, results, attempted, calls=len(results), **base)

    # consensus: one bounded top-up round so the judge has at least two answers to compare
    missing = 2 - sum(r.ok for r in results)
    if missing > 0 and spare:
        extra = spare[:missing]
        results += await _fan_out(extra, req, timeout)
        attempted += [p.name for p in extra]
        spare = spare[missing:]
    report, judge_attempts = await _judge(  # candidates are already privacy/health filtered
        req, results, usable, timeout, os.environ.get("JUDGE_PROVIDER") or None, rng)
    report["judge_attempts"] = [{"provider": a.provider, "ok": a.ok, "error_kind": a.error_kind} for a in judge_attempts]
    return ChatResponse(mode, report["final_answer"], results, attempted, consensus=report,
                        calls=len(results) + len(judge_attempts), **base)
