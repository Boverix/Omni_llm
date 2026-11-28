"""Shared call helpers: bounded retries, call budgets, fan-out and the consensus judge."""
from __future__ import annotations

import asyncio
import logging
import random

from mie import consensus as cons
from mie.providers.base import Provider, ProviderError
from mie.schemas import ChatRequest, ProviderResult

log = logging.getLogger("mie.calls")
RETRYABLE = {"timeout", "network", "server"}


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
    p: Provider, req: ChatRequest, timeout: float, retries: int = 1, budget: "Budget | None" = None
) -> ProviderResult:
    """Call one provider with bounded retries; always returns a result, never raises.

    Every attempt (retries included) is charged to `budget` when one is given."""
    messages = req.to_messages()
    last: ProviderError | None = None
    for attempt in range(retries + 1):
        if budget is not None and not budget.take():
            if last is not None:
                break
            return ProviderResult(p.name, p.model, False, error="call budget exhausted", error_kind="budget")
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


async def _fan_out(
    ps: list[Provider], req: ChatRequest, timeout: float, budget: "Budget | None" = None
) -> list[ProviderResult]:
    return list(await asyncio.gather(*(_call(p, req, timeout, budget=budget) for p in ps)))


async def judge_results(
    req: ChatRequest, results: list[ProviderResult], pool: list[Provider], timeout: float,
    preferred: str | None, rng: random.Random | None, budget: "Budget | None" = None,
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
        res = await _call(j, judge_req, timeout, budget=budget)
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


