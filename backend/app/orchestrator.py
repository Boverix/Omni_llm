"""Phase 1 orchestration: Mode A (single + failover) and Mode B (parallel fan-out)."""
from __future__ import annotations

import asyncio
import logging

from app.providers.base import Provider, ProviderError
from app.schemas import ChatRequest, ChatResponse, Mode, ProviderResult

log = logging.getLogger("mie.orchestrator")

MAX_PARALLEL = 6
RETRYABLE = {"timeout", "network", "server"}


async def _call(
    p: Provider, req: ChatRequest, timeout: float, retries: int = 1
) -> ProviderResult:
    """Call one provider with bounded retries; always returns a result, never raises."""
    messages = req.to_messages()
    last: ProviderError | None = None
    for attempt in range(retries + 1):
        p.health.record_attempt()
        try:
            res = await p.complete(
                messages, temperature=req.temperature, max_tokens=req.max_tokens, timeout=timeout
            )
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
    return ProviderResult(
        provider=p.name, model=p.model, ok=False, error=str(last), error_kind=last.kind
    )


def _select(
    providers: dict[str, Provider], wanted: list[str] | None
) -> tuple[list[Provider], dict[str, str]]:
    """Pick usable providers (ordered). Returns (usable, skipped-with-reason)."""
    skipped: dict[str, str] = {}
    names = wanted if wanted else list(providers)
    usable: list[Provider] = []
    for n in names:
        p = providers.get(n)
        if p is None:
            skipped[n] = "not configured"
            continue
        reason = p.health.unavailable_reason()
        if reason:
            skipped[n] = reason
        else:
            usable.append(p)
    return usable, skipped


async def run_chat(
    req: ChatRequest, providers: dict[str, Provider], timeout: float = 45.0
) -> ChatResponse:
    usable, skipped = _select(providers, req.providers)
    results: list[ProviderResult] = []
    attempted: list[str] = []

    if req.mode is Mode.single:
        # Failover down the ordered list until one succeeds.
        for p in usable:
            attempted.append(p.name)
            r = await _call(p, req, timeout)
            results.append(r)
            if r.ok:
                return ChatResponse(mode=req.mode, answer=r.text, results=results,
                                    attempted=attempted, skipped=skipped)
        return ChatResponse(mode=req.mode, answer=None, results=results,
                            attempted=attempted, skipped=skipped)

    # Mode B: parallel fan-out, partial results are fine.
    usable = usable[:MAX_PARALLEL]
    attempted = [p.name for p in usable]
    results = list(await asyncio.gather(*(_call(p, req, timeout) for p in usable)))
    # No synthesis yet (Phase 2): `answer` stays None, UI shows each response.
    return ChatResponse(mode=req.mode, answer=None, results=results,
                        attempted=attempted, skipped=skipped)
