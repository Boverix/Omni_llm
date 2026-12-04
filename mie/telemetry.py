"""Glue: records every provider attempt and every run, enforces retention, renders metrics.

Privacy: without `store_content`, nothing the user typed or any model produced is persisted - only
timings, provider names, error kinds, token counts and workflow outcome flags.
"""
from __future__ import annotations

import time

from mie.calls import CallEvent, add_observer
from mie.providers.base import Provider
from mie.quota import UsageTracker
from mie.schemas import ChatRequest, ChatResponse
from mie.store import Store

PURGE_EVERY_S = 6 * 3600
SKILL_DAYS = 30        # judge scores older than this no longer influence routing
SKILL_CACHE_S = 60.0   # routing reads one cached table instead of querying per request
RESYNC_S = 30.0   # how often usage totals are re-read from the database (other processes also record into it)


def summarize(resp: ChatResponse, cache_state: str | None = None) -> dict:
    """Content-free outcome summary of a response (safe to persist without content storage)."""
    meta: dict = {}
    if cache_state:
        meta["cache"] = cache_state
    if resp.routing:
        prof = resp.routing.get("profile", {})
        meta["task_kinds"], meta["complexity"] = prof.get("kinds"), prof.get("complexity")
    w, c = resp.workflow, resp.consensus
    if w:
        meta.update(workflow=w.get("name"), revised=bool(w.get("revised")), converged=bool(w.get("converged")),
                    rounds_run=w.get("rounds_run"), warnings=len(w.get("warnings", [])),
                    tool_mismatches=sum(1 for t in w.get("tool_checks", []) if t.get("match") is False))
    if c:
        meta.update(consensus_method=c.get("method"), judge_is_participant=c.get("judge_is_participant"))
    return meta


def judged_scores(resp: ChatResponse) -> list[tuple[str, str, float]]:
    """(provider, task kind, score 0-1) for each answer the consensus judge rated. Numbers and names only.

    The judge's own answer is left out when it also took part: judges favour their own writing."""
    c = resp.consensus
    if not c or c.get("method") != "judge" or not resp.routing:
        return []
    kinds = resp.routing.get("profile", {}).get("kinds") or ["general"]
    out = []
    for label, dims in (c.get("scores") or {}).items():
        provider, values = (c.get("labels") or {}).get(label), [v for v in dims.values() if isinstance(v, (int, float))]
        if not provider or not values or (c.get("judge_is_participant") and provider == c.get("judge")):
            continue
        out += [(provider, k, sum(values) / len(values) / 10.0) for k in kinds]
    return out


class Telemetry:
    def __init__(self, store: Store, retention_days: int | None = None, tracker: UsageTracker | None = None,
                 resync_seconds: float = RESYNC_S, adaptive: bool = False):
        self.store, self.retention_days, self.resync_seconds = store, retention_days, resync_seconds
        self.adaptive = adaptive
        self._skill: dict = {}
        self._skill_at = float("-inf")
        self._last_sync = time.monotonic()
        self.tracker = tracker or UsageTracker()
        self.tracker.seed(store)
        self._last_purge = 0.0
        self._detach = None
        self.maybe_purge()

    def attach(self, providers: dict[str, Provider]) -> None:
        """Hook quota probes into each provider and start observing calls. Idempotent."""
        for name, p in providers.items():
            p.health.usage_probe = lambda n=name: self._usage(n)
            if self.adaptive:
                p.skill_probe = lambda kind, n=name: self.skill().get((n, kind))
        if self._detach is None:
            self._detach = add_observer(self.on_call)

    def skill(self) -> dict:
        """(provider, kind) -> (mean judge score, answers judged), cached briefly."""
        if time.monotonic() - self._skill_at >= SKILL_CACHE_S:
            try:
                self._skill = self.store.skill(time.time() - SKILL_DAYS * 86400)
            except Exception:   # a locked database must never break routing
                pass
            self._skill_at = time.monotonic()
        return self._skill

    def _usage(self, provider: str) -> dict:
        """Current counters. Calls made by OTHER processes (smoke, evaluate, a second server) are only in the database,
        so the totals are rebuilt from it every `resync_seconds`."""
        if time.monotonic() - self._last_sync >= self.resync_seconds:
            self._last_sync = time.monotonic()
            try:
                self.tracker.seed(self.store)
            except Exception:   # a locked or closed database must never break a request
                pass
        return self.tracker.usage(provider)

    def detach(self) -> None:
        if self._detach:
            self._detach()
            self._detach = None

    def on_call(self, ev: CallEvent) -> None:
        self.tracker.record(ev.provider, (ev.usage or {}).get("total_tokens"), ev.ts)
        self.store.add_call(ev)

    def record_run(self, req: ChatRequest, resp: ChatResponse, request_id: str, latency_ms: int,
                   cache_state: str | None = None) -> None:
        question = "\n".join(f"[{m.role}] {m.content}" for m in req.to_messages())
        self.store.add_run(request_id=request_id, mode=resp.mode, requested_mode=resp.requested_mode or req.mode,
                           ok=resp.answer is not None or bool(resp.results and any(r.ok for r in resp.results)),
                           calls=resp.calls, latency_ms=latency_ms, privacy=req.privacy, meta=summarize(resp, cache_state),
                           prompt=question, answer=resp.answer, report=resp.to_dict())
        try:
            if (rows := judged_scores(resp)):
                self.store.add_judgments(rows)
        except Exception:
            pass
        self.maybe_purge()

    def maybe_purge(self) -> None:
        if not self.retention_days or time.time() - self._last_purge < PURGE_EVERY_S:
            return
        self._last_purge = time.time()
        self.store.purge(time.time() - self.retention_days * 86400)

    def metrics(self, hours: float = 24) -> dict:
        m = self.store.metrics(time.time() - hours * 3600)
        for p in m["providers"]:
            p["usage_today"] = self._usage(p["provider"])
        m["skill"] = [{"provider": p, "kind": k, "mean_score": mean, "judged": n, "used_for_routing": self.adaptive}
                      for (p, k), (mean, n) in sorted(self.store.skill(time.time() - SKILL_DAYS * 86400).items())]
        m["window_hours"] = hours
        m["content_stored"] = self.store.store_content
        return m

    @staticmethod
    def prometheus(m: dict) -> str:
        def esc(v) -> str:
            return str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
        lines = ["# TYPE mie_provider_calls_total counter", "# TYPE mie_provider_success_ratio gauge",
                 "# TYPE mie_provider_latency_ms gauge", "# TYPE mie_provider_errors_total counter",
                 "# TYPE mie_runs_total counter"]
        for p in m["providers"]:
            lab = f'provider="{esc(p["provider"])}"'
            lines += [f"mie_provider_calls_total{{{lab}}} {p['calls']}", f"mie_provider_success_ratio{{{lab}}} {p['success_rate']}"]
            for q, k in (("0.5", "p50_ms"), ("0.95", "p95_ms")):
                if p[k] is not None:
                    lines.append(f'mie_provider_latency_ms{{{lab},quantile="{q}"}} {p[k]}')
            lines += [f'mie_provider_errors_total{{{lab},kind="{esc(k)}"}} {n}' for k, n in sorted(p["errors"].items())]
        lines += [f'mie_runs_total{{mode="{esc(x["mode"])}"}} {x["runs"]}' for x in m["modes"]]
        return "\n".join(lines) + "\n"
