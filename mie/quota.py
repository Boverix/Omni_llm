"""In-memory per-provider usage counters (UTC day/month), seeded from the store at startup."""
from __future__ import annotations

import threading
import time
from datetime import datetime, timezone


def _keys(now: float) -> tuple[str, str]:
    d = datetime.fromtimestamp(now, timezone.utc)
    return d.strftime("%Y-%m-%d"), d.strftime("%Y-%m")


def day_start(now: float) -> float:
    d = datetime.fromtimestamp(now, timezone.utc)
    return d.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()


def month_start(now: float) -> float:
    d = datetime.fromtimestamp(now, timezone.utc)
    return d.replace(day=1, hour=0, minute=0, second=0, microsecond=0).timestamp()


class UsageTracker:
    """Counts every provider ATTEMPT (failures and retries too: providers usually bill quota for them).

    Windows are UTC calendar days/months. Real providers reset at their own times (some at Pacific midnight),
    so treat these as a close local approximation, not an exact mirror of the provider's counter.
    """
    def __init__(self, clock=time.time):
        self.clock, self._lock, self._d = clock, threading.Lock(), {}

    def _slot(self, provider: str, now: float) -> dict:
        day, month = _keys(now)
        s = self._d.setdefault(provider, {"day": day, "month": month, "calls_today": 0, "tokens_today": 0,
                                          "calls_month": 0, "tokens_month": 0})
        if s["day"] != day:
            s.update(day=day, calls_today=0, tokens_today=0)
        if s["month"] != month:
            s.update(month=month, calls_month=0, tokens_month=0)
        return s

    def record(self, provider: str, tokens: int | None = None, now: float | None = None) -> None:
        now = self.clock() if now is None else now
        with self._lock:
            s = self._slot(provider, now)
            s["calls_today"] += 1; s["calls_month"] += 1
            s["tokens_today"] += tokens or 0; s["tokens_month"] += tokens or 0

    def usage(self, provider: str, now: float | None = None) -> dict:
        now = self.clock() if now is None else now
        with self._lock:
            return dict(self._slot(provider, now))

    def seed(self, store, now: float | None = None) -> None:
        """Rebuild today's and this month's counters from persisted calls (survives restarts)."""
        now = self.clock() if now is None else now
        today, month = store.usage_since(day_start(now)), store.usage_since(month_start(now))
        with self._lock:
            for prov in set(today) | set(month):
                s = self._slot(prov, now)
                s["calls_today"], s["tokens_today"] = today.get(prov, {}).get("calls", 0), today.get(prov, {}).get("tokens", 0)
                s["calls_month"], s["tokens_month"] = month.get(prov, {}).get("calls", 0), month.get(prov, {}).get("tokens", 0)
