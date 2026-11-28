"""Provider abstraction: errors, rate/quota tracking and circuit breaking."""
from __future__ import annotations

import functools
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

from mie.schemas import Message, ProviderResult


class ProviderError(Exception):
    def __init__(self, kind: str, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.kind = kind
        self.retry_after = retry_after


def _locked(fn):
    @functools.wraps(fn)
    def wrapper(self, *a, **k):
        with self._lock:
            return fn(self, *a, **k)
    return wrapper


@dataclass
class ProviderHealth:
    """Per-provider state: sliding-window RPM limit, cooldowns and a circuit breaker.

    Thread-safe (the HTTP server is threaded). `clock` is injectable so tests do not sleep.
    """
    rpm_limit: int | None = None
    failure_threshold: int = 3
    open_seconds: float = 60.0
    clock: Callable[[], float] = time.monotonic
    consecutive_failures: int = 0
    cooldown_until: float = 0.0
    total_calls: int = 0
    total_errors: int = 0
    last_error: str | None = None
    last_latency_ms: int | None = None
    _calls: deque = field(default_factory=deque, repr=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    def _prune(self) -> None:
        cutoff = self.clock() - 60
        while self._calls and self._calls[0] < cutoff:
            self._calls.popleft()

    @_locked
    def unavailable_reason(self) -> str | None:
        now = self.clock()
        if now < self.cooldown_until:
            return f"cooling down for {self.cooldown_until - now:.0f}s ({self.last_error})"
        if self.rpm_limit is not None:
            self._prune()
            if len(self._calls) >= self.rpm_limit:
                return f"local RPM limit ({self.rpm_limit}) reached"
        return None

    @_locked
    def record_attempt(self) -> None:
        self._calls.append(self.clock())
        self.total_calls += 1

    @_locked
    def record_success(self, latency_ms: int) -> None:
        self.consecutive_failures = 0
        self.last_latency_ms = latency_ms

    @_locked
    def record_failure(self, err: ProviderError) -> None:
        self.total_errors += 1
        self.last_error = f"{err.kind}: {err}"[:200]
        if err.kind == "bad_request":
            return  # caller's fault, not the provider's health
        self.consecutive_failures += 1
        if err.kind == "auth":
            self.cooldown_until = self.clock() + 3600  # a bad key will not fix itself
        elif err.kind == "rate_limit":
            self.cooldown_until = self.clock() + (err.retry_after or self.open_seconds)
        elif self.consecutive_failures >= self.failure_threshold:
            self.cooldown_until = self.clock() + self.open_seconds

    @_locked
    def snapshot(self) -> dict:
        self._prune()
        reason = self.unavailable_reason()
        return {
            "available": reason is None,
            "unavailable_reason": reason,
            "calls_last_minute": len(self._calls),
            "rpm_limit": self.rpm_limit,
            "total_calls": self.total_calls,
            "total_errors": self.total_errors,
            "last_error": self.last_error,
            "last_latency_ms": self.last_latency_ms,
        }


class Provider(ABC):
    """Interface every provider adapter implements."""
    name: str
    model: str
    privacy: str  # "no-training" | "may-train" | "unknown" - used by routing in Phase 2
    health: ProviderHealth
    tags: frozenset = frozenset()  # e.g. code, reasoning, research, fast, strong, judge
    context_tokens: int | None = None

    @abstractmethod
    async def complete(
        self, messages: list[Message], *, temperature: float, max_tokens: int, timeout: float
    ) -> ProviderResult:
        """Return a normalized result. Raises ProviderError on failure."""

    @abstractmethod
    async def list_models(self, timeout: float = 15.0) -> list[str]: ...
