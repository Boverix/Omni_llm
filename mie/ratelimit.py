"""Reading a provider's own rate-limit headers (`x-ratelimit-*`, IETF `ratelimit-*`).

Why: the local counters (`<NAME>_RPM`, `_RPD`) are estimates you typed in; the provider knows the real remaining quota
and tells us in every reply. Nothing here is hardcoded per provider - whatever a reply reports is used, whatever it
does not report is simply unknown.

The header text comes from the provider and is hostile input: values are length-capped, parsed with linear-time
code and bounded; anything unusable is ignored (never raises).
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone

MAX_VALUE_CHARS = 64
MAX_SECONDS = 24 * 3600.0          # a reset further away than a day is not believed
_UNITS = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}
_DURATION = re.compile(r"(\d+(?:\.\d+)?)(ms|s|m|h|d)")
_PLAIN = re.compile(r"\d+(?:\.\d+)?")


def parse_reset(value: object, now: float | None = None) -> float | None:
    """Seconds until a limit resets. Accepts '30', '1.5', '1m30s', '2m59.56s', '250ms', a unix time in seconds or
    milliseconds, or an ISO-8601 timestamp. None when unusable."""
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > MAX_VALUE_CHARS:
        return None
    now = time.time() if now is None else now
    seconds: float | None = None
    if _PLAIN.fullmatch(text):
        n = float(text)
        if n >= 1e11:       # unix milliseconds
            seconds = n / 1000.0 - now
        elif n >= 1e9:      # unix seconds
            seconds = n - now
        else:
            seconds = n
    else:
        parts = _DURATION.findall(text.lower())
        if parts and "".join(f"{n}{u}" for n, u in parts) == text.lower().replace(" ", ""):
            seconds = sum(float(n) * _UNITS[u] for n, u in parts)
        else:
            try:
                when = datetime.fromisoformat(text.replace("Z", "+00:00"))
            except ValueError:
                return None
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            try:
                seconds = when.timestamp() - now
            except (OverflowError, OSError, ValueError):
                return None
    if seconds is None or not math.isfinite(seconds):
        return None
    return min(max(seconds, 0.0), MAX_SECONDS)


def _count(value: object) -> int | None:
    if not isinstance(value, str) or len(value) > MAX_VALUE_CHARS:
        return None
    text = value.strip()
    if not text.isdigit() or not text.isascii():
        return None
    n = int(text)
    return n if n < 10**12 else None


@dataclass(frozen=True)
class Limits:
    """What one reply said about the provider's remaining quota. Any field may be None (not reported)."""
    remaining_requests: int | None = None
    limit_requests: int | None = None
    reset_requests: float | None = None   # seconds from the moment of the reply
    remaining_tokens: int | None = None
    limit_tokens: int | None = None
    reset_tokens: float | None = None

    def known(self) -> bool:
        return any(v is not None for v in (self.remaining_requests, self.remaining_tokens))


# (prefix, dimension) in priority order. The unsuffixed forms (x-ratelimit-remaining) count requests.
_PREFIXES = ("x-ratelimit-", "ratelimit-")


def _first(headers: dict, kind: str, dim: str):
    for prefix in _PREFIXES:
        for name in ((f"{prefix}{kind}-{dim}",) + ((f"{prefix}{kind}",) if dim == "requests" else ())):
            if name in headers:
                return headers[name]
    return None


def parse_limits(headers: dict, now: float | None = None) -> Limits | None:
    """Limits from lower-cased response headers, or None when the reply carried none."""
    if not isinstance(headers, dict):
        return None
    out = {}
    for dim in ("requests", "tokens"):
        out[f"remaining_{dim}"] = _count(_first(headers, "remaining", dim))
        out[f"limit_{dim}"] = _count(_first(headers, "limit", dim))
        out[f"reset_{dim}"] = parse_reset(_first(headers, "reset", dim), now)
    limits = Limits(**out)
    return limits if limits.known() else None
