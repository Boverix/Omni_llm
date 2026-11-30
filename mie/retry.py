"""Retry timing: Retry-After parsing (seconds or HTTP date) and exponential backoff with jitter."""
from __future__ import annotations

import math
import random
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

MAX_RETRY_AFTER = 3600.0


def retry_after_seconds(value: object, now: datetime | None = None) -> float | None:
    """Read a Retry-After header as seconds from `now`. Accepts delta-seconds or an HTTP date; None if unusable."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    try:
        seconds = float(text)
    except ValueError:
        try:
            when = parsedate_to_datetime(text)
        except (TypeError, ValueError, OverflowError, IndexError):
            return None
        if when is None:
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        seconds = (when - (now or datetime.now(timezone.utc))).total_seconds()
    if not math.isfinite(seconds):
        return None
    return min(max(seconds, 1.0), MAX_RETRY_AFTER)   # past dates and 0 still mean "a moment"


def backoff_delay(attempt: int, retry_after: float | None = None, *, base: float = 0.5, cap: float = 8.0,
                  jitter: float = 0.25, rand=random.random) -> float:
    """Delay before retry number `attempt` (1-based): exponential, capped, plus jitter so that parallel
    fan-out requests do not retry in lockstep. A Retry-After hint can only lengthen the wait."""
    delay = min(base * (2 ** max(0, attempt - 1)), cap)
    delay += delay * jitter * rand()
    return max(delay, retry_after or 0.0)
