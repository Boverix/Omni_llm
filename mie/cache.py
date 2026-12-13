"""In-memory response cache with in-flight de-duplication (off by default).

Why: free-tier quota is the scarce resource. An identical request repeated within a few minutes (a page reload, a retry, two
tabs) should cost one provider call, not several.

Rules that keep it honest:
* Only requests that ask for deterministic output (temperature 0) are cached, unless MIE_CACHE_ALL=1 says otherwise.
* Only responses where something answered are stored; failures are never cached.
* The cache lives in this process's memory only (never in the database) and is cleared by "delete history".
* Identical requests that arrive while one is running share that one run ("single flight").
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import threading
import time
from collections import OrderedDict

from mie.schemas import ChatRequest, ChatResponse

DEDUP_WAIT_S = 120.0


class Flight:
    """One in-progress computation that other identical requests can wait for."""
    def __init__(self) -> None:
        self._done = threading.Event()
        self.result: ChatResponse | None = None

    def finish(self, result: ChatResponse | None) -> None:
        self.result = result
        self._done.set()

    def wait(self, timeout: float) -> ChatResponse | None:
        self._done.wait(timeout)
        return self.result


class ResponseCache:
    def __init__(self, ttl: float, max_entries: int = 256, cache_all: bool = False, clock=time.monotonic):
        self.ttl, self.max_entries, self.cache_all, self.clock = ttl, max_entries, cache_all, clock
        self._items: OrderedDict[str, tuple[float, ChatResponse]] = OrderedDict()
        self._flights: dict[str, Flight] = {}
        self._lock = threading.Lock()
        self.hits = self.misses = self.deduplicated = 0

    @property
    def enabled(self) -> bool:
        return self.ttl > 0

    def cacheable(self, req: ChatRequest) -> bool:
        return self.enabled and not req.research and not req.conversation_id and (req.temperature == 0 or self.cache_all)   # web answers go stale

    @staticmethod
    def key(req: ChatRequest) -> str:
        """Hash of everything that can change the answer (after secrets were masked, so the key never encodes them)."""
        canon = {"m": [[m.role, m.content] for m in req.to_messages()], "mode": req.mode, "prov": req.providers,
                 "t": req.temperature, "mt": req.max_tokens, "priv": req.privacy, "mp": req.max_providers,
                 "r": req.rounds, "mc": req.max_calls, "rw": req.revise_when, "js": req.judge_style, "g": req.grow,
                 "mh": req.max_history_tokens, "ho": req.history_overflow,
                 "sc": req.json_schema}
        return hashlib.sha256(json.dumps(canon, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def worth_storing(resp: ChatResponse) -> bool:
        return any(r.ok for r in resp.results)

    def get(self, key: str) -> ChatResponse | None:
        with self._lock:
            hit = self._items.get(key)
            if hit is None:
                return None
            stored_at, resp = hit
            if self.clock() - stored_at > self.ttl:
                del self._items[key]
                return None
            self._items.move_to_end(key)
            self.hits += 1
            return dataclasses.replace(resp, calls=0, tokens=0)     # a hit costs the providers nothing

    def put(self, key: str, resp: ChatResponse) -> None:
        if not self.worth_storing(resp):
            return
        with self._lock:
            self._items[key] = (self.clock(), resp)
            self._items.move_to_end(key)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)

    def begin(self, key: str) -> tuple[Flight, bool]:
        """(flight, is_leader). The leader must call finish(); followers wait on the same flight."""
        with self._lock:
            flight = self._flights.get(key)
            if flight is not None:
                self.deduplicated += 1
                return flight, False
            flight = self._flights[key] = Flight()
            self.misses += 1
            return flight, True

    def finish(self, key: str, flight: Flight, result: ChatResponse | None) -> None:
        with self._lock:
            if self._flights.get(key) is flight:
                del self._flights[key]
        flight.finish(result)

    def clear(self) -> int:
        with self._lock:
            n = len(self._items)
            self._items.clear()
            return n

    def stats(self) -> dict:
        return {"enabled": self.enabled, "entries": len(self._items), "hits": self.hits, "misses": self.misses,
                "deduplicated": self.deduplicated, "ttl_seconds": self.ttl}


def from_env(env: dict[str, str]) -> ResponseCache:
    def num(key: str, default: float) -> float:
        try:
            return max(0.0, float(env.get(key, "").strip()))
        except ValueError:
            return default
    return ResponseCache(ttl=min(num("MIE_CACHE_TTL", 0.0), 86_400.0), max_entries=max(1, int(num("MIE_CACHE_ENTRIES", 256))),
                         cache_all=env.get("MIE_CACHE_ALL", "") == "1")
