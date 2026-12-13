"""Conversation threads: the server keeps the history, the client sends only the next message.

Optional and isolated: a request without `conversation_id` is stateless, exactly as before. With one, the stored turns of THAT
conversation are placed in front of the new `prompt`, and the prompt with the answer are stored afterwards. Conversations never
see each other; an id is just a label chosen by the client (`"new"` asks the server to create one).

Privacy: history is content, so by default it lives in memory only (lost at restart, expires after
`MIE_CONVERSATION_TTL_HOURS`, at most `MIE_CONVERSATION_MAX` kept). With `STORE_CONTENT=1` it is also written to the database,
survives restarts and is removed by the retention setting and by "delete history".
"""
from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict

from mie.schemas import Message

MAX_MESSAGES = 200            # stored per conversation; the oldest go first
MAX_CHARS = 400_000           # ... and in total characters
DEFAULT_TTL_HOURS = 24.0
DEFAULT_MAX = 100


class Conversations:
    def __init__(self, ttl_hours: float = DEFAULT_TTL_HOURS, max_conversations: int = DEFAULT_MAX, store=None, clock=time.time):
        self.ttl, self.max, self.store, self.clock = ttl_hours * 3600.0, max_conversations, store, clock
        self._items: OrderedDict[str, dict] = OrderedDict()
        self._busy: set[str] = set()
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return self.ttl > 0 and self.max > 0

    @property
    def persistent(self) -> bool:
        return bool(self.store is not None and getattr(self.store, "store_content", False))

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex[:16]

    # -- one request at a time per conversation -----------------------------------
    def acquire(self, cid: str) -> bool:
        with self._lock:
            if cid in self._busy:
                return False
            self._busy.add(cid)
            return True

    def release(self, cid: str) -> None:
        with self._lock:
            self._busy.discard(cid)

    # -- reading and writing -------------------------------------------------------
    def _expire(self) -> None:
        if self.persistent:
            return                                  # stored threads stay until deleted or purged by retention
        cutoff = self.clock() - self.ttl
        for cid in [c for c, v in self._items.items() if v["updated"] < cutoff and c not in self._busy]:
            del self._items[cid]

    def _load(self, cid: str) -> dict | None:
        item = self._items.get(cid)
        if item is None and self.persistent:
            rows = self.store.conversation(cid)
            if rows:
                item = self._items[cid] = {"messages": [Message(r, c) for r, c, _ in rows], "updated": rows[-1][2]}
        return item

    def history(self, cid: str) -> list[Message]:
        with self._lock:
            self._expire()
            item = self._load(cid)
            if item is not None:
                self._items.move_to_end(cid)
            return list(item["messages"]) if item else []

    def append(self, cid: str, user: str, answer: str) -> int:
        """Store one exchange; returns the number of turns now held."""
        now = self.clock()
        with self._lock:
            self._expire()
            item = self._load(cid) or self._items.setdefault(cid, {"messages": [], "updated": now})
            item["messages"] += [Message("user", user), Message("assistant", answer)]
            item["updated"] = now
            while len(item["messages"]) > MAX_MESSAGES or sum(len(m.content) for m in item["messages"]) > MAX_CHARS:
                del item["messages"][:2]            # a question and its answer together
                if len(item["messages"]) <= 2:
                    break
            self._items.move_to_end(cid)
            while len(self._items) > self.max:
                self._items.popitem(last=False)
            if self.persistent:
                self.store.save_conversation(cid, item["messages"], now)
            return len(item["messages"]) // 2

    def info(self) -> list[dict]:
        """Ids with sizes and times: no content."""
        with self._lock:
            self._expire()
            rows = {c: {"id": c, "turns": len(v["messages"]) // 2, "updated": v["updated"]} for c, v in self._items.items()}
            if self.persistent:
                for c, turns, updated in self.store.conversations():
                    rows.setdefault(c, {"id": c, "turns": turns, "updated": updated})
            return sorted(rows.values(), key=lambda r: -r["updated"])

    def delete(self, cid: str) -> bool:
        with self._lock:
            found = self._items.pop(cid, None) is not None
            if self.persistent:
                found = self.store.delete_conversation(cid) > 0 or found
            return found

    def clear(self) -> int:
        with self._lock:
            n = len(self._items)
            self._items.clear()
            if self.persistent:
                n = max(n, self.store.clear_conversations())
            return n


def from_env(env, store=None) -> Conversations:
    def _float(name: str, default: float, lo: float, hi: float) -> float:
        try:
            v = float(env.get(name, ""))
        except ValueError:
            return default
        return v if lo <= v <= hi else default
    return Conversations(_float("MIE_CONVERSATION_TTL_HOURS", DEFAULT_TTL_HOURS, 0, 24 * 365),
                         int(_float("MIE_CONVERSATION_MAX", DEFAULT_MAX, 0, 10_000)), store)
