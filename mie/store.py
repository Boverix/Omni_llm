"""SQLite persistence (stdlib sqlite3). Metadata only unless content storage is enabled."""
from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
import time

MIGRATIONS = [
    # v1
    """
    CREATE TABLE runs(
        id INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT, ts REAL NOT NULL, mode TEXT, requested_mode TEXT,
        ok INTEGER, calls INTEGER, latency_ms INTEGER, privacy TEXT, meta TEXT,
        prompt TEXT, answer TEXT, report TEXT);
    CREATE INDEX runs_ts ON runs(ts);
    CREATE TABLE calls(
        id INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT, ts REAL NOT NULL, provider TEXT NOT NULL, model TEXT,
        ok INTEGER, error_kind TEXT, latency_ms INTEGER,
        prompt_tokens INTEGER, completion_tokens INTEGER, total_tokens INTEGER);
    CREATE INDEX calls_ts ON calls(ts);
    CREATE INDEX calls_provider_ts ON calls(provider, ts);
    """,
    # v2: what the consensus judge thought of each provider's answer (a number 0-1 per task kind; never any text)
    """
    CREATE TABLE judgments(
        id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, provider TEXT NOT NULL, kind TEXT NOT NULL, score REAL NOT NULL);
    CREATE INDEX judgments_ts ON judgments(ts);
    """,
    # v3: outcomes replace the judge scores of v2 (derived numbers, never any text): see mie/learning.py
    """
    DROP TABLE judgments;
    CREATE TABLE outcomes(
        id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, provider TEXT NOT NULL, kind TEXT NOT NULL,
        signal TEXT NOT NULL, good INTEGER NOT NULL);
    CREATE INDEX outcomes_ts ON outcomes(ts);
    """,
    # v4: conversation threads. Rows exist only when content storage is on (STORE_CONTENT=1): they are the user's own text.
    """
    CREATE TABLE conversation_messages(
        id INTEGER PRIMARY KEY AUTOINCREMENT, conv TEXT NOT NULL, ts REAL NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL);
    CREATE INDEX conversation_messages_conv ON conversation_messages(conv, id);
    CREATE INDEX conversation_messages_ts ON conversation_messages(ts);
    """,
]


PURGE_OUTCOMES = ("DELETE FROM outcomes", "DELETE FROM outcomes WHERE ts < ?")
PURGE_CONVERSATIONS = ("DELETE FROM conversation_messages", "DELETE FROM conversation_messages WHERE ts < ?")   # deleted with the rest, not reported
PURGE_SQL = {  # constant statements: no string building anywhere near user input
    "runs": ("DELETE FROM runs", "DELETE FROM runs WHERE ts < ?"),
    "calls": ("DELETE FROM calls", "DELETE FROM calls WHERE ts < ?"),
}


def _pct(sorted_vals: list[int], q: float) -> int | None:
    if not sorted_vals:
        return None
    return sorted_vals[min(len(sorted_vals) - 1, max(0, math.ceil(q * len(sorted_vals)) - 1))]  # nearest rank


class Store:
    def __init__(self, path: str = ":memory:", store_content: bool = False):
        self.path, self.store_content = path, store_content
        existed = path != ":memory:" and os.path.exists(path)
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)  # autocommit; we use explicit tx
        self._lock = threading.RLock()
        if path != ":memory:":
            if not existed:
                os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))  # private file: it may hold prompts
            os.chmod(path, 0o600)
            self._db.execute("PRAGMA journal_mode=WAL")
        self._migrate()

    def _migrate(self) -> None:
        with self._lock:
            version = self._db.execute("PRAGMA user_version").fetchone()[0]
            for i, script in enumerate(MIGRATIONS[version:], start=version + 1):
                self._db.execute("BEGIN")
                try:
                    for stmt in filter(str.strip, script.split(";")):
                        self._db.execute(stmt)
                    self._db.execute("PRAGMA user_version = %d" % int(i))  # PRAGMA cannot take parameters; i is our own counter
                    self._db.execute("COMMIT")
                except Exception:
                    self._db.execute("ROLLBACK")
                    raise

    # -- writes --------------------------------------------------------------
    def add_call(self, ev) -> None:
        u = ev.usage or {}
        with self._lock:
            self._db.execute(
                "INSERT INTO calls(request_id, ts, provider, model, ok, error_kind, latency_ms, prompt_tokens,"
                " completion_tokens, total_tokens) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (ev.request_id, ev.ts, ev.provider, ev.model, int(ev.ok), ev.error_kind, ev.latency_ms,
                 u.get("prompt_tokens"), u.get("completion_tokens"), u.get("total_tokens")))

    def add_run(self, *, request_id: str, mode: str, requested_mode: str, ok: bool, calls: int, latency_ms: int,
                privacy: str, meta: dict, prompt: str | None = None, answer: str | None = None,
                report: dict | None = None, ts: float | None = None) -> int:
        keep = self.store_content
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO runs(request_id, ts, mode, requested_mode, ok, calls, latency_ms, privacy, meta,"
                " prompt, answer, report) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (request_id, ts or time.time(), mode, requested_mode, int(ok), calls, latency_ms, privacy,
                 json.dumps(meta), prompt if keep else None, answer if keep else None,
                 json.dumps(report) if keep and report is not None else None))
            return cur.lastrowid

    def add_outcomes(self, rows: list[tuple[str, str, str, int]], ts: float | None = None) -> None:
        """rows: (provider, task kind, signal, good 0/1). Names and numbers only."""
        now = ts or time.time()
        with self._lock:
            self._db.executemany("INSERT INTO outcomes(ts, provider, kind, signal, good) VALUES (?,?,?,?,?)",
                                 [(now, p, k, s, int(bool(g))) for p, k, s, g in rows])

    def purge(self, older_than_ts: float | None = None) -> dict:
        """Delete rows older than a timestamp (or everything). Returns deleted counts."""
        with self._lock:
            out = {}
            for table, (delete_all, delete_old) in PURGE_SQL.items():
                if older_than_ts is None:
                    out[table] = self._db.execute(delete_all).rowcount
                else:
                    out[table] = self._db.execute(delete_old, (older_than_ts,)).rowcount
            for hidden in (PURGE_OUTCOMES, PURGE_CONVERSATIONS):     # deleted with the rest, not reported
                if older_than_ts is None:
                    self._db.execute(hidden[0])
                else:
                    self._db.execute(hidden[1], (older_than_ts,))
            return out

    def save_conversation(self, conv: str, messages: list, ts: float) -> None:
        """Replace the stored messages of a conversation. Does nothing unless content storage is on."""
        if not self.store_content:
            return
        with self._lock:
            self._db.execute("DELETE FROM conversation_messages WHERE conv = ?", (conv,))
            self._db.executemany("INSERT INTO conversation_messages(conv, ts, role, content) VALUES (?,?,?,?)",
                                 [(conv, ts, m.role, m.content) for m in messages])

    def conversation(self, conv: str) -> list[tuple[str, str, float]]:
        with self._lock:
            return self._db.execute("SELECT role, content, ts FROM conversation_messages WHERE conv = ? ORDER BY id LIMIT 1000",
                                    (conv,)).fetchall()

    def conversations(self) -> list[tuple[str, int, float]]:
        with self._lock:
            return [(c, n // 2, t) for c, n, t in self._db.execute(
                "SELECT conv, COUNT(*), MAX(ts) FROM conversation_messages GROUP BY conv ORDER BY MAX(ts) DESC LIMIT 1000")]

    def delete_conversation(self, conv: str) -> int:
        with self._lock:
            return self._db.execute("DELETE FROM conversation_messages WHERE conv = ?", (conv,)).rowcount

    def clear_conversations(self) -> int:
        with self._lock:
            return self._db.execute(PURGE_CONVERSATIONS[0]).rowcount // 2

    def clear_outcomes(self) -> int:
        """Forget everything learned (the request history stays). Returns the number of rows removed."""
        with self._lock:
            return self._db.execute(PURGE_OUTCOMES[0]).rowcount

    # -- reads ---------------------------------------------------------------
    def usage_since(self, ts: float) -> dict[str, dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT provider, COUNT(*), COALESCE(SUM(total_tokens), 0) FROM calls WHERE ts >= ? GROUP BY provider",
                (ts,)).fetchall()
        return {p: {"calls": c, "tokens": t} for p, c, t in rows}

    def outcomes(self, since_ts: float) -> list[tuple]:
        """(provider, kind, signal, day number, good, total) with one row per provider, kind, signal and day."""
        with self._lock:
            return self._db.execute(
                "SELECT provider, kind, signal, CAST(ts / 86400 AS INTEGER), SUM(good), COUNT(*) FROM outcomes WHERE ts >= ? "
                "GROUP BY provider, kind, signal, CAST(ts / 86400 AS INTEGER) LIMIT 100000", (since_ts,)).fetchall()

    def metrics(self, since_ts: float) -> dict:
        with self._lock:
            calls = self._db.execute(
                "SELECT provider, ok, error_kind, latency_ms, COALESCE(total_tokens, 0) FROM calls WHERE ts >= ? LIMIT 200000",
                (since_ts,)).fetchall()
            runs = self._db.execute(
                "SELECT mode, requested_mode, ok, calls, latency_ms, meta FROM runs WHERE ts >= ? LIMIT 200000",
                (since_ts,)).fetchall()
        providers: dict[str, dict] = {}
        for prov, ok, kind, lat, tok in calls:
            d = providers.setdefault(prov, {"provider": prov, "calls": 0, "ok": 0, "tokens": 0, "errors": {}, "_lat": []})
            d["calls"] += 1
            d["tokens"] += tok
            if ok:
                d["ok"] += 1
                d["_lat"].append(lat or 0)
            else:
                d["errors"][kind or "unknown"] = d["errors"].get(kind or "unknown", 0) + 1
        out_p = []
        for d in sorted(providers.values(), key=lambda x: -x["calls"]):
            lat = sorted(d.pop("_lat"))
            d.update(success_rate=round(d["ok"] / d["calls"], 3), p50_ms=_pct(lat, 0.5), p95_ms=_pct(lat, 0.95),
                     avg_ms=round(sum(lat) / len(lat)) if lat else None)
            out_p.append(d)
        modes: dict[tuple, dict] = {}
        feat = {"revised": 0, "workflow_runs": 0, "converged": 0, "debate_runs": 0, "tool_mismatches": 0,
                "judge_participant": 0, "judged": 0, "heuristic_fallbacks": 0, "cache_hits": 0, "deduplicated": 0}
        for mode, req_mode, ok, n_calls, lat, meta in runs:
            m = modes.setdefault((mode, req_mode), {"mode": mode, "requested_mode": req_mode, "runs": 0, "answered": 0,
                                                    "calls": 0, "latency": 0})
            m["runs"] += 1; m["answered"] += ok; m["calls"] += n_calls or 0; m["latency"] += lat or 0
            meta = json.loads(meta or "{}")
            feat["cache_hits"] += meta.get("cache") == "hit"
            feat["deduplicated"] += meta.get("cache") == "dedup"
            if meta.get("workflow"):
                feat["workflow_runs"] += 1
                feat["revised"] += bool(meta.get("revised"))
                feat["tool_mismatches"] += meta.get("tool_mismatches", 0)
                if meta["workflow"] == "debate":
                    feat["debate_runs"] += 1
                    feat["converged"] += bool(meta.get("converged"))
            if meta.get("consensus_method"):
                feat["judged"] += meta["consensus_method"] == "judge"
                feat["heuristic_fallbacks"] += meta["consensus_method"] == "heuristic"
                feat["judge_participant"] += bool(meta.get("judge_is_participant"))
        out_m = [{**{k: v for k, v in m.items() if k != "latency"}, "avg_calls": round(m["calls"] / m["runs"], 2),
                  "avg_latency_ms": round(m["latency"] / m["runs"])} for m in sorted(modes.values(), key=lambda x: -x["runs"])]
        return {"providers": out_p, "modes": out_m, "features": feat,
                "totals": {"runs": len(runs), "calls": len(calls)}}

    def runs(self, limit: int = 20, offset: int = 0) -> list[dict]:
        with self._lock:
            rows = self._db.execute(
                "SELECT id, request_id, ts, mode, requested_mode, ok, calls, latency_ms, privacy, meta, "
                "prompt IS NOT NULL FROM runs ORDER BY id DESC LIMIT ? OFFSET ?", (limit, offset)).fetchall()
        return [{"id": r[0], "request_id": r[1], "ts": r[2], "mode": r[3], "requested_mode": r[4], "ok": bool(r[5]),
                 "calls": r[6], "latency_ms": r[7], "privacy": r[8], "meta": json.loads(r[9] or "{}"),
                 "has_content": bool(r[10])} for r in rows]

    def run(self, run_id: int) -> dict | None:
        with self._lock:
            r = self._db.execute("SELECT id, request_id, ts, mode, requested_mode, ok, calls, latency_ms, privacy, meta,"
                                 " prompt, answer, report FROM runs WHERE id = ?", (run_id,)).fetchone()
        if not r:
            return None
        d = {"id": r[0], "request_id": r[1], "ts": r[2], "mode": r[3], "requested_mode": r[4], "ok": bool(r[5]),
             "calls": r[6], "latency_ms": r[7], "privacy": r[8], "meta": json.loads(r[9] or "{}")}
        if r[10] is not None or r[11] is not None:
            d.update(prompt=r[10], answer=r[11], report=json.loads(r[12]) if r[12] else None)
        return d

    def close(self) -> None:
        with self._lock:
            self._db.close()
