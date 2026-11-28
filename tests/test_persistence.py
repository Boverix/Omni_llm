import json
import os
import sqlite3
import stat
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from mie.calls import CallEvent, REQUEST_ID
from mie.orchestrator import run_chat
from mie.providers.base import ProviderError, ProviderHealth
from mie.quota import UsageTracker, day_start
from mie.routing import classify, rank
from mie.schemas import ChatRequest
from mie.server import Server
from mie.store import MIGRATIONS, Store, _pct
from mie.telemetry import Telemetry, summarize
from tests.helpers import FakeProvider

SECRET = "ZEBRA-SENTINEL-8731"


def dump_all(path: str) -> str:
    """Every value in every table, as one string."""
    db = sqlite3.connect(path)
    out = []
    for (t,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'"):
        out += [str(v) for row in db.execute(f"SELECT * FROM {t}") for v in row]
    db.close()
    return "\n".join(out)


class StoreTests(unittest.TestCase):
    def mk(self, *a, **k):
        s = Store(*a, **k)
        self.addCleanup(s.close)
        return s

    def test_migrations_apply_once_and_are_idempotent(self):
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d, "t.db"))
            Store(path).close()
            s = Store(path)  # reopening must not re-run migrations
            raw = sqlite3.connect(path)
            self.assertEqual(raw.execute("PRAGMA user_version").fetchone()[0], len(MIGRATIONS))
            raw.close()
            s.close()

    def test_db_file_is_private(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "t.db")
            Store(str(path)).close()
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

    def test_percentiles(self):
        self.assertIsNone(_pct([], 0.5))
        self.assertEqual(_pct([10], 0.95), 10)
        self.assertEqual(_pct(list(range(1, 101)), 0.5), 50)
        self.assertEqual(_pct(list(range(1, 101)), 0.95), 95)

    def test_purge_by_age_and_all(self):
        s = self.mk()
        now = time.time()
        for ts in (now - 10 * 86400, now):
            s.add_call(CallEvent("a", "m", True, 5, ts=ts))
            s.add_run(request_id="r", mode="single", requested_mode="single", ok=True, calls=1, latency_ms=5,
                      privacy="any", meta={}, ts=ts)
        self.assertEqual(s.purge(now - 5 * 86400), {"runs": 1, "calls": 1})
        self.assertEqual(len(s.runs()), 1)
        s.purge(None)
        self.assertEqual(s.runs(), [])

    def test_content_flag_controls_storage(self):
        for flag in (False, True):
            s = self.mk(store_content=flag)
            rid = s.add_run(request_id="r", mode="m", requested_mode="m", ok=True, calls=1, latency_ms=1, privacy="any",
                            meta={}, prompt="P", answer="A", report={"x": 1})
            r = s.run(rid)
            self.assertEqual("answer" in r, flag)
            self.assertEqual(s.runs()[0]["has_content"], flag)

    def test_unknown_run(self):
        self.assertIsNone(self.mk().run(999))

    def test_thread_safety(self):
        s = self.mk()
        def work():
            for _ in range(50):
                s.add_call(CallEvent("a", "m", True, 1, usage={"total_tokens": 2}))
        ts = [threading.Thread(target=work) for _ in range(8)]
        [t.start() for t in ts]; [t.join() for t in ts]
        self.assertEqual(s.usage_since(0)["a"], {"calls": 400, "tokens": 800})


class QuotaTests(unittest.TestCase):
    def test_counts_and_rollover(self):
        t = UsageTracker()
        day1 = 1_700_000_000.0
        t.record("a", 10, day1); t.record("a", None, day1 + 5)
        self.assertEqual((t.usage("a", day1)["calls_today"], t.usage("a", day1)["tokens_today"]), (2, 10))
        nxt = day1 + 86400
        u = t.usage("a", nxt)
        self.assertEqual((u["calls_today"], u["calls_month"]), (0, 2))   # new day, same month
        u = t.usage("a", nxt + 40 * 86400)
        self.assertEqual(u["calls_month"], 0)                             # new month

    def test_seed_from_store_survives_restart(self):
        s = Store()
        self.addCleanup(s.close)
        now = time.time()
        s.add_call(CallEvent("a", "m", True, 1, usage={"total_tokens": 7}, ts=now))
        s.add_call(CallEvent("a", "m", False, 1, error_kind="server", ts=now))
        s.add_call(CallEvent("a", "m", True, 1, ts=day_start(now) - 3600))   # yesterday
        t = UsageTracker()
        t.seed(s, now)
        u = t.usage("a", now)
        self.assertEqual((u["calls_today"], u["tokens_today"]), (2, 7))


class DailyCapTests(unittest.IsolatedAsyncioTestCase):
    def provider(self, rpd=None, tpd=None, used=None):
        p = FakeProvider("a")
        p.health = ProviderHealth(rpd_limit=rpd, tpd_limit=tpd,
                                  usage_probe=lambda: {"calls_today": used[0], "tokens_today": used[1]})
        return p

    def test_caps_make_provider_unavailable(self):
        self.assertIsNone(self.provider(rpd=10, used=(9, 0)).health.unavailable_reason())
        self.assertIn("daily request cap", self.provider(rpd=10, used=(10, 0)).health.unavailable_reason())
        self.assertIn("daily token cap", self.provider(tpd=100, used=(0, 100)).health.unavailable_reason())

    def test_router_prefers_provider_with_headroom(self):
        a, b = self.provider(rpd=100, used=(95, 0)), self.provider(rpd=100, used=(5, 0))
        b.name = "b"
        r = ChatRequest(prompt="hi")
        out = rank(classify(r), {"a": a, "b": b}, r)
        self.assertEqual([p.name for p in out.ranked], ["b", "a"])
        self.assertTrue(any("near daily cap" in x for x in out.reasons["a"]))

    async def test_cap_reached_mid_session_excludes_provider(self):
        tel = Telemetry(Store())
        self.addCleanup(tel.store.close)
        p = FakeProvider("a", text="ok")
        p.health = ProviderHealth(rpd_limit=2)
        tel.attach({"a": p})
        self.addCleanup(tel.detach)
        for _ in range(2):
            await run_chat(ChatRequest(prompt="x"), {"a": p})
        r = await run_chat(ChatRequest(prompt="x"), {"a": p})
        self.assertIn("daily request cap", r.skipped["a"])
        self.assertEqual(p.calls, 2)


class TelemetryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = str(Path(self.tmp.name, "m.db"))

    def tel(self, content=False, retention=None):
        t = Telemetry(Store(self.path, store_content=content), retention)
        self.addCleanup(t.store._db.close)  # may already be closed by a test; closing twice is harmless
        self.addCleanup(t.detach)
        return t

    async def test_every_attempt_is_recorded_including_retries_and_failures(self):
        tel = self.tel()
        a = FakeProvider("a", error=ProviderError("server", "boom"))     # 1 try + 1 retry
        b = FakeProvider("b", text="ok")
        tel.attach({"a": a, "b": b})
        await run_chat(ChatRequest(prompt="x", providers=["a", "b"]), {"a": a, "b": b})
        m = tel.metrics()
        by = {p["provider"]: p for p in m["providers"]}
        self.assertEqual((by["a"]["calls"], by["a"]["ok"], by["a"]["errors"]), (2, 0, {"server": 2}))
        self.assertEqual((by["b"]["calls"], by["b"]["success_rate"]), (1, 1.0))
        self.assertEqual(tel.tracker.usage("a")["calls_today"], 2)

    async def test_no_content_stored_by_default(self):
        tel = self.tel(content=False)
        ps = {n: FakeProvider(n, text=f"answer {SECRET}") for n in "ab"}
        tel.attach(ps)
        req = ChatRequest(prompt=f"question {SECRET}", mode="multi")
        resp = await run_chat(req, ps)
        REQUEST_ID.set("rid1")
        tel.record_run(req, resp, "rid1", 5)
        tel.store.close()
        text = dump_all(self.path)
        self.assertNotIn(SECRET, text)
        self.assertNotIn("answer", text.replace("answered", ""))        # no answer text either
        self.assertIn("rid1", text)

    async def test_content_stored_only_when_enabled(self):
        tel = self.tel(content=True)
        ps = {"a": FakeProvider("a", text=f"answer {SECRET}")}
        tel.attach(ps)
        req = ChatRequest(prompt=f"question {SECRET}")
        tel.record_run(req, await run_chat(req, ps), "rid2", 5)
        r = tel.store.run(1)
        self.assertIn(SECRET, r["prompt"])
        self.assertIn(SECRET, r["answer"])

    async def test_retention_purges_old_rows_on_startup(self):
        s = Store(self.path)
        old = time.time() - 40 * 86400
        s.add_call(CallEvent("a", "m", True, 1, ts=old))
        s.add_run(request_id="r", mode="single", requested_mode="single", ok=True, calls=1, latency_ms=1, privacy="any", meta={}, ts=old)
        s.close()
        tel = self.tel(retention=30)
        self.assertEqual(tel.store.runs(), [])
        self.assertEqual(tel.store.usage_since(0), {})

    async def test_observer_failure_does_not_break_requests(self):
        from mie.calls import add_observer
        off = add_observer(lambda ev: 1 / 0)
        self.addCleanup(off)
        r = await run_chat(ChatRequest(prompt="x"), {"a": FakeProvider("a", text="fine")})
        self.assertEqual(r.answer, "fine")

    async def test_summary_is_content_free_and_metrics_features(self):
        tel = self.tel()
        ps = {n: FakeProvider(n, text=lambda m: "17*23 = 392") for n in "abc"}
        tel.attach(ps)
        req = ChatRequest(prompt=f"What is 17*23? {SECRET}", mode="verify")
        resp = await run_chat(req, ps)
        meta = summarize(resp)
        self.assertNotIn(SECRET, json.dumps(meta))
        self.assertEqual(meta["workflow"], "verify")
        tel.record_run(req, resp, "r", 1)
        m = tel.metrics()
        self.assertEqual(m["features"]["workflow_runs"], 1)
        self.assertEqual(m["modes"][0]["mode"], "verify")
        self.assertFalse(m["content_stored"])

    def test_prometheus_format_and_label_escaping(self):
        m = {"providers": [{"provider": 'we"ird\nname', "calls": 3, "success_rate": 0.5, "p50_ms": 10, "p95_ms": None,
                            "errors": {"timeout": 1}}], "modes": [{"mode": "single", "runs": 2}]}
        text = Telemetry.prometheus(m)
        self.assertIn('mie_provider_calls_total{provider="we\\"ird name"} 3', text)
        self.assertIn('mie_provider_errors_total{provider="we\\"ird name",kind="timeout"} 1', text)
        self.assertNotIn("p95", text.replace("quantile", ""))      # None quantile omitted


class ServerEndpointTests(unittest.TestCase):
    def setUp(self):
        self.tel = Telemetry(Store(store_content=False))
        self.addCleanup(self.tel.store._db.close)
        self.ps = {"a": FakeProvider("a", text=f"hi {SECRET}"), "b": FakeProvider("b", text="yo")}
        self.tel.attach(self.ps)
        self.addCleanup(self.tel.detach)
        self.srv = Server(("127.0.0.1", 0), self.ps, "", self.tel)
        threading.Thread(target=lambda: self.srv.serve_forever(0.01), daemon=True).start()
        self.addCleanup(lambda: (self.srv.shutdown(), self.srv.server_close()))
        self.base = f"http://127.0.0.1:{self.srv.server_port}"

    def req(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        r = urllib.request.Request(self.base + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(r, timeout=10) as resp:
                return resp.status, resp.read().decode(), resp.headers
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode(), e.headers

    def test_chat_records_run_and_returns_request_id(self):
        status, body, headers = self.req("/api/chat", {"prompt": "hello", "mode": "multi"})
        rid = json.loads(body)["request_id"]
        self.assertEqual((status, headers["X-Request-Id"]), (200, rid))
        runs = json.loads(self.req("/api/runs")[1])
        self.assertEqual((len(runs), runs[0]["request_id"], runs[0]["calls"], runs[0]["has_content"]), (1, rid, 2, False))
        detail = json.loads(self.req(f"/api/runs/{runs[0]['id']}")[1])
        self.assertNotIn("prompt", detail)
        self.assertNotIn(SECRET, json.dumps(detail))

    def test_metrics_json_and_prometheus(self):
        self.req("/api/chat", {"prompt": "hello", "mode": "multi"})
        m = json.loads(self.req("/api/metrics?hours=1")[1])
        self.assertEqual({p["provider"] for p in m["providers"]}, {"a", "b"})
        self.assertEqual(m["totals"], {"runs": 1, "calls": 2})
        status, text, headers = self.req("/api/metrics?format=prometheus")
        self.assertIn("mie_provider_calls_total", text)
        self.assertTrue(headers["Content-Type"].startswith("text/plain"))

    def test_providers_endpoint_shows_usage(self):
        self.req("/api/chat", {"prompt": "hello"})
        prov = {p["name"]: p for p in json.loads(self.req("/api/providers")[1])}
        self.assertEqual(sum(p["usage"]["calls_today"] for p in prov.values()), 1)

    def test_purge(self):
        self.req("/api/chat", {"prompt": "hello"})
        self.assertEqual(self.req("/api/purge", {"nope": 1})[0], 422)
        self.assertEqual(self.req("/api/purge", {"older_than_days": -1})[0], 422)
        self.assertEqual(self.req("/api/purge", {"older_than_days": 1})[0], 200)
        self.assertEqual(len(json.loads(self.req("/api/runs")[1])), 1)       # nothing that old
        status, body, _ = self.req("/api/purge", {"all": True})
        self.assertEqual(json.loads(body)["deleted"], {"runs": 1, "calls": 1})
        self.assertEqual(json.loads(self.req("/api/runs")[1]), [])

    def test_bad_params_and_unknown_run(self):
        self.assertEqual(self.req("/api/runs/999")[0], 404)
        self.assertEqual(self.req("/api/runs/abc")[0], 404)
        self.assertEqual(self.req("/api/runs?limit=abc")[0], 200)
        self.assertEqual(self.req("/api/metrics?hours=-5")[0], 200)

    def test_auth_covers_new_endpoints(self):
        self.srv.token = "t0k"
        for path in ("/api/metrics", "/api/runs", "/api/runs/1"):
            self.assertEqual(self.req(path)[0], 401, path)
        self.assertEqual(self.req("/api/purge", {"all": True})[0], 401)

    def test_persistence_failure_does_not_fail_request(self):
        self.tel.store.close()                                   # break the DB under the server
        status, body, _ = self.req("/api/chat", {"prompt": "hello"})
        self.assertEqual(status, 200)
        self.assertIsNotNone(json.loads(body)["answer"])


class DisabledPersistenceTests(unittest.TestCase):
    def test_endpoints_503_without_telemetry(self):
        srv = Server(("127.0.0.1", 0), {"a": FakeProvider("a")}, "", None)
        threading.Thread(target=lambda: srv.serve_forever(0.01), daemon=True).start()
        self.addCleanup(lambda: (srv.shutdown(), srv.server_close()))
        for path in ("/api/metrics", "/api/runs"):
            with self.assertRaises(urllib.error.HTTPError) as cm:
                urllib.request.urlopen(f"http://127.0.0.1:{srv.server_port}{path}")
            self.assertEqual(cm.exception.code, 503)


if __name__ == "__main__":
    unittest.main()
