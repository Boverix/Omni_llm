import dataclasses
import json
import socket
import threading
import time
import unittest
import urllib.error
import urllib.request

from mie.cache import ResponseCache, from_env
from mie.calls import add_observer
from mie.schemas import ChatRequest, ChatResponse, ProviderResult
from mie.security import Security
from mie.server import Server
from mie.store import Store
from mie.telemetry import Telemetry
from tests.helpers import FakeProvider


def resp(ok=True, calls=3, tokens=30):
    return ChatResponse("single", "answer" if ok else None, [ProviderResult("a", "m", ok, text="answer" if ok else "")],
                        ["a"], calls=calls, tokens=tokens)


class Clock:
    t = 0.0
    def __call__(self): return self.t


class CacheUnitTests(unittest.TestCase):
    def test_key_depends_on_everything_that_changes_the_answer(self):
        base = dict(prompt="q", temperature=0.0)
        k = ResponseCache.key(ChatRequest(**base))
        self.assertEqual(k, ResponseCache.key(ChatRequest(**base)))
        for change in ({"prompt": "other"}, {"mode": "multi"}, {"providers": ["a"]}, {"temperature": 0.5}, {"max_tokens": 5},
                       {"privacy": "no-training"}, {"system": "be brief"}, {"max_providers": 2}, {"rounds": 3}, {"max_calls": 5}):
            self.assertNotEqual(k, ResponseCache.key(ChatRequest(**{**base, **change})), change)

    def test_only_deterministic_requests_are_cacheable_unless_overridden(self):
        c = ResponseCache(60)
        self.assertTrue(c.cacheable(ChatRequest(prompt="q", temperature=0)))
        self.assertFalse(c.cacheable(ChatRequest(prompt="q", temperature=0.7)))
        self.assertTrue(ResponseCache(60, cache_all=True).cacheable(ChatRequest(prompt="q", temperature=0.7)))
        self.assertFalse(ResponseCache(0).cacheable(ChatRequest(prompt="q", temperature=0)))      # disabled when ttl is 0

    def test_hit_is_free_expires_and_failures_are_never_stored(self):
        clock = Clock()
        c = ResponseCache(10, clock=clock)
        c.put("k", resp(ok=False))
        self.assertIsNone(c.get("k"))
        c.put("k", resp())
        hit = c.get("k")
        self.assertEqual((hit.answer, hit.calls, hit.tokens), ("answer", 0, 0))                   # costs nothing
        clock.t = 11
        self.assertIsNone(c.get("k"))
        self.assertEqual(c.stats()["entries"], 0)

    def test_lru_eviction_and_clear(self):
        c = ResponseCache(100, max_entries=2)
        c.put("a", resp()); c.put("b", resp()); c.get("a"); c.put("c", resp())
        self.assertIsNone(c.get("b"))                                                              # least recently used went
        self.assertIsNotNone(c.get("a"))
        self.assertEqual(c.clear(), 2)
        self.assertIsNone(c.get("a"))

    def test_single_flight(self):
        c = ResponseCache(100)
        f1, lead1 = c.begin("k")
        f2, lead2 = c.begin("k")
        self.assertEqual((lead1, lead2, f1 is f2), (True, False, True))
        out = []
        t = threading.Thread(target=lambda: out.append(f2.wait(5)))
        t.start()
        c.finish("k", f1, resp())
        t.join()
        self.assertEqual(out[0].answer, "answer")
        _, lead3 = c.begin("k")
        self.assertTrue(lead3)                                                                     # flight ended; a new one may start

    def test_a_failed_leader_releases_followers_with_nothing(self):
        c = ResponseCache(100)
        f, _ = c.begin("k")
        f2, _ = c.begin("k")
        c.finish("k", f, None)
        self.assertIsNone(f2.wait(1))

    def test_env_configuration(self):
        self.assertFalse(from_env({}).enabled)
        c = from_env({"MIE_CACHE_TTL": "300", "MIE_CACHE_ENTRIES": "5", "MIE_CACHE_ALL": "1"})
        self.assertEqual((c.ttl, c.max_entries, c.cache_all), (300.0, 5, True))
        self.assertFalse(from_env({"MIE_CACHE_TTL": "junk"}).enabled)
        self.assertEqual(from_env({"MIE_CACHE_TTL": "999999999"}).ttl, 86_400.0)                   # bounded to a day


class ServerCacheTests(unittest.TestCase):
    def setUp(self):
        self.provider = FakeProvider("a", text="the answer", tokens=7)
        self.tel = Telemetry(Store())
        self.addCleanup(self.tel.store.close)
        self.cache = ResponseCache(60)
        self.srv = Server(("127.0.0.1", 0), {"a": self.provider}, "", self.tel, Security(rate_per_min=10**6, chat_per_min=10**6), self.cache)
        threading.Thread(target=lambda: self.srv.serve_forever(0.02), daemon=True).start()
        self.addCleanup(lambda: (self.srv.shutdown(), self.srv.server_close()))
        self.port = self.srv.server_port

    def post(self, path, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def test_second_identical_request_is_a_free_cache_hit(self):
        status, first = self.post("/api/chat", {"prompt": "q", "temperature": 0})
        _, second = self.post("/api/chat", {"prompt": "q", "temperature": 0})
        self.assertEqual((first["cache"], second["cache"]), ("miss", "hit"))
        self.assertEqual((second["answer"], second["calls"], second["tokens"]), ("the answer", 0, 0))
        self.assertEqual(self.provider.calls, 1)
        self.assertNotEqual(first["request_id"], second["request_id"])
        feats = self.tel.metrics()["features"]
        self.assertEqual(feats["cache_hits"], 1)

    def test_creative_and_different_requests_are_not_served_from_the_cache(self):
        self.post("/api/chat", {"prompt": "q", "temperature": 0.9})
        _, again = self.post("/api/chat", {"prompt": "q", "temperature": 0.9})
        self.assertNotIn("cache", again)
        self.post("/api/chat", {"prompt": "different", "temperature": 0})
        self.assertEqual(self.provider.calls, 3)

    def test_concurrent_identical_requests_share_one_provider_call(self):
        self.provider.delay = 0.6
        results = []
        ts = [threading.Thread(target=lambda: results.append(self.post("/api/chat", {"prompt": "q", "temperature": 0})[1])) for _ in range(4)]
        [t.start() for t in ts]; [t.join() for t in ts]
        self.assertEqual(self.provider.calls, 1)
        self.assertEqual(sorted(r["cache"] for r in results).count("dedup") + sorted(r["cache"] for r in results).count("hit"), 3)
        self.assertEqual({r["answer"] for r in results}, {"the answer"})

    def test_failures_are_not_cached_and_the_next_request_retries(self):
        from mie.providers.base import ProviderError
        self.provider.error = ProviderError("auth", "x")
        _, bad = self.post("/api/chat", {"prompt": "q", "temperature": 0})
        self.assertIsNone(bad["answer"])
        self.provider.error = None
        self.provider.health.cooldown_until = 0
        _, good = self.post("/api/chat", {"prompt": "q", "temperature": 0})
        self.assertEqual(good["answer"], "the answer")

    def test_delete_everything_also_clears_cached_answers(self):
        self.post("/api/chat", {"prompt": "q", "temperature": 0})
        self.assertEqual(self.cache.stats()["entries"], 1)
        _, out = self.post("/api/purge", {"all": True})
        self.assertEqual(out["cache_cleared"], 1)
        _, after = self.post("/api/chat", {"prompt": "q", "temperature": 0})
        self.assertEqual(after["cache"], "miss")

    def test_secrets_are_screened_before_the_cache_sees_them(self):
        status, out = self.post("/api/chat", {"prompt": "key AKIAIOSFODNN7EXAMPLE", "temperature": 0})
        self.assertEqual(status, 422)
        self.assertEqual(self.cache.stats()["entries"], 0)

    def test_cache_stats_appear_in_metrics(self):
        self.post("/api/chat", {"prompt": "q", "temperature": 0})
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/metrics", timeout=5) as r:
            m = json.load(r)
        self.assertEqual((m["cache"]["enabled"], m["cache"]["entries"]), (True, 1))


class StreamTests(unittest.TestCase):
    SECRET = "SENTINEL-ANSWER-TEXT-31337"

    def setUp(self):
        self.a = FakeProvider("a", text=self.SECRET, tokens=3, delay=0.15)
        self.b = FakeProvider("b", text=self.SECRET, tokens=4, delay=0.3)
        self.tel = Telemetry(Store())
        self.addCleanup(self.tel.store.close)
        self.tel.attach({"a": self.a, "b": self.b})
        self.addCleanup(self.tel.detach)
        self.srv = Server(("127.0.0.1", 0), {"a": self.a, "b": self.b}, "", self.tel, Security(rate_per_min=10**6, chat_per_min=10**6))
        threading.Thread(target=lambda: self.srv.serve_forever(0.02), daemon=True).start()
        self.addCleanup(lambda: (self.srv.shutdown(), self.srv.server_close()))
        self.port = self.srv.server_port

    def stream(self, body, path="/api/chat/stream", headers=""):
        data = json.dumps(body).encode()
        with socket.create_connection(("127.0.0.1", self.port), timeout=10) as s:
            s.sendall(f"POST {path} HTTP/1.0\r\nHost: 127.0.0.1:{self.port}\r\nContent-Type: application/json\r\n{headers}"
                      f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
            raw = b""
            while chunk := s.recv(65536):
                raw += chunk
        head, _, payload = raw.partition(b"\r\n\r\n")
        events = []
        for block in (payload.decode().split("\n\n") if b"text/event-stream" in head else []):
            if block.strip():
                lines = dict(l.split(": ", 1) for l in block.splitlines())
                events.append((lines["event"], json.loads(lines["data"])))
        return head.decode(), events

    def test_progress_events_then_the_full_result(self):
        head, events = self.stream({"prompt": "hello", "mode": "multi"})
        self.assertIn("200", head.split("\r\n")[0])
        self.assertIn("text/event-stream", head)
        self.assertIn("X-Accel-Buffering: no", head)
        names = [e[0] for e in events]
        self.assertEqual((names[0], names[-1]), ("start", "done"))
        calls = [d for n, d in events if n == "call"]
        self.assertEqual([c["provider"] for c in calls], ["a", "b"])                              # a (0.15 s) before b (0.3 s)
        done = events[-1][1]
        self.assertEqual({r["text"] for r in done["results"]}, {self.SECRET})
        self.assertEqual(done["request_id"], events[0][1]["request_id"])

    def test_progress_events_never_carry_answer_text(self):
        _, events = self.stream({"prompt": "hello", "mode": "multi"})
        for name, data in events:
            if name in ("start", "call"):
                self.assertNotIn(self.SECRET, json.dumps(data))
                self.assertNotIn("hello", json.dumps(data))

    def test_events_of_other_requests_do_not_leak_into_a_stream(self):
        other = []
        t = threading.Thread(target=lambda: other.append(self.stream({"prompt": "second", "mode": "single", "providers": ["b"]})[1]))
        t.start()
        _, events = self.stream({"prompt": "first", "mode": "single", "providers": ["a"]})
        t.join()
        self.assertEqual([d["provider"] for n, d in events if n == "call"], ["a"])
        self.assertEqual([d["provider"] for n, d in other[0] if n == "call"], ["b"])

    def test_errors_before_the_stream_starts_are_ordinary_json_errors(self):
        data = json.dumps({"prompt": "key AKIAIOSFODNN7EXAMPLE"}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/api/chat/stream", data=data, headers={"Content-Type": "application/json"})
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req, timeout=5)
        self.assertEqual(cm.exception.code, 422)
        self.assertEqual(self.a.calls + self.b.calls, 0)
        bad = urllib.request.Request(f"http://127.0.0.1:{self.port}/api/chat/stream", data=b"{}", headers={"Content-Type": "application/json"})
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(bad, timeout=5)
        self.assertEqual(cm.exception.code, 422)

    def test_stream_endpoint_is_gated_like_chat(self):
        self.srv.token = "t" * 24
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{self.port}/api/chat/stream", data=b'{"prompt":"x"}',
                                                          headers={"Content-Type": "application/json"}), timeout=5)
        self.assertEqual(cm.exception.code, 401)
        head, _ = self.stream({"prompt": "x"}, headers="Origin: http://evil.example\r\nAuthorization: Bearer " + "t" * 24 + "\r\n")
        self.assertIn("403", head.split("\r\n")[0])

    def test_a_client_that_disconnects_mid_stream_does_not_hurt_the_server_and_the_run_is_still_recorded(self):
        data = json.dumps({"prompt": "hello", "mode": "multi"}).encode()
        s = socket.create_connection(("127.0.0.1", self.port), timeout=5)
        s.sendall(f"POST /api/chat/stream HTTP/1.0\r\nHost: 127.0.0.1:{self.port}\r\nContent-Length: {len(data)}\r\n\r\n".encode() + data)
        s.recv(200)
        s.close()                                                                                # gone after the first bytes
        time.sleep(0.8)
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/health", timeout=5) as r:
            self.assertEqual(r.status, 200)
        self.assertEqual(self.tel.metrics()["totals"]["runs"], 1)

    def test_cache_hit_streams_instantly(self):
        self.srv.cache = ResponseCache(60)
        self.stream({"prompt": "q", "temperature": 0, "mode": "single", "providers": ["a"]})
        calls_before = self.a.calls
        _, events = self.stream({"prompt": "q", "temperature": 0, "mode": "single", "providers": ["a"]})
        self.assertEqual(self.a.calls, calls_before)
        self.assertEqual([n for n, _ in events], ["start", "done"])
        self.assertEqual(events[-1][1]["cache"], "hit")


if __name__ == "__main__":
    unittest.main()
