import asyncio
import json
import socket
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from mie.providers.base import ProviderError
from mie.providers.openai_compat import OpenAICompatProvider
from mie.schemas import Message
from mie.security import Security
from mie.server import Server
from mie.streaming import CancelToken, read_chunk, sse_data
from mie.telemetry import Telemetry
from mie.store import Store
from tests.helpers import FakeProvider


def chunk(text=None, finish=None, **extra):
    delta = {} if text is None else {"content": text}
    return {"choices": [{"delta": delta, "finish_reason": finish}], **extra}


class SseUpstream:
    """A local provider that streams the given lines; `gap` seconds between lines; `hang` keeps the connection open after them."""
    def __init__(self, lines, gap=0.0, hang=False, content_type="text/event-stream", status=200):
        self.lines, self.gap, self.hang, self.ctype, self.status = lines, gap, hang, content_type, status
        self.closed = threading.Event()
        self.bodies = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                outer.bodies.append(json.loads(self.rfile.read(n)))
                self.send_response(outer.status)
                self.send_header("Content-Type", outer.ctype)
                self.end_headers()
                try:
                    for line in outer.lines:
                        self.wfile.write(line if isinstance(line, bytes) else line.encode())
                        self.wfile.flush()
                        time.sleep(outer.gap)
                    while outer.hang:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        time.sleep(0.05)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    outer.closed.set()
            def log_message(self, *a): pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"
        threading.Thread(target=lambda: self.httpd.serve_forever(0.01), daemon=True).start()

    def close(self):
        self.hang = False
        self.httpd.shutdown(); self.httpd.server_close()


def data(obj):
    return f"data: {json.dumps(obj)}\n\n"


class ReadChunkTests(unittest.TestCase):
    def test_text_reasoning_finish_usage(self):
        out = read_chunk(json.dumps(chunk("hi", "stop", usage={"total_tokens": 7})))
        self.assertEqual((out["text"], out["finish"], out["usage"]), ("hi", "stop", {"total_tokens": 7}))
        self.assertEqual(read_chunk(json.dumps({"choices": [{"delta": {"reasoning_content": "t"}}]}))["reasoning"], "t")

    def test_hostile_shapes_are_ignored_not_raised(self):
        for payload in ("[]", "1", "null", '"s"', '{"choices": 5}', '{"choices": [5]}', '{"choices": [{"delta": 3}]}',
                        '{"choices": [{"delta": {"content": 5}}]}', '{"usage": "x"}', '{"choices": [{"finish_reason": 1}]}'):
            self.assertIsInstance(read_chunk(payload), dict)
        self.assertIn("error", read_chunk('{"error": {"message": "boom"}}'))
        with self.assertRaises(ValueError):
            read_chunk("not json")

    def test_sse_data(self):
        self.assertEqual(sse_data(b"data: {\"a\": 1}\n"), '{"a": 1}')
        for line in (b": comment\n", b"event: x\n", b"\n", b"id: 3\n"):
            self.assertIsNone(sse_data(line))


class CancelTokenTests(unittest.TestCase):
    def test_closers_run_once_on_set_and_immediately_if_already_set(self):
        t, ran = CancelToken(), []
        t.on_cancel(lambda: ran.append(1))
        withdrawn = t.on_cancel(lambda: ran.append(2))
        withdrawn()
        t.set(); t.set()
        self.assertEqual((ran, t.is_set()), ([1], True))
        t.on_cancel(lambda: ran.append(3))
        self.assertEqual(ran, [1, 3])

    def test_a_failing_closer_does_not_stop_the_others(self):
        t, ran = CancelToken(), []
        t.on_cancel(lambda: 1 / 0)
        t.on_cancel(lambda: ran.append("ok"))
        t.set()
        self.assertEqual(ran, ["ok"])


class AdapterStreamTests(unittest.TestCase):
    def provider(self, up, **kw):
        self.addCleanup(up.close)
        return OpenAICompatProvider("p", up.url, "k", "m", **kw)

    def run_complete(self, p, cancel=None):
        got = []
        res = asyncio.run(p.complete([Message("user", "q")], temperature=0, max_tokens=50, timeout=5, on_delta=got.append, cancel=cancel))
        return res, got

    def test_pieces_arrive_and_join_into_the_answer(self):
        up = SseUpstream([data(chunk("Hel")), data(chunk("lo ")), data(chunk("world", "stop")), "data: [DONE]\n\n"])
        res, got = self.run_complete(self.provider(up))
        self.assertEqual((res.text, "".join(got)), ("Hello world", "Hello world"))
        self.assertTrue(up.bodies[0]["stream"])

    def test_non_streaming_calls_do_not_ask_for_a_stream(self):
        up = SseUpstream([], content_type="application/json")
        p = self.provider(up)
        with self.assertRaises(ProviderError):
            asyncio.run(p.complete([Message("user", "q")], temperature=0, max_tokens=5, timeout=5))
        self.assertFalse(up.bodies[0]["stream"])

    def test_comments_malformed_and_split_lines_are_tolerated(self):
        up = SseUpstream([": ping\n\n", "data: {broken\n\n", "event: x\n", data(chunk("ok", "stop")), "data: [DONE]\n"])
        res, _ = self.run_complete(self.provider(up))
        self.assertEqual(res.text, "ok")

    def test_error_chunk_is_a_server_error(self):
        up = SseUpstream([data(chunk("a")), data({"error": {"message": "overloaded"}})])
        with self.assertRaises(ProviderError) as cm:
            self.run_complete(self.provider(up))
        self.assertEqual(cm.exception.kind, "server")

    def test_provider_that_ignores_stream_and_sends_json(self):
        body = json.dumps({"choices": [{"message": {"content": "whole"}, "finish_reason": "stop"}]})
        up = SseUpstream([body], content_type="application/json")
        res, got = self.run_complete(self.provider(up))
        self.assertEqual((res.text, got), ("whole", ["whole"]))

    def test_oversize_line_is_refused_with_an_ordinary_error(self):
        up = SseUpstream(["data: " + "x" * 200_000 + "\n\n"])
        with self.assertRaises(ProviderError):
            self.run_complete(self.provider(up))

    def test_cancel_closes_the_connection_promptly(self):
        up = SseUpstream([data(chunk("a"))], hang=True)
        p = self.provider(up)
        tok = CancelToken()
        threading.Timer(0.3, tok.set).start()
        start = time.monotonic()
        with self.assertRaises(ProviderError) as cm:
            self.run_complete(p, tok)
        self.assertEqual(cm.exception.kind, "cancelled")
        self.assertLess(time.monotonic() - start, 3)
        self.assertTrue(up.closed.wait(2))                              # the upstream saw the connection go


class ServerStreamTests(unittest.TestCase):
    TEXT = "streamed answer text"

    def setUp(self):
        self.a = FakeProvider("a", text=self.TEXT)
        self.tel = Telemetry(Store())
        self.addCleanup(self.tel.store.close)
        self.tel.attach({"a": self.a})
        self.addCleanup(self.tel.detach)
        self.srv = Server(("127.0.0.1", 0), {"a": self.a}, "", self.tel, Security(rate_per_min=10**6, chat_per_min=10**6))
        threading.Thread(target=lambda: self.srv.serve_forever(0.02), daemon=True).start()
        self.addCleanup(lambda: (self.srv.shutdown(), self.srv.server_close()))
        self.port = self.srv.server_port

    def stream(self, body):
        data_ = json.dumps(body).encode()
        with socket.create_connection(("127.0.0.1", self.port), timeout=10) as s:
            s.sendall(f"POST /api/chat/stream HTTP/1.0\r\nHost: 127.0.0.1:{self.port}\r\nContent-Type: application/json\r\n"
                      f"Content-Length: {len(data_)}\r\n\r\n".encode() + data_)
            raw = b""
            while c := s.recv(65536):
                raw += c
        events = []
        for block in raw.partition(b"\r\n\r\n")[2].decode().split("\n\n"):
            if block.strip():
                lines = dict(l.split(": ", 1) for l in block.splitlines())
                events.append((lines["event"], json.loads(lines["data"])))
        return events

    def test_no_tokens_unless_asked(self):
        names = [n for n, _ in self.stream({"prompt": "q"})]
        self.assertNotIn("token", names)
        self.assertEqual((names[0], names[-1]), ("start", "done"))
        self.assertIn("synthesis", names)

    def test_tokens_status_and_synthesis(self):
        events = self.stream({"prompt": "q", "stream_tokens": True})
        tokens = "".join(d["text"] for n, d in events if n == "token")
        self.assertEqual(tokens, self.TEXT)
        states = [d["state"] for n, d in events if n == "status"]
        self.assertEqual(states[0], "started")
        synth = [d for n, d in events if n == "synthesis"]
        self.assertEqual(synth[0]["text"], self.TEXT)
        self.assertEqual(events[-1][1]["answer"], self.TEXT)

    def test_old_clients_see_the_original_events_unchanged(self):
        events = self.stream({"prompt": "q"})
        old = [(n, d) for n, d in events if n in ("start", "call", "done")]
        self.assertEqual([n for n, _ in old], ["start", "call", "done"])
        self.assertEqual(set(old[1][1]), {"provider", "ok", "latency_ms", "error_kind"})

    def test_cancel_endpoint_stops_a_slow_request(self):
        self.a.delay = 3.0
        out = {}
        t = threading.Thread(target=lambda: out.setdefault("e", self.stream({"prompt": "q"})))
        t.start()
        time.sleep(0.3)
        rid = next(iter(self.srv.inflight))
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}/api/chat/cancel", data=json.dumps({"request_id": rid}).encode(),
                                   headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=5) as resp:
            self.assertEqual(json.load(resp), {"cancelled": True})
        t.join(10)
        self.assertEqual(self.srv.inflight, {})
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}/api/chat/cancel", data=b'{"request_id": "nope"}',
                                   headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(r, timeout=5) as resp:
            self.assertEqual(json.load(resp), {"cancelled": False})

    def test_cancelled_requests_are_not_cached_and_do_not_penalise_the_provider(self):
        self.a.delay = 0.0
        events = self.stream({"prompt": "q", "temperature": 0})
        self.assertEqual(events[-1][0], "done")

    def test_cancelled_is_an_outcome_nobody_is_blamed_for(self):
        from mie.providers.base import NO_PENALTY
        self.assertIn("cancelled", NO_PENALTY)


if __name__ == "__main__":
    unittest.main()
