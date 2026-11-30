"""Paths the audit found untested: each test targets code that no test executed."""
import json
import socket
import threading
import time
import unittest
import urllib.error
import urllib.request

from mie.orchestrator import run_chat
from mie.providers.base import ProviderError, ProviderHealth
from mie.routing import classify, rank
from mie.schemas import ChatRequest, ValidationError
from mie.security import Security
from mie.server import Server
from mie.store import Store
from mie.telemetry import Telemetry, summarize
from tests.helpers import FakeProvider


class RouterQuotaTests(unittest.TestCase):
    def test_requests_per_minute_headroom_prefers_the_less_used_provider(self):
        busy, idle = FakeProvider("busy"), FakeProvider("idle")
        busy.health = ProviderHealth(rpm_limit=10)
        idle.health = ProviderHealth(rpm_limit=10)
        for _ in range(8):
            busy.health.record_attempt()
        r = ChatRequest(prompt="hi")
        out = rank(classify(r), {"busy": busy, "idle": idle}, r)
        self.assertEqual([p.name for p in out.ranked], ["idle", "busy"])
        self.assertTrue(any("quota headroom" in x for x in out.reasons["busy"]))
        self.assertGreater(out.scores["idle"], out.scores["busy"])


class ValidatorTests(unittest.TestCase):
    def bad(self, **kw):
        with self.assertRaises(ValidationError):
            ChatRequest.from_json({"prompt": "x", **kw})

    def test_every_field_validator_rejects_garbage(self):
        self.bad(privacy="public")
        self.bad(privacy=5)
        self.bad(max_providers=0)
        self.bad(max_providers=7)
        self.bad(max_providers="3")
        self.bad(max_providers=True)
        self.bad(providers=["a", 5])
        self.bad(providers="a")
        self.bad(providers=["a"] * 21)
        self.bad(allow_sensitive="yes")
        self.bad(rounds=0)
        self.bad(max_calls=1)

    def test_valid_values_pass(self):
        r = ChatRequest.from_json({"prompt": "x", "privacy": "no-training", "max_providers": 3, "providers": ["a", "b"]})
        self.assertEqual((r.privacy, r.max_providers, r.providers), ("no-training", 3, ["a", "b"]))


class MetricsFeatureTests(unittest.TestCase):
    def test_debate_judge_and_cache_counters(self):
        s = Store()
        self.addCleanup(s.close)
        def run(**meta):
            s.add_run(request_id="r", mode="debate", requested_mode="debate", ok=True, calls=3, latency_ms=10, privacy="any", meta=meta)
        run(workflow="debate", converged=True, consensus_method="judge", judge_is_participant=True)
        run(workflow="debate", converged=False, consensus_method="heuristic")
        run(workflow="verify", revised=True, tool_mismatches=2)
        f = s.metrics(0)["features"]
        self.assertEqual((f["debate_runs"], f["converged"], f["judged"], f["heuristic_fallbacks"], f["judge_participant"]), (2, 1, 1, 1, 1))
        self.assertEqual((f["workflow_runs"], f["revised"], f["tool_mismatches"]), (3, 1, 2))


class SummaryTests(unittest.IsolatedAsyncioTestCase):
    async def test_consensus_runs_are_summarised_without_content(self):
        judge = lambda m: json.dumps({"final_answer": "SECRET-TEXT", "agreements": [], "contradictions": [], "unsupported_claims": [],
                                      "scores": {}, "uncertainties": []}) if "impartial evaluator" in m[0].content else "SECRET-TEXT"
        ps = {n: FakeProvider(n, text=judge) for n in "abc"}
        resp = await run_chat(ChatRequest(prompt="Design a comprehensive comparison", mode="consensus"), ps)
        meta = summarize(resp)
        self.assertEqual(meta["consensus_method"], "judge")
        self.assertIn("judge_is_participant", meta)
        self.assertNotIn("SECRET-TEXT", json.dumps(meta))


class ServerEdgeTests(unittest.TestCase):
    def setUp(self):
        class Broken(FakeProvider):
            async def list_models(self, timeout=15.0):
                raise ProviderError("auth", "bad key")
        self.srv = Server(("127.0.0.1", 0), {"a": FakeProvider("a", text="hi"), "broken": Broken("broken")}, "", None,
                          Security(rate_per_min=100000, chat_per_min=100000))
        threading.Thread(target=lambda: self.srv.serve_forever(0.02), daemon=True).start()
        self.addCleanup(lambda: (self.srv.shutdown(), self.srv.server_close()))
        self.port = self.srv.server_port

    def raw(self, request: bytes, read=True) -> bytes:
        with socket.create_connection(("127.0.0.1", self.port), timeout=5) as s:
            s.sendall(request)
            if not read:
                return b""
            s.settimeout(3)
            chunks = []
            try:
                while True:
                    c = s.recv(4096)
                    if not c:
                        break
                    chunks.append(c)
            except OSError:
                pass
            return b"".join(chunks)

    def test_post_without_content_length_is_411(self):
        out = self.raw(f"POST /api/chat HTTP/1.0\r\nHost: 127.0.0.1:{self.port}\r\n\r\n".encode())
        self.assertIn(b" 411 ", out.split(b"\r\n")[0])

    def test_models_endpoint_reports_provider_failure_as_502(self):
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/providers/broken/models", timeout=5)
        self.assertEqual(cm.exception.code, 502)
        self.assertIn("auth", cm.exception.read().decode())

    def test_client_that_announces_a_huge_body_and_vanishes_does_not_hurt_the_server(self):
        self.raw(f"POST /api/chat HTTP/1.0\r\nHost: 127.0.0.1:{self.port}\r\nContent-Length: 50000000\r\n\r\nabc".encode(), read=False)
        time.sleep(0.3)
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/health", timeout=5) as r:
            self.assertEqual(r.status, 200)

    def test_unknown_api_paths_404(self):
        for path in ("/api/", "/api/nothing/here", "/api/providers/a/other"):
            with self.assertRaises(urllib.error.HTTPError) as cm:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=5)
            self.assertEqual(cm.exception.code, 404, path)


class WorkflowEdgeTests(unittest.IsolatedAsyncioTestCase):
    async def test_workflow_with_no_usable_provider_answers_nothing_and_says_why(self):
        down = FakeProvider("down")
        down.health.record_failure(ProviderError("auth", "x"))
        for mode in ("verify", "agents", "debate"):
            r = await run_chat(ChatRequest(prompt="hi", mode=mode), {"down": down})
            self.assertIsNone(r.answer, mode)
            self.assertTrue(r.workflow["warnings"], mode)


if __name__ == "__main__":
    unittest.main()
