import json
import os
import re
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from mie import sensitive
from mie.security import AuthGuard, RateLimiter, Security, from_env, startup_problems
from mie.server import STATIC_DIR, Server
from tests.helpers import FakeProvider

AWS = "AKIAIOSFODNN7EXAMPLE"
OPENAI = "sk-proj-abcdefghijklmnopqrstuvwx1234"
CARD = "4111 1111 1111 1111"   # standard Visa test number


class Clock:
    t = 100.0
    def __call__(self): return self.t


class SensitiveTests(unittest.TestCase):
    def kinds(self, text, known=frozenset()):
        return [f.kind for f in sensitive.scan(text, known)]

    def test_true_positives(self):
        cases = {
            "private_key": "-----BEGIN RSA PRIVATE KEY-----\nMIIE",
            "aws_access_key": f"id {AWS}",
            "google_api_key": "AIza" + "A" * 35,
            "api_key": OPENAI,
            "github_token": "ghp_" + "a1" * 20,
            "slack_token": "xoxb-1234567890-abcdefghij",
            "stripe_key": "sk_live_" + "a" * 20,
            "jwt": "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abcdefghijk",
            "credential_assignment": 'password = "Tr0ub4dor3Tr0ub4dor3"',
            "card_number": f"pay with {CARD} please",
        }
        for kind, text in cases.items():
            with self.subTest(kind=kind):
                self.assertIn(kind, self.kinds(text))

    def test_no_false_positives_on_ordinary_text(self):
        for text in ["What is the capital of France?", "token = get_token()", "password = 'short1'", "api_key = None",
                     "version 1.2.3 build 20240101", "call 1234 5678 9012 3456", "order 1111111111111111",
                     "the sk-learn library", "ghp is not a token", "x" * 300, "My phone is 555-0100"]:
            with self.subTest(text=text[:40]):
                self.assertEqual(self.kinds(text), [])

    def test_configured_secret_detected_wherever_it_appears(self):
        self.assertEqual(self.kinds("hello s3cr3t-value-123 and again s3cr3t-value-123", frozenset({"s3cr3t-value-123"})),
                         ["configured_secret", "configured_secret"])

    def test_findings_never_contain_the_value(self):
        fs = sensitive.scan(f"{AWS} {OPENAI}")
        self.assertNotIn(AWS, repr(fs))
        self.assertNotIn("abcdefgh", repr(fs))

    def test_mask(self):
        text = f"use {AWS} and card {CARD}."
        out = sensitive.mask(text, sensitive.scan(text))
        self.assertEqual(out, "use [REDACTED:aws_access_key] and card [REDACTED:card_number].")

    def test_overlapping_matches_merge(self):
        fs = sensitive.scan(f"api_key = {OPENAI}")
        self.assertEqual(len(fs), 1)


class GuardTests(unittest.TestCase):
    def test_rate_limiter_burst_then_refill(self):
        c = Clock(); rl = RateLimiter(60, clock=c)           # 1 token/s, burst 16
        allowed = sum(rl.allow("a") == 0 for _ in range(40))
        self.assertEqual(allowed, rl.capacity)
        wait = rl.allow("a")
        self.assertGreater(wait, 0)
        c.t += 1.1
        self.assertEqual(rl.allow("a"), 0)
        self.assertEqual(rl.allow("other"), 0)               # keys are independent

    def test_rate_limiter_disabled_at_zero(self):
        self.assertEqual(RateLimiter(0).allow("a"), 0)

    def test_lockout_after_repeated_failures_and_expiry(self):
        c = Clock(); g = AuthGuard(max_failures=3, lockout=60, clock=c)
        for _ in range(2):
            g.failure("ip")
        self.assertEqual(g.retry_after("ip"), 0)
        g.failure("ip")
        self.assertAlmostEqual(g.retry_after("ip"), 60, delta=1)
        self.assertEqual(g.retry_after("other"), 0)
        c.t += 61
        self.assertEqual(g.retry_after("ip"), 0)

    def test_failures_outside_window_do_not_accumulate_and_success_resets(self):
        c = Clock(); g = AuthGuard(max_failures=3, window=10, clock=c)
        g.failure("ip"); g.failure("ip"); c.t += 11; g.failure("ip")
        self.assertEqual(g.retry_after("ip"), 0)
        g.failure("ip"); g.success("ip"); g.failure("ip")
        self.assertEqual(g.retry_after("ip"), 0)

    def test_host_and_origin_checks(self):
        s = Security(extra_hosts={"mie.example.com"})
        s.bind(8000)
        for ok in ["127.0.0.1:8000", "localhost:8000", "LOCALHOST:8000", "[::1]:8000", "mie.example.com", "mie.example.com:443"]:
            self.assertTrue(s.host_ok(ok), ok)
        for bad in [None, "", "evil.com", "evil.com:8000", "127.0.0.1:9999", "localhost", "127.0.0.1.evil.com:8000"]:
            self.assertFalse(s.host_ok(bad), str(bad))
        self.assertTrue(s.origin_ok(None, "localhost:8000"))
        self.assertTrue(s.origin_ok("http://localhost:8000", "localhost:8000"))
        self.assertFalse(s.origin_ok("http://evil.com", "localhost:8000"))
        self.assertFalse(s.origin_ok("null", "localhost:8000"))

    def test_from_env_collects_known_secrets(self):
        s = from_env({"GROQ_API_KEY": "gsk_realkey12345", "APP_TOKEN": "t" * 20, "SHORT_API_KEY": "abc", "SENSITIVE_FILTER": "mask"})
        self.assertEqual(s.known_secrets, frozenset({"gsk_realkey12345", "t" * 20}))
        self.assertEqual(s.sensitive_mode, "mask")
        self.assertEqual(from_env({"SENSITIVE_FILTER": "bogus"}).sensitive_mode, "block")   # unknown value fails closed

    def test_startup_problems(self):
        errs, _ = startup_problems({"APP_TOKEN": "short"}, "0.0.0.0")
        self.assertEqual(len(errs), 2)
        errs, _ = startup_problems({"APP_TOKEN": "x" * 20, "MIE_ALLOWED_HOSTS": "mie.example.com"}, "0.0.0.0")
        self.assertEqual(errs, [])
        errs, warns = startup_problems({}, "127.0.0.1")
        self.assertEqual(errs, [])
        self.assertTrue(any("APP_TOKEN is not set" in w for w in warns))
        _, warns = startup_problems({"SENSITIVE_FILTER": "off", "APP_TOKEN": "x" * 20}, "127.0.0.1")
        self.assertTrue(any("SENSITIVE_FILTER=off" in w for w in warns))
        with tempfile.TemporaryDirectory() as d:
            f = Path(d, ".env"); f.write_text("A=1"); f.chmod(0o644)
            self.assertTrue(any("chmod 600" in w for w in startup_problems({"APP_TOKEN": "x" * 20}, "127.0.0.1", str(f))[1]))
            f.chmod(0o600)
            self.assertFalse(any("chmod" in w for w in startup_problems({"APP_TOKEN": "x" * 20}, "127.0.0.1", str(f))[1]))


class LiveServerTests(unittest.TestCase):
    def start(self, providers=None, token="", security=None):
        self.ps = providers if providers is not None else {"a": FakeProvider("a", text="hi")}
        self.srv = Server(("127.0.0.1", 0), self.ps, token, None, security or Security())
        threading.Thread(target=lambda: self.srv.serve_forever(0.01), daemon=True).start()
        self.addCleanup(lambda: (self.srv.shutdown(), self.srv.server_close()))
        self.base = f"http://127.0.0.1:{self.srv.server_port}"

    def req(self, path, body=None, headers=None, raw=None, method=None):
        data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
        r = urllib.request.Request(self.base + path, data=data, headers={"Content-Type": "application/json", **(headers or {})},
                                   method=method)
        try:
            with urllib.request.urlopen(r, timeout=10) as resp:
                return resp.status, resp.read().decode(), resp.headers
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode(), e.headers

    def setUp(self):
        self.start()

    # -- host / origin ----------------------------------------------------
    def test_dns_rebinding_host_is_refused_everywhere(self):
        for path in ("/", "/api/health", "/api/providers", "/static/app.js"):
            self.assertEqual(self.req(path, headers={"Host": "evil.example"})[0], 403, path)
        self.assertEqual(self.req("/api/chat", {"prompt": "x"}, headers={"Host": "evil.example"})[0], 403)

    def test_cross_origin_post_is_refused_but_same_origin_and_scripts_work(self):
        self.assertEqual(self.req("/api/chat", {"prompt": "x"}, headers={"Origin": "http://evil.example"})[0], 403)
        self.assertEqual(self.req("/api/chat", {"prompt": "x"}, headers={"Origin": "null"})[0], 403)
        self.assertEqual(self.req("/api/chat", {"prompt": "x"}, headers={"Origin": self.base})[0], 200)
        self.assertEqual(self.req("/api/chat", {"prompt": "x"})[0], 200)          # curl-style, no Origin
        self.assertEqual(self.ps["a"].calls, 2)                                   # refused ones never reached a provider

    # -- auth / lockout ---------------------------------------------------
    def test_bruteforce_lockout_blocks_even_the_right_token(self):
        self.start(token="correct-horse-battery-staple", security=Security(auth_max_failures=3, auth_lockout=60))
        for i in range(3):
            self.assertEqual(self.req("/api/providers", headers={"Authorization": f"Bearer guess{i}"})[0], 401)
        status, body, headers = self.req("/api/providers", headers={"Authorization": "Bearer correct-horse-battery-staple"})
        self.assertEqual(status, 429)
        self.assertGreaterEqual(int(headers["Retry-After"]), 1)
        self.assertIn("locked out", body)

    def test_health_and_static_do_not_need_a_token(self):
        self.start(token="x" * 20)
        self.assertEqual(self.req("/api/health")[0], 200)
        self.assertEqual(self.req("/")[0], 200)
        self.assertEqual(self.req("/api/providers")[0], 401)

    def test_wrong_scheme_and_empty_token(self):
        self.start(token="x" * 20)
        for h in ({"Authorization": "Basic " + "x" * 20}, {"Authorization": "Bearer "}, {"Authorization": ""}, {}):
            self.assertEqual(self.req("/api/providers", headers=h)[0], 401, h)

    # -- rate limit -------------------------------------------------------
    def test_rate_limit_returns_429_with_retry_after(self):
        self.start(security=Security(rate_per_min=60, chat_per_min=60))
        cap = self.srv.security.rate.capacity
        codes = [self.req("/api/health")[0] for _ in range(cap + 5)]
        self.assertEqual(codes.count(200), cap)
        status, _, headers = self.req("/api/health")
        self.assertEqual(status, 429)
        self.assertGreaterEqual(int(headers["Retry-After"]), 1)

    def test_chat_has_its_own_tighter_limit(self):
        self.start(security=Security(rate_per_min=1000, chat_per_min=8))
        codes = [self.req("/api/chat", {"prompt": "x"})[0] for _ in range(self.srv.security.chat_rate.capacity + 3)]
        self.assertEqual(codes.count(429), 3)
        self.assertEqual(self.req("/api/health")[0], 200)

    # -- static files / headers --------------------------------------------
    def test_static_whitelist_and_traversal(self):
        self.assertEqual(self.req("/static/app.js")[0], 200)
        self.assertEqual(self.req("/static/app.css")[0], 200)
        for p in ("/static/../mie/server.py", "/static/%2e%2e/mie/server.py", "/static/..%2fserver.py", "/static/index.html",
                  "/static/", "/static/app.js/../../.env", "/..%2f.env", "/.env", "//etc/passwd", "/static/app.js%00.py"):
            status = self.req(p)[0]
            self.assertIn(status, (404, 400), p)

    def test_security_headers(self):
        _, _, h = self.req("/")
        csp = h["Content-Security-Policy"]
        self.assertIn("default-src 'none'", csp)
        self.assertIn("frame-ancestors 'none'", csp)
        self.assertNotIn("unsafe-inline", csp)
        self.assertNotIn("unsafe-eval", csp)
        for k in ("X-Content-Type-Options", "Referrer-Policy", "X-Frame-Options", "Cross-Origin-Resource-Policy", "Cache-Control"):
            self.assertIn(k, h)
        self.assertNotIn("Python", h.get("Server", ""))         # no version banner
        self.assertNotIn("Access-Control-Allow-Origin", h)      # CORS stays closed

    def test_ui_has_no_inline_code(self):
        html = (STATIC_DIR / "index.html").read_text()
        self.assertEqual(re.findall(r"<script(?![^>]*\ssrc=)", html), [])
        self.assertNotRegex(html, r"<style|\son\w+\s*=|javascript:|style=")
        self.assertNotRegex((STATIC_DIR / "app.js").read_text(), r"\bstyle=|javascript:|eval\(|document\.write")

    def test_ui_escaper_handles_quotes(self):
        js = (STATIC_DIR / "app.js").read_text()
        self.assertIn("&quot;", js)
        self.assertIn("&#39;", js)

    # -- sensitive data ---------------------------------------------------
    def test_secret_in_prompt_is_blocked_before_any_provider_call(self):
        status, body, _ = self.req("/api/chat", {"prompt": f"debug this: key={AWS} fails"})
        d = json.loads(body)
        self.assertEqual(status, 422)
        self.assertEqual(d["findings"], [{"kind": "aws_access_key", "where": "prompt"}])
        self.assertNotIn(AWS, body)
        self.assertEqual(self.ps["a"].calls, 0)

    def test_secret_in_history_and_system_are_found(self):
        _, body, _ = self.req("/api/chat", {"system": f"token {OPENAI}", "messages": [{"role": "user", "content": f"card {CARD}"}], "prompt": "hi"})
        wheres = {(f["kind"], f["where"]) for f in json.loads(body)["findings"]}
        self.assertEqual(wheres, {("api_key", "system"), ("card_number", "messages[0]")})

    def test_allow_sensitive_bypass_is_explicit(self):
        self.assertEqual(self.req("/api/chat", {"prompt": f"example {AWS}", "allow_sensitive": True})[0], 200)
        self.assertEqual(self.req("/api/chat", {"prompt": "x", "allow_sensitive": "yes"})[0], 422)

    def test_mask_mode_redacts_before_sending(self):
        self.start(security=Security(sensitive_mode="mask"))
        status, body, _ = self.req("/api/chat", {"prompt": f"use {AWS} please"})
        self.assertEqual(status, 200)
        sent = " ".join(m.content for m in self.ps["a"].last_messages)
        self.assertNotIn(AWS, sent)
        self.assertIn("[REDACTED:aws_access_key]", sent)
        self.assertEqual(json.loads(body)["sensitive_masked"], [{"kind": "aws_access_key", "where": "prompt"}])
        self.assertNotIn(AWS, body)

    def test_off_mode_passes_everything(self):
        self.start(security=Security(sensitive_mode="off"))
        self.assertEqual(self.req("/api/chat", {"prompt": f"use {AWS}"})[0], 200)

    def test_configured_provider_key_is_never_forwarded(self):
        self.start(security=Security(known_secrets=frozenset({"my-private-provider-key"})))
        status, body, _ = self.req("/api/chat", {"prompt": "my-private-provider-key"})
        self.assertEqual((status, json.loads(body)["findings"][0]["kind"]), (422, "configured_secret"))
        self.assertEqual(self.ps["a"].calls, 0)

    def test_secret_values_never_reach_logs(self):
        with self.assertLogs(level="DEBUG") as cm:
            self.req("/api/chat", {"prompt": f"x {AWS}"})
            self.req("/api/chat", {"prompt": f"x {OPENAI}", "allow_sensitive": True})
            self.req("/api/nope")
        self.assertNotIn(AWS, "\n".join(cm.output))
        self.assertNotIn(OPENAI, "\n".join(cm.output))

    # -- malformed input ----------------------------------------------------
    def test_hostile_payloads_never_cause_500(self):
        self.start(security=Security(rate_per_min=6000, chat_per_min=6000))
        bombs = [b"[" * 100000, b'{"a":' * 50000, b"\xff\xfe\x00", b"{", b"null", b'"str"', b"1e999999",
                 json.dumps({"prompt": "x" * 100001}).encode(), json.dumps({"messages": [{"role": "user"}] * 200}).encode(),
                 json.dumps({"prompt": "x", "providers": ["a"] * 100}).encode()]
        for raw in bombs:
            status = self.req("/api/chat", raw=raw)[0]
            self.assertIn(status, (413, 422), raw[:20])

    def test_purge_rejects_garbage(self):
        for raw in (b"[]", b"null", b"[" * 100000, b'{"all": "true"}', b'{"older_than_days": "7"}'):
            self.assertIn(self.req("/api/purge", raw=raw)[0], (422, 503))

    def test_unsupported_methods_do_not_crash(self):
        for m in ("PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"):
            self.assertIn(self.req("/api/chat", method=m)[0], (404, 405, 501), m)
        self.assertEqual(self.req("/api/health")[0], 200)

    def test_internal_errors_are_generic(self):
        import mie.server as srv
        original = srv.run_chat
        async def boom(*a, **k):
            raise RuntimeError(f"contains the secret {AWS}")
        srv.run_chat = boom
        self.addCleanup(lambda: setattr(srv, "run_chat", original))
        with self.assertLogs("mie.server", level="ERROR") as cm:
            status, body, _ = self.req("/api/chat", {"prompt": "hello"})
        self.assertEqual((status, json.loads(body)), (500, {"detail": "internal error"}))
        self.assertNotIn(AWS, body + "\n".join(cm.output))
        self.assertEqual(self.req("/api/health")[0], 200)       # server survived

    # -- concurrency --------------------------------------------------------
    def test_concurrent_request_cap(self):
        self.start({"a": FakeProvider("a", text="slow", delay=0.6)}, security=Security(max_concurrent=1, chat_per_min=600))
        results = []
        def go():
            results.append(self.req("/api/chat", {"prompt": "x"})[0])
        ts = [threading.Thread(target=go) for _ in range(3)]
        [t.start() for t in ts]; [t.join() for t in ts]
        self.assertIn(503, results)
        self.assertIn(200, results)
        self.assertEqual(self.req("/api/chat", {"prompt": "x"})[0], 200)   # slot was released

    def test_slot_released_after_provider_failure(self):
        import mie.server as srv
        original = srv.run_chat
        async def boom(*a, **k):
            raise RuntimeError("x")
        srv.run_chat = boom
        self.addCleanup(lambda: setattr(srv, "run_chat", original))
        self.start(security=Security(max_concurrent=1, chat_per_min=600))
        with self.assertLogs("mie.server", level="ERROR"):
            self.assertEqual(self.req("/api/chat", {"prompt": "x"})[0], 500)
        srv.run_chat = original
        self.assertEqual(self.req("/api/chat", {"prompt": "x"})[0], 200)

    def test_slow_client_connection_is_dropped(self):
        import socket
        from mie.server import Handler
        self.assertLessEqual(Handler.timeout, 60)


if __name__ == "__main__":
    unittest.main()
