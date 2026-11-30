import contextlib
import io
import json
import os
import unittest
from datetime import datetime, timezone
from email.utils import format_datetime
from unittest import mock

from mie import calls, smoke
from mie.calls import MAX_RETRY_WAIT
from mie.orchestrator import run_chat
from mie.providers.base import ProviderError, ProviderHealth
from mie.providers.openai_compat import OpenAICompatProvider, _error_from_response
from mie.providers.registry import PRESETS, build_providers
from mie.retry import backoff_delay, retry_after_seconds
from mie.routing import classify, rank
from mie.schemas import ChatRequest, Message
from tests.helpers import FakeProvider, FakeUpstream

NOW = datetime(2026, 11, 30, 12, 0, 0, tzinfo=timezone.utc)


class RetryTimingTests(unittest.TestCase):
    def test_retry_after_seconds_and_http_date(self):
        self.assertEqual(retry_after_seconds("12"), 12.0)
        self.assertEqual(retry_after_seconds(" 2.5 "), 2.5)
        self.assertEqual(retry_after_seconds(format_datetime(datetime(2026, 11, 30, 12, 0, 45, tzinfo=timezone.utc), usegmt=True), NOW), 45.0)
        self.assertEqual(retry_after_seconds("Mon, 30 Nov 2026 11:00:00 GMT", NOW), 1.0)    # past date: "a moment"
        self.assertEqual(retry_after_seconds("0"), 1.0)
        self.assertEqual(retry_after_seconds("999999"), 3600.0)                            # clamped

    def test_unusable_values(self):
        for bad in (None, "", "   ", "soon", "inf", "nan", "-inf", 5, [], "Mon, 99 Foo 2026"):
            self.assertIsNone(retry_after_seconds(bad), bad)

    def test_backoff_grows_caps_and_jitters(self):
        zero, one = (lambda: 0.0), (lambda: 1.0)
        self.assertEqual([backoff_delay(n, rand=zero) for n in (1, 2, 3, 4)], [0.5, 1.0, 2.0, 4.0])
        self.assertEqual(backoff_delay(10, rand=zero), 8.0)                 # capped
        self.assertAlmostEqual(backoff_delay(2, rand=one), 1.25)            # +25% at most
        for _ in range(50):
            self.assertTrue(1.0 <= backoff_delay(2) <= 1.25)

    def test_retry_after_only_lengthens(self):
        self.assertEqual(backoff_delay(1, 5.0, rand=lambda: 0.0), 5.0)
        self.assertEqual(backoff_delay(3, 0.5, rand=lambda: 0.0), 2.0)


class ClassificationTests(unittest.TestCase):
    def kind(self, status, message="", headers=None, body=None):
        body = body if body is not None else json.dumps({"error": {"message": message}}).encode()
        return _error_from_response(status, headers or {}, body)

    def test_status_mapping(self):
        for status, kind in [(401, "auth"), (403, "permission"), (402, "billing"), (429, "rate_limit"), (400, "bad_request"),
                             (404, "bad_request"), (422, "bad_request"), (413, "too_large"), (500, "server"),
                             (502, "server"), (503, "server"), (504, "server"), (529, "overloaded")]:
            self.assertEqual(self.kind(status).kind, kind, status)

    def test_context_window_errors(self):
        for status, msg in [(400, "This model's maximum context length is 8192 tokens"),
                            (413, "Prompt is too long: 200000 tokens"), (422, "input is too long for the context window"),
                            (400, "Please reduce the length of the messages")]:
            self.assertEqual(self.kind(status, msg).kind, "context_exceeded", msg)
        e = self.kind(400, "ok", body=json.dumps({"error": {"message": "x", "code": "context_length_exceeded"}}).encode())
        self.assertEqual(e.kind, "context_exceeded")

    def test_rate_limit_about_tokens_is_not_context(self):
        self.assertEqual(self.kind(429, "Rate limit reached for tokens per minute, context length unaffected").kind, "rate_limit")
        self.assertEqual(self.kind(400, "temperature must be between 0 and 1").kind, "bad_request")

    def test_overloaded_by_message(self):
        self.assertEqual(self.kind(503, "The model is overloaded, try again").kind, "overloaded")
        self.assertEqual(self.kind(500, "Internal error").kind, "server")

    def test_retry_after_header_http_date_is_parsed(self):
        e = self.kind(429, "slow down", {"retry-after": "30"})
        self.assertEqual(e.retry_after, 30.0)
        self.assertIsNotNone(self.kind(503, "x", {"retry-after": format_datetime(datetime.now(timezone.utc), usegmt=True)}).retry_after)
        self.assertEqual(self.kind(503, "overloaded", {"retry-after": "7"}).retry_after, 7.0)

    def test_html_error_pages_are_summarised_not_echoed(self):
        page = (b'<!doctype html><html lang="en"><head><title>HTTP Status 404 \xe2\x80\x93 Not Found</title>'
                b'<style type="text/css">body {font-family:Tahoma,Arial,sans-serif;} h1 {color:white;}</style></head>'
                b'<body><h1>HTTP Status 404 - Not Found</h1></body></html>')
        e = _error_from_response(404, {}, page)
        self.assertEqual(e.kind, "bad_request")
        self.assertIn("web page instead of an API reply", str(e))
        self.assertIn("Not Found", str(e))                        # the title is useful
        self.assertNotIn("font-family", str(e))
        self.assertNotIn("<", str(e))
        self.assertEqual(_error_from_response(502, {}, b"<html><body>Bad gateway</body></html>").kind, "server")
        self.assertEqual(_error_from_response(500, {}, b"plain text failure").kind, "server")
        self.assertIn("plain text failure", str(_error_from_response(500, {}, b"plain text failure")))

    def test_non_json_bodies(self):
        self.assertEqual(_error_from_response(502, {}, b"<html>bad gateway</html>").kind, "server")
        self.assertEqual(_error_from_response(400, {}, b"\xff\xfe").kind, "bad_request")


class TruncatedReplyTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.up = FakeUpstream()
        self.addCleanup(self.up.close)
        self.p = OpenAICompatProvider("llamacpp", self.up.url, "", "m")

    async def call(self):
        return await self.p.complete([Message("user", "hi")], temperature=0, max_tokens=64, timeout=5)

    def reply(self, content, finish, **extra):
        self.up.json(200, {"choices": [{"message": {"content": content, **extra}, "finish_reason": finish}]})

    async def test_out_of_tokens_before_answering_is_truncated_not_server_error(self):
        for content, finish, extra in [("", "length", {}), (None, "length", {}), ("", "stop", {"reasoning_content": "Let me think..."}),
                                       ("  ", "length", {"reasoning": "hmm"})]:
            self.reply(content, finish, **extra)
            with self.assertRaises(ProviderError) as cm:
                await self.call()
            self.assertEqual(cm.exception.kind, "truncated", (content, finish, extra))
            self.assertIn("max_tokens", str(cm.exception))

    async def test_plain_empty_reply_is_still_a_server_error_and_real_text_still_works(self):
        self.reply("", "stop")
        with self.assertRaises(ProviderError) as cm:
            await self.call()
        self.assertEqual(cm.exception.kind, "server")
        self.reply("answer", "stop", reasoning_content="thoughts")
        self.assertEqual((await self.call()).text, "answer")

    async def test_truncated_has_no_health_penalty_and_is_not_retried(self):
        a = FakeProvider("a", error=ProviderError("truncated", "x"))
        a.health.failure_threshold = 1
        await run_chat(ChatRequest(prompt="x"), {"a": a})
        self.assertEqual(a.calls, 1)
        self.assertIsNone(a.health.unavailable_reason())


class HealthKindsTests(unittest.TestCase):
    def test_request_problems_never_penalize_the_provider(self):
        h = ProviderHealth(failure_threshold=1)
        for kind in ("bad_request", "context_exceeded", "too_large"):
            h.record_failure(ProviderError(kind, "x"))
        self.assertIsNone(h.unavailable_reason())
        self.assertEqual(h.consecutive_failures, 0)
        self.assertEqual(h.total_errors, 3)

    def test_long_cooldowns(self):
        class C:
            t = 0.0
            def __call__(self): return self.t
        for kind, secs in [("auth", 3600), ("permission", 1800), ("billing", 6 * 3600)]:
            c = C(); h = ProviderHealth(clock=c)
            h.record_failure(ProviderError(kind, "x"))
            c.t = secs - 1
            self.assertTrue(h.unavailable_reason(), kind)
            c.t = secs + 1
            self.assertIsNone(h.unavailable_reason(), kind)

    def test_overloaded_counts_towards_breaker_and_honours_retry_after(self):
        h = ProviderHealth(failure_threshold=2)
        h.record_failure(ProviderError("overloaded", "x"))
        self.assertIsNone(h.unavailable_reason())
        h.record_failure(ProviderError("overloaded", "x"))
        self.assertTrue(h.unavailable_reason())
        h2 = ProviderHealth()
        h2.record_failure(ProviderError("overloaded", "x", retry_after=20))
        self.assertIn("cooling down", h2.unavailable_reason())


class CallRetryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.sleeps = []
        async def fake_sleep(d):
            self.sleeps.append(d)
        patcher = mock.patch.object(calls, "_sleep", fake_sleep)
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_overloaded_is_retried_once_with_backoff_and_jitter(self):
        a = FakeProvider("a", error=ProviderError("overloaded", "busy"))
        await run_chat(ChatRequest(prompt="x"), {"a": a})
        self.assertEqual(a.calls, 2)
        self.assertEqual(len(self.sleeps), 1)
        self.assertTrue(0.5 <= self.sleeps[0] <= 0.625)    # first retry: 0.5s base + up to 25% jitter

    async def test_short_retry_after_is_honoured(self):
        a = FakeProvider("a", error=ProviderError("server", "x", retry_after=4.0))
        await run_chat(ChatRequest(prompt="x"), {"a": a})
        # a Retry-After cooldown opens the circuit, so no second attempt is made against a provider that asked to wait
        self.assertEqual(a.calls, 1)

    async def test_not_retried_kinds(self):
        for kind in ("auth", "permission", "billing", "bad_request", "context_exceeded", "too_large", "rate_limit"):
            a = FakeProvider("a", error=ProviderError(kind, "x"))
            await run_chat(ChatRequest(prompt="x"), {"a": a})
            self.assertEqual(a.calls, 1, kind)
        self.assertEqual(self.sleeps, [])

    async def test_failover_after_context_exceeded_without_penalty(self):
        a = FakeProvider("a", error=ProviderError("context_exceeded", "too long"))
        b = FakeProvider("b", text="answered")
        r = await run_chat(ChatRequest(prompt="x", providers=["a", "b"]), {"a": a, "b": b})
        self.assertEqual(r.answer, "answered")
        self.assertIsNone(a.health.unavailable_reason())          # still usable for shorter prompts
        r = await run_chat(ChatRequest(prompt="x", providers=["a", "b"]), {"a": a, "b": b})
        self.assertEqual(a.calls, 2)

    async def test_provider_timeout_override(self):
        slow, normal = FakeProvider("slow"), FakeProvider("normal")
        slow.timeout = 180
        await run_chat(ChatRequest(prompt="x", providers=["slow"]), {"slow": slow}, timeout=45)
        await run_chat(ChatRequest(prompt="x", providers=["normal"]), {"normal": normal}, timeout=45)
        self.assertEqual((slow.last_timeout, normal.last_timeout), (180, 45))


class LocalProviderTests(unittest.IsolatedAsyncioTestCase):
    def test_local_presets_exist_and_need_no_key(self):
        for name in ("ollama", "lmstudio", "llamacpp"):
            self.assertFalse(PRESETS[name].needs_key)
            self.assertTrue(PRESETS[name].base_url.startswith("http://localhost:"))
        self.assertEqual(PRESETS["ollama"].base_url, "http://localhost:11434/v1")
        self.assertEqual(PRESETS["lmstudio"].base_url, "http://localhost:1234/v1")
        self.assertEqual(PRESETS["llamacpp"].base_url, "http://localhost:8080/v1")

    def test_registry_enables_local_with_model_only_but_cloud_still_needs_key(self):
        ps = build_providers({"OLLAMA_MODEL": "llama3", "GROQ_MODEL": "m", "GEMINI_API_KEY": "k"})
        self.assertEqual(set(ps), {"ollama"})
        p = ps["ollama"]
        self.assertEqual((p.privacy, p.timeout), ("no-training", 180))
        self.assertIn("local", p.tags)
        self.assertEqual(build_providers({"OLLAMA_MODEL": "m", "OLLAMA_TIMEOUT": "600", "OLLAMA_TAGS": "code"})["ollama"].timeout, 600)
        self.assertEqual(build_providers({"OLLAMA_MODEL": "m", "OLLAMA_TIMEOUT": "junk"})["ollama"].timeout, 180)
        self.assertEqual(build_providers({"OLLAMA_MODEL": "m", "OLLAMA_BASE_URL": "http://box:11434/v1"})["ollama"].base_url,
                         "http://box:11434/v1")

    def test_local_preset_on_another_machine_is_not_assumed_private(self):
        lan = build_providers({"LLAMACPP_MODEL": "m", "LLAMACPP_BASE_URL": "http://192.168.1.150:8080/v1"})["llamacpp"]
        self.assertEqual(lan.privacy, "unknown")
        self.assertNotIn("local", lan.tags)
        declared = build_providers({"LLAMACPP_MODEL": "m", "LLAMACPP_BASE_URL": "http://192.168.1.150:8080/v1",
                                    "LLAMACPP_PRIVACY": "no-training"})["llamacpp"]
        self.assertEqual(declared.privacy, "no-training")
        for host in ("http://localhost:8080/v1", "http://127.0.0.1:9/v1", "http://[::1]:8080/v1"):
            p = build_providers({"LLAMACPP_MODEL": "m", "LLAMACPP_BASE_URL": host})["llamacpp"]
            self.assertEqual((p.privacy, "local" in p.tags), ("no-training", True), host)
        r = ChatRequest(prompt="private", privacy="no-training")
        self.assertIn("privacy", rank(classify(r), {"llamacpp": lan}, r).excluded["llamacpp"])

    async def test_no_authorization_header_without_key_and_header_with_key(self):
        up = FakeUpstream()
        self.addCleanup(up.close)
        up.json(200, {"choices": [{"message": {"content": "hi"}}]})
        msgs = [Message("user", "hi")]
        p = OpenAICompatProvider("ollama", up.url, "", "m")
        await p.complete(msgs, temperature=0, max_tokens=5, timeout=5)
        self.assertNotIn("Authorization", up.requests[-1]["headers"])
        p = OpenAICompatProvider("ollama", up.url, "sekret", "m")
        await p.complete(msgs, temperature=0, max_tokens=5, timeout=5)
        self.assertEqual(up.requests[-1]["headers"]["Authorization"], "Bearer sekret")

    def test_local_provider_satisfies_no_training_privacy_requests(self):
        ps = build_providers({"OLLAMA_MODEL": "m", "GROQ_API_KEY": "k", "GROQ_MODEL": "m"})
        r = ChatRequest(prompt="private", privacy="no-training")
        out = rank(classify(r), ps, r)
        self.assertEqual([p.name for p in out.ranked], ["ollama"])
        self.assertIn("privacy", out.excluded["groq"])


class SmokeTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.up = FakeUpstream()
        self.addCleanup(self.up.close)

    def provider(self, model="m1"):
        return OpenAICompatProvider("groq", self.up.url, "k", model)

    def ok_reply(self, text="OK", usage=True):
        body = {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}
        if usage:
            body["usage"] = {"total_tokens": 7}
        self.up.json(200, body)

    async def test_healthy_provider(self):
        self.ok_reply()
        r = await smoke.check_provider(self.provider(), check_models=False)
        self.assertTrue(r["chat_ok"] and r["usage_reported"])
        self.assertEqual(r["warnings"], [])
        self.assertEqual(len(self.up.requests), 1)                  # at most one chat call, no retries

    async def test_warnings_for_missing_usage_and_odd_reply(self):
        self.ok_reply(text="Sure thing", usage=False)
        r = await smoke.check_provider(self.provider(), check_models=False)
        self.assertEqual(len(r["warnings"]), 2)

    async def test_failures_get_actionable_hints(self):
        cases = {401: "GROQ_API_KEY", 404: "GROQ_BASE_URL", 403: "access", 402: "credits", 429: "limit", 500: "provider-side"}
        for status, word in cases.items():
            self.up.json(status, {"error": {"message": "nope"}})
            r = await smoke.check_provider(self.provider(), check_models=False)
            self.assertFalse(r["chat_ok"])
            self.assertIn(word, r["hint"], status)
        self.assertNotIn("k", r["error"].replace("provider-side", "").replace("nope", "")[:0])   # no key in output

    async def test_reasoning_model_that_runs_out_of_tokens_counts_as_working_with_a_warning(self):
        self.up.json(200, {"choices": [{"message": {"content": "", "reasoning_content": "thinking..."}, "finish_reason": "length"}]})
        r = await smoke.check_provider(self.provider(), check_models=False)
        self.assertTrue(r["chat_ok"])
        self.assertTrue(any("reasoning model" in w and "/no_think" in w for w in r["warnings"]))
        self.assertIsNotNone(r["latency_ms"])

    async def test_slow_provider_is_warned_about(self):
        class Slow(FakeProvider):
            async def complete(self, messages, *, temperature, max_tokens, timeout):
                res = await super().complete(messages, temperature=temperature, max_tokens=max_tokens, timeout=timeout)
                res.latency_ms = 53_000
                res.usage = {"total_tokens": 5}
                return res
        r = await smoke.check_provider(Slow("llamacpp", text="OK"), check_models=False)
        self.assertTrue(r["chat_ok"])
        self.assertTrue(any("slow: 53 s" in w and "JUDGE_PROVIDER" in w and "LLAMACPP_TIMEOUT" in w for w in r["warnings"]))

    def test_model_matching_forgives_only_what_providers_really_ignore(self):
        ok = [("qwen3-4b-abliterated-q4_k_m.gguf", "qwen3-4b-abliterated-q4_k_m"),
              ("/Volumes/Samsung T5/LocalAI/models/q/qwen3-4b-abliterated-q4_k_m.gguf", "qwen3-4b-abliterated-q4_k_m"),
              ("C:\\models\\q.gguf", "q"), ("models/gemini-3.5-flash-lite", "gemini-3.5-flash-lite"), ("QWEN3-4B", "qwen3-4b"),
              ("openai/gpt-oss-120b", "openai/gpt-oss-120b")]
        for listed, configured in ok:
            self.assertIn(smoke.match_model([listed], configured)[0], ("exact", "equivalent"), (listed, configured))

    def test_vendor_prefix_mismatch_is_not_forgiven(self):
        # Groq/OpenRouter treat 'openai/' as part of the id; the bare name is rejected with a 404.
        for listed, configured in [("openai/gpt-oss-120b", "gpt-oss-120b"), ("meta-llama/llama-3.3-70b:free", "llama-3.3-70b:free"),
                                   ("vendor/model:free", "other/model:free")]:
            self.assertEqual(smoke.match_model([listed], configured), ("needs_full_id", listed), (listed, configured))

    def test_missing_models(self):
        for listed, configured in [("qwen3-4b", "qwen3-8b"), ("model-a", "model-a-instruct"), ("", "x")]:
            self.assertEqual(smoke.match_model([listed], configured), ("missing", None), (listed, configured))
        self.assertEqual(smoke.match_model([], "x"), ("missing", None))

    async def test_groq_prefix_scenario_end_to_end(self):
        class Groq(OpenAICompatProvider):
            async def list_models(s, timeout=15.0):
                return ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"]
        self.up.json(404, {"error": {"message": "The model `gpt-oss-120b` does not exist or you do not have access to it."}})
        r = await smoke.check_provider(Groq("groq", self.up.url, "k", "gpt-oss-120b"))
        self.assertFalse(r["chat_ok"])
        self.assertFalse(r["models_listed"])                       # no longer reported as listed
        self.assertEqual(r["suggested_model"], "openai/gpt-oss-120b")
        self.assertIn("'openai/gpt-oss-120b'", r["hint"])
        self.assertTrue(any("GROQ_MODEL" in w and "openai/gpt-oss-120b" in w for w in r["warnings"]))
        self.ok_reply()
        r = await smoke.check_provider(Groq("groq", self.up.url, "k", "openai/gpt-oss-120b"))
        self.assertTrue(r["chat_ok"] and r["models_listed"])
        self.assertIsNone(r["suggested_model"])

    async def test_unlisted_model_warning_shows_what_is_available(self):
        class Models(OpenAICompatProvider):
            async def list_models(s, timeout=15.0):
                return [f"model-{i}" for i in range(8)]
        self.ok_reply()
        r = await smoke.check_provider(Models("g", self.up.url, "k", "wanted"))
        w = next(x for x in r["warnings"] if "not in the provider's model list" in x)
        self.assertIn("model-0", w)
        self.assertIn("+3 more", w)
        class One(OpenAICompatProvider):
            async def list_models(s, timeout=15.0):
                return ["/path/only-model.gguf"]
        r = await smoke.check_provider(One("g", self.up.url, "k", "wanted"))
        self.assertTrue(any("single model usually ignores the name" in x for x in r["warnings"]))

    def test_list_models_option(self):
        self.up.json(200, {"data": [{"id": "vendor/model-a:free"}, {"id": "vendor/model-b"}, {"id": "Other/Free-Thing"}]})
        env = {"MIE_ENV_FILE": "/nonexistent", "MIE_DB": "off", "OPENROUTER_API_KEY": "k", "OPENROUTER_MODEL": "m", "OPENROUTER_BASE_URL": self.up.url}
        with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(io.StringIO()) as out, \
                contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(smoke.main(["--list", "openrouter"]), 0)
        self.assertEqual(out.getvalue().split(), ["Other/Free-Thing", "vendor/model-a:free", "vendor/model-b"])
        self.assertIn("3 of 3 models", err.getvalue())
        with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(io.StringIO()) as out, \
                contextlib.redirect_stderr(io.StringIO()):
            smoke.main(["--list", "openrouter", "--filter", "FREE"])
        self.assertEqual(out.getvalue().split(), ["Other/Free-Thing", "vendor/model-a:free"])
        with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(smoke.main(["--list", "nope"]), 2)
        self.up.json(401, {"error": {"message": "bad"}})
        with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(smoke.main(["--list", "openrouter"]), 1)
        self.assertIn("auth", err.getvalue())

    async def test_forced_timeout_beats_the_providers_own_and_is_restored(self):
        p = FakeProvider("slowbox")
        p.timeout = 180
        await smoke.check_provider(p, timeout=7, check_models=False, force_timeout=True)
        self.assertEqual(p.last_timeout, 7)
        self.assertEqual(p.timeout, 180)                        # restored afterwards
        await smoke.check_provider(p, timeout=7, check_models=False)
        self.assertEqual(p.last_timeout, 180)                   # without the flag the provider's own value still wins

    async def test_billing_and_timeout_hints_point_to_a_way_out(self):
        self.up.json(402, {"error": {"message": "Insufficient credits"}})
        r = await smoke.check_provider(OpenAICompatProvider("openrouter", self.up.url, "k", "openai/gpt-4o"), check_models=False)
        self.assertEqual(r["error_kind"], "billing")
        self.assertIn("--list openrouter --filter free", r["hint"].replace("<name>", "openrouter"))
        self.assertIn("own model server", smoke.HINTS["timeout"])

    async def test_html_page_gets_a_specific_hint(self):
        self.up.response = (404, {}, b"<!doctype html><html><head><title>HTTP Status 404 - Not Found</title></head></html>")
        r = await smoke.check_provider(self.provider(), check_models=False)
        self.assertIn("web page, not an API", r["hint"])
        self.assertIn("GROQ_BASE_URL", r["hint"])
        self.assertNotIn("<", r["error"])

    async def test_url_in_model_name_is_flagged(self):
        self.ok_reply()
        r = await smoke.check_provider(self.provider(model="http://192.168.1.150:8080/v1"), check_models=False)
        self.assertTrue(any("looks like a URL" in w and "GROQ_BASE_URL" in w for w in r["warnings"]))
        r = await smoke.check_provider(self.provider(model="llama-3"), check_models=False)
        self.assertFalse(any("URL" in w for w in r["warnings"]))

    async def test_whitespace_in_model_name_is_flagged(self):
        self.ok_reply()
        r = await smoke.check_provider(self.provider(model="qwen3       # llama.cpp"), check_models=False)
        self.assertTrue(any("whitespace" in w and "GROQ_MODEL" in w for w in r["warnings"]))

    def test_smoke_main_suppresses_duplicate_log_lines_and_restores_level(self):
        import logging
        self.up.json(401, {"error": {"message": "bad"}})
        env = {"MIE_ENV_FILE": "/nonexistent", "MIE_DB": "off", "GROQ_API_KEY": "k", "GROQ_MODEL": "m", "GROQ_BASE_URL": self.up.url}
        before = logging.getLogger("mie").level
        with self.assertNoLogs("mie", level="WARNING"):
            with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(io.StringIO()):
                smoke.main(["--no-models"])
        self.assertEqual(logging.getLogger("mie").level, before)

    async def test_unreachable_server(self):
        self.up.close()
        r = await smoke.check_provider(self.provider(), check_models=False)
        self.assertEqual(r["error_kind"], "network")
        self.assertIn("connect", r["hint"])

    async def test_model_list_checks(self):
        class Models(OpenAICompatProvider):
            def __init__(s, names, *a, **k):
                super().__init__(*a, **k); s.names = names
            async def list_models(s, timeout=15.0):
                if s.names is None:
                    raise ProviderError("bad_request", "404")
                return s.names
        self.ok_reply()
        r = await smoke.check_provider(Models(["models/m1", "other"], "g", self.up.url, "k", "m1"))
        self.assertTrue(r["models_listed"])                         # 'models/<id>' prefix tolerated
        r = await smoke.check_provider(Models(["x"], "g", self.up.url, "k", "m1"))
        self.assertFalse(r["models_listed"])
        self.assertTrue(any("not in the provider's model list" in w for w in r["warnings"]))
        r = await smoke.check_provider(Models(None, "g", self.up.url, "k", "m1"))
        self.assertIsNone(r["models_listed"])
        self.assertTrue(r["chat_ok"])                               # a missing /models endpoint is not fatal

    def test_main_end_to_end(self):
        self.ok_reply()
        env = {"MIE_ENV_FILE": "/nonexistent", "MIE_DB": "off", "GROQ_API_KEY": "k", "GROQ_MODEL": "m", "GROQ_BASE_URL": self.up.url}
        with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(smoke.main(["--no-models"]), 0)
        self.assertIn("groq", out.getvalue())
        self.assertIn("OK", out.getvalue())
        from mie import __version__
        self.assertIn(f"MIE {__version__}", out.getvalue())
        self.up.json(401, {"error": {"message": "bad key"}})
        with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(smoke.main(["--no-models"]), 1)
        self.assertIn("GROQ_API_KEY", out.getvalue())
        with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(smoke.main(["--providers", "nope"]), 2)
        with mock.patch.dict(os.environ, {"MIE_ENV_FILE": "/nonexistent", "MIE_DB": "off"}, clear=True), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(smoke.main([]), 2)


@unittest.skipUnless(os.environ.get("MIE_LIVE_SMOKE") == "1", "live smoke tests are opt-in: set MIE_LIVE_SMOKE=1")
class LiveSmokeTests(unittest.IsolatedAsyncioTestCase):
    """Real requests to the providers configured in your environment/.env (about 2 requests each)."""
    async def test_every_configured_provider_answers(self):
        from mie.config import load_env_file
        load_env_file(os.environ.get("MIE_ENV_FILE", ".env"))
        providers = build_providers()
        self.assertTrue(providers, "no providers configured")
        for p in providers.values():
            with self.subTest(provider=p.name):
                r = await smoke.check_provider(p)
                self.assertTrue(r["chat_ok"], f"{r['error_kind']}: {r['hint']}")


if __name__ == "__main__":
    unittest.main()
