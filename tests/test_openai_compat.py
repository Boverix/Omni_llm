import json
import unittest

from mie.providers.base import ProviderError
from mie.providers.openai_compat import OpenAICompatProvider
from mie.schemas import Message
from tests.helpers import FakeUpstream

MSGS = [Message("user", "hi")]


class AdapterTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.up = FakeUpstream()
        self.addCleanup(self.up.close)
        self.p = OpenAICompatProvider("x", self.up.url, "secret-key", "m1")

    async def call(self, timeout=5):
        return await self.p.complete(MSGS, temperature=0.5, max_tokens=10, timeout=timeout)

    async def test_success_normalizes_and_sends_auth(self):
        self.up.json(200, {"choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}})
        r = await self.call()
        self.assertTrue(r.ok)
        self.assertEqual((r.text, r.usage["total_tokens"], r.finish_reason), ("hello", 3, "stop"))
        req = self.up.requests[-1]
        self.assertEqual(req["path"], "/v1/chat/completions")
        self.assertEqual(req["headers"]["Authorization"], "Bearer secret-key")
        self.assertEqual(json.loads(req["body"])["model"], "m1")

    async def test_hostile_usage_and_finish_reason_are_sanitized(self):
        self.up.json(200, {"choices": [{"message": {"content": "hi"}, "finish_reason": "<img src=x onerror=alert(1)>" * 5}],
                           "usage": {"prompt_tokens": "<script>", "completion_tokens": True, "total_tokens": -5}})
        r = await self.call()
        self.assertEqual(r.usage, {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None})
        self.assertLessEqual(len(r.finish_reason), 40)
        self.up.json(200, {"choices": [{"message": {"content": "hi"}, "finish_reason": 7}], "usage": "nope"})
        r = await self.call()
        self.assertEqual((r.usage["total_tokens"], r.finish_reason), (None, None))

    async def test_error_mapping(self):
        for status, kind in [(401, "auth"), (403, "permission"), (402, "billing"), (429, "rate_limit"),
                             (400, "bad_request"), (404, "bad_request"), (413, "too_large"), (500, "server"),
                             (503, "server"), (529, "overloaded")]:
            with self.subTest(status=status):
                self.up.json(status, {"error": {"message": "nope"}})
                with self.assertRaises(ProviderError) as cm:
                    await self.call()
                self.assertEqual(cm.exception.kind, kind)

    async def test_retry_after_header(self):
        self.up.json(429, {}, headers={"Retry-After": "12"})
        with self.assertRaises(ProviderError) as cm:
            await self.call()
        self.assertEqual(cm.exception.retry_after, 12)

    async def test_malformed_or_empty_is_server_error(self):
        for body in [{}, {"choices": []}, {"choices": [{"message": {"content": ""}}]},
                     {"choices": [{"message": {"content": None}}]}]:
            with self.subTest(body=body):
                self.up.json(200, body)
                with self.assertRaises(ProviderError) as cm:
                    await self.call()
                self.assertEqual(cm.exception.kind, "server")

    async def test_non_json_error_body(self):
        self.up.response = (502, {}, b"<html>bad gateway</html>")
        with self.assertRaises(ProviderError) as cm:
            await self.call()
        self.assertEqual(cm.exception.kind, "server")

    async def test_connection_refused_is_network(self):
        self.up.close()
        with self.assertRaises(ProviderError) as cm:
            await self.call()
        self.assertEqual(cm.exception.kind, "network")

    async def test_timeout(self):
        import socket, threading
        s = socket.socket(); s.bind(("127.0.0.1", 0)); s.listen(1)  # accepts but never answers
        self.addCleanup(s.close)
        p = OpenAICompatProvider("x", f"http://127.0.0.1:{s.getsockname()[1]}/v1", "k", "m")
        with self.assertRaises(ProviderError) as cm:
            await p.complete(MSGS, temperature=0, max_tokens=1, timeout=0.5)
        self.assertEqual(cm.exception.kind, "timeout")

    async def test_redirects_are_not_followed(self):
        self.up.response = (302, {"Location": "http://127.0.0.1:1/steal"}, b"")
        with self.assertRaises(ProviderError) as cm:
            await self.call()
        self.assertEqual(cm.exception.kind, "server")

    async def test_key_not_in_errors_or_repr(self):
        self.up.json(401, {"error": {"message": "bad"}})
        with self.assertRaises(ProviderError) as cm:
            await self.call()
        self.assertNotIn("secret-key", str(cm.exception))
        self.assertNotIn("secret-key", repr(self.p))

    async def test_list_models(self):
        self.up.json(200, {"data": [{"id": "b"}, {"id": "a"}]})
        self.assertEqual(await self.p.list_models(), ["a", "b"])


if __name__ == "__main__":
    unittest.main()
