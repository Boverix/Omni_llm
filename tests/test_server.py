import json
import threading
import unittest
import urllib.error
import urllib.request

from mie.server import Server
from tests.helpers import FakeProvider


class ServerTests(unittest.TestCase):
    def start(self, providers, token=""):
        srv = Server(("127.0.0.1", 0), providers, token)
        threading.Thread(target=lambda: srv.serve_forever(0.01), daemon=True).start()
        self.addCleanup(lambda: (srv.shutdown(), srv.server_close()))
        self.base = f"http://127.0.0.1:{srv.server_port}"

    def req(self, path, body=None, token=None, raw=None):
        h = {"Content-Type": "application/json"}
        if token:
            h["Authorization"] = f"Bearer {token}"
        data = raw if raw is not None else (None if body is None else json.dumps(body).encode())
        r = urllib.request.Request(self.base + path, data=data, headers=h, method="GET" if data is None else "POST")
        try:
            with urllib.request.urlopen(r, timeout=10) as resp:
                return resp.status, resp.read().decode(), resp.headers
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode(), e.headers

    def setUp(self):
        self.start({"a": FakeProvider("a", text="hi"), "b": FakeProvider("b", text="yo")})

    def test_health_and_index(self):
        self.assertEqual(json.loads(self.req("/api/health")[1]), {"status": "ok", "providers": 2})
        status, body, headers = self.req("/")
        self.assertEqual(status, 200)
        self.assertIn("Multi-LLM", body)
        self.assertIn("Content-Security-Policy", headers)

    def test_providers_list_has_no_keys(self):
        status, body, _ = self.req("/api/providers")
        self.assertEqual(status, 200)
        self.assertNotIn("key", body.lower())

    def test_chat_multi_and_single(self):
        _, body, _ = self.req("/api/chat", {"prompt": "x", "mode": "multi"})
        self.assertEqual({r["text"] for r in json.loads(body)["results"]}, {"hi", "yo"})
        _, body, _ = self.req("/api/chat", {"prompt": "x"})
        self.assertEqual(json.loads(body)["answer"], "hi")

    def test_validation_and_bad_json(self):
        self.assertEqual(self.req("/api/chat", {})[0], 422)
        self.assertEqual(self.req("/api/chat", {"prompt": "x", "temperature": 9})[0], 422)
        self.assertEqual(self.req("/api/chat", raw=b"{not json")[0], 422)
        self.assertEqual(self.req("/api/chat", raw=b"[1]")[0], 422)

    def test_body_too_large(self):
        self.assertEqual(self.req("/api/chat", raw=b"x" * 1_000_001)[0], 413)

    def test_unknown_routes(self):
        self.assertEqual(self.req("/nope")[0], 404)
        self.assertEqual(self.req("/api/nope")[0], 404)
        self.assertEqual(self.req("/api/providers/zzz/models")[0], 404)

    def test_models_endpoint(self):
        self.assertEqual(json.loads(self.req("/api/providers/a/models")[1])["models"], ["a-model"])

    def test_tier_instances_are_addressable_encoded_or_not(self):
        self.start({"groq:strong": FakeProvider("groq:strong")})
        for path in ("/api/providers/groq:strong/models", "/api/providers/groq%3Astrong/models"):
            self.assertEqual(json.loads(self.req(path)[1])["models"], ["groq:strong-model"], path)

    def test_no_providers_503(self):
        self.start({})
        self.assertEqual(self.req("/api/chat", {"prompt": "x"})[0], 503)

    def test_token_auth(self):
        self.start({"a": FakeProvider("a")}, token="s3cret")
        self.assertEqual(self.req("/api/providers")[0], 401)
        self.assertEqual(self.req("/api/providers", token="wrong")[0], 401)
        self.assertEqual(self.req("/api/providers", token="s3cret")[0], 200)
        self.assertEqual(self.req("/api/chat", {"prompt": "x"})[0], 401)
        self.assertEqual(self.req("/api/health")[0], 200)  # health is public; reveals only a count


if __name__ == "__main__":
    unittest.main()
