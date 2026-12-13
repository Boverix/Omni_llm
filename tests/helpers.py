import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from mie.providers.base import Provider, ProviderError, ProviderHealth
from mie.schemas import ProviderResult


class FakeProvider(Provider):
    """Deterministic in-process provider for orchestrator/API tests."""
    def __init__(self, name, *, text="ok", error: ProviderError | None = None, delay=0.0,
                 tags=(), privacy="unknown", context_tokens=None, tokens=None):
        self.name, self.model, self.privacy = name, f"{name}-model", privacy
        self.tags, self.context_tokens, self.last_messages = frozenset(tags), context_tokens, None
        self.history = []
        self.tokens = tokens
        self.last_timeout = None
        self.health = ProviderHealth()
        self.text, self.error, self.delay, self.calls = text, error, delay, 0

    supports_stream = True

    async def complete(self, messages, *, temperature, max_tokens, timeout, on_delta=None, cancel=None):
        self.calls += 1
        self.last_timeout = timeout
        self.last_messages = messages
        self.history.append(messages)
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        text = self.text(messages) if callable(self.text) else self.text
        if on_delta is not None:        # deliver the text in small pieces, as a streaming provider would
            for i in range(0, len(text), 4):
                if cancel is not None and cancel.is_set():
                    raise ProviderError("cancelled", "cancelled by the client")
                on_delta(text[i:i + 4])
        return ProviderResult(self.name, self.model, True, text=text, latency_ms=1,
                              usage={"total_tokens": self.tokens} if self.tokens is not None else {})

    async def list_models(self, timeout=15.0):
        return [self.model]


class FakeUpstream:
    """A real local HTTP server impersonating an OpenAI-compatible provider.

    Set `.response = (status, headers, body_bytes)`; requests are recorded in `.requests`.
    """
    def __init__(self):
        self.requests: list[dict] = []
        self.response = (200, {}, b"{}")
        outer = self

        class H(BaseHTTPRequestHandler):
            def _handle(self):
                n = int(self.headers.get("Content-Length") or 0)
                outer.requests.append({"path": self.path, "headers": dict(self.headers),
                                       "body": self.rfile.read(n)})
                status, headers, body = outer.response
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            do_GET = do_POST = _handle
            def log_message(self, *a): pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"
        threading.Thread(target=lambda: self.httpd.serve_forever(0.01), daemon=True).start()

    def json(self, status, obj, headers=None):
        self.response = (status, headers or {}, json.dumps(obj).encode())

    def close(self):
        self.httpd.shutdown(); self.httpd.server_close()
