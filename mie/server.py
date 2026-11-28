"""HTTP server on http.server (stdlib). Single-user; optional bearer token."""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from mie.orchestrator import run_chat
from mie.providers.base import Provider, ProviderError
from mie.schemas import ChatRequest, ValidationError

log = logging.getLogger("mie.server")
INDEX = Path(__file__).parent / "static" / "index.html"
MAX_BODY = 1_000_000


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, addr, providers: dict[str, Provider], token: str = ""):
        super().__init__(addr, Handler)
        self.providers = providers
        self.token = token


class Handler(BaseHTTPRequestHandler):
    server: Server
    server_version = "mie"

    def log_message(self, fmt, *args):  # request line only; never bodies
        log.info("%s %s", self.command, self.path.split("?")[0])

    # -- helpers --------------------------------------------------------
    def _send(self, status: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        if ctype.startswith("text/html"):
            self.send_header("Content-Security-Policy", "default-src 'self' 'unsafe-inline'")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, obj) -> None:
        self._send(status, json.dumps(obj).encode())

    def _error(self, status: int, detail: str) -> None:
        self._json(status, {"detail": detail})

    def _authorized(self) -> bool:
        if not self.server.token:
            return True  # no token configured: intended for localhost only
        supplied = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
        return hmac.compare_digest(supplied.encode(), self.server.token.encode())

    # -- routes ---------------------------------------------------------
    def do_GET(self) -> None:
        path = self.path.split("?")[0].rstrip("/") or "/"
        if path == "/":
            return self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/health":
            return self._json(200, {"status": "ok", "providers": len(self.server.providers)})
        if not path.startswith("/api/"):
            return self._error(404, "not found")
        if not self._authorized():
            return self._error(401, "invalid or missing token")
        if path == "/api/providers":
            return self._json(200, [
                {"name": p.name, "model": p.model, "privacy": p.privacy, **p.health.snapshot()}
                for p in self.server.providers.values()
            ])
        parts = path.split("/")  # ['', 'api', 'providers', name, 'models']
        if len(parts) == 5 and parts[2] == "providers" and parts[4] == "models":
            p = self.server.providers.get(parts[3])
            if p is None:
                return self._error(404, "provider not configured")
            try:
                models = asyncio.run(p.list_models())
            except ProviderError as e:
                return self._error(502, f"{e.kind}: {e}")
            return self._json(200, {"provider": p.name, "models": models})
        self._error(404, "not found")

    def do_POST(self) -> None:
        if self.path.split("?")[0].rstrip("/") != "/api/chat":
            return self._error(404, "not found")
        if not self._authorized():
            return self._error(401, "invalid or missing token")
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return self._error(411, "Content-Length required")
        if not 0 < length <= MAX_BODY:
            self.close_connection = True
            remaining = min(length, 4 * MAX_BODY)  # drain a bounded amount so the client can read our 413
            while remaining > 0:
                chunk = self.rfile.read(min(65536, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
            return self._error(413, "body too large or empty")
        try:
            req = ChatRequest.from_json(json.loads(self.rfile.read(length)))
        except (ValueError, UnicodeDecodeError) as e:  # JSONDecodeError and ValidationError are ValueErrors
            return self._error(422, str(e) if isinstance(e, ValidationError) else "invalid JSON")
        if not self.server.providers:
            return self._error(503, "no providers configured - see .env.example")
        resp = asyncio.run(run_chat(req, self.server.providers))
        self._json(200, resp.to_dict())
