"""HTTP server on http.server (stdlib). Single-user; optional bearer token."""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import time
import uuid
from urllib.parse import parse_qs, urlparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from mie.calls import REQUEST_ID
from mie.orchestrator import run_chat
from mie.providers.base import Provider, ProviderError
from mie.schemas import ChatRequest, ValidationError
from mie.telemetry import Telemetry

log = logging.getLogger("mie.server")
INDEX = Path(__file__).parent / "static" / "index.html"
MAX_BODY = 1_000_000


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, addr, providers: dict[str, Provider], token: str = "", telemetry: Telemetry | None = None):
        super().__init__(addr, Handler)
        self.providers = providers
        self.token = token
        self.telemetry = telemetry


class Handler(BaseHTTPRequestHandler):
    server: Server
    server_version = "mie"

    def log_message(self, fmt, *args):  # request line only; never bodies
        log.info("%s %s", self.command, self.path.split("?")[0])

    # -- helpers --------------------------------------------------------
    def _send(self, status: int, body: bytes, ctype: str = "application/json", headers: dict | None = None) -> None:
        self.send_response(status)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        if ctype.startswith("text/html"):
            self.send_header("Content-Security-Policy", "default-src 'self' 'unsafe-inline'")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, obj, headers: dict | None = None) -> None:
        self._send(status, json.dumps(obj).encode(), headers=headers)

    def _error(self, status: int, detail: str) -> None:
        self._json(status, {"detail": detail})

    def _authorized(self) -> bool:
        if not self.server.token:
            return True  # no token configured: intended for localhost only
        supplied = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
        return hmac.compare_digest(supplied.encode(), self.server.token.encode())

    # -- routes ---------------------------------------------------------
    def do_GET(self) -> None:
        url = urlparse(self.path)
        path, query = url.path.rstrip("/") or "/", parse_qs(url.query)
        num = lambda k, d, lo, hi: max(lo, min(hi, int(query.get(k, [d])[0]))) if query.get(k, [str(d)])[0].lstrip("-").isdigit() else d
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
        tel = self.server.telemetry
        if path in ("/api/metrics", "/api/runs") or path.startswith("/api/runs/"):
            if tel is None:
                return self._error(503, "persistence is disabled")
            if path == "/api/metrics":
                m = tel.metrics(num("hours", 24, 1, 24 * 365))
                if query.get("format", [""])[0] == "prometheus":
                    return self._send(200, tel.prometheus(m).encode(), "text/plain; version=0.0.4; charset=utf-8")
                return self._json(200, m)
            if path == "/api/runs":
                return self._json(200, tel.store.runs(num("limit", 20, 1, 200), num("offset", 0, 0, 10**9)))
            rid = path.rsplit("/", 1)[1]
            row = tel.store.run(int(rid)) if rid.isdigit() else None
            return self._json(200, row) if row else self._error(404, "run not found")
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
        path = self.path.split("?")[0].rstrip("/")
        if path not in ("/api/chat", "/api/purge"):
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
        if path == "/api/purge":
            return self._purge(self.rfile.read(length))
        try:
            req = ChatRequest.from_json(json.loads(self.rfile.read(length)))
        except (ValueError, UnicodeDecodeError) as e:  # JSONDecodeError and ValidationError are ValueErrors
            return self._error(422, str(e) if isinstance(e, ValidationError) else "invalid JSON")
        if not self.server.providers:
            return self._error(503, "no providers configured - see .env.example")
        rid = uuid.uuid4().hex[:12]
        REQUEST_ID.set(rid)
        start = time.monotonic()
        resp = asyncio.run(run_chat(req, self.server.providers))
        ms = int((time.monotonic() - start) * 1000)
        if self.server.telemetry:
            try:
                self.server.telemetry.record_run(req, resp, rid, ms)
            except Exception:  # persistence problems must never fail the user's request
                log.exception("could not record run")
        log.info("chat rid=%s mode=%s calls=%d ms=%d answered=%s", rid, resp.mode, resp.calls, ms, resp.answer is not None)
        self._json(200, {**resp.to_dict(), "request_id": rid}, headers={"X-Request-Id": rid})

    def _purge(self, raw: bytes) -> None:
        tel = self.server.telemetry
        if tel is None:
            return self._error(503, "persistence is disabled")
        try:
            body = json.loads(raw)
            days = body.get("older_than_days")
            if body.get("all") is True:
                cutoff = None
            elif isinstance(days, (int, float)) and not isinstance(days, bool) and days >= 0:
                cutoff = time.time() - days * 86400
            else:
                raise ValueError
        except (ValueError, AttributeError):
            return self._error(422, "send {\"all\": true} or {\"older_than_days\": N}")
        self._json(200, {"deleted": tel.store.purge(cutoff)})
