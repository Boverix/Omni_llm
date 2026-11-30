"""HTTP server on http.server (stdlib). Single-user; optional bearer token; hardened request gate."""
from __future__ import annotations

import asyncio
import hmac
import json
import logging
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from mie.calls import REQUEST_ID, list_models_tracked
from mie.orchestrator import run_chat
from mie.providers.base import Provider, ProviderError
from mie.schemas import ChatRequest, ChatResponse, ValidationError
from mie.security import Security
from mie.telemetry import Telemetry

log = logging.getLogger("mie.server")
STATIC_DIR = Path(__file__).parent / "static"
# Whitelist: only these files are ever served, so there is no path to traverse.
STATIC = {"/": ("index.html", "text/html; charset=utf-8"),
          "/static/app.js": ("app.js", "application/javascript; charset=utf-8"),
          "/static/app.css": ("app.css", "text/css; charset=utf-8")}
MAX_BODY = 1_000_000
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; "
       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, addr, providers: dict[str, Provider], token: str = "", telemetry: Telemetry | None = None,
                 security: Security | None = None):
        super().__init__(addr, Handler)
        self.providers, self.token, self.telemetry = providers, token, telemetry
        self.security = security or Security()
        self.security.bind(self.server_port)
        self._conn_slots = threading.BoundedSemaphore(self.security.max_connections)

    # One thread per connection: cap them, so idle or slow clients cannot pin an unbounded number of threads.
    def process_request(self, request, client_address) -> None:
        if not self._conn_slots.acquire(blocking=False):
            try:
                request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nRetry-After: 1\r\nConnection: close\r\n"
                                b"Content-Length: 0\r\n\r\n")
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._conn_slots.release()
            raise

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._conn_slots.release()

    def handle_error(self, request, client_address) -> None:
        """Replace the stdlib behaviour of printing a full traceback to stderr for every bad connection."""
        exc = sys.exc_info()[1]
        log.warning("connection error: %s", type(exc).__name__)


class Handler(BaseHTTPRequestHandler):
    server: Server
    server_version = "mie"
    sys_version = ""
    timeout = 10        # waiting for the request line and headers: short, so idle connections free their thread quickly
    BODY_TIMEOUT = 30   # reading an (up to 1 MB) body may legitimately take longer

    def log_message(self, fmt, *args):  # request line only; never bodies or query strings
        # `command`/`path` do not exist yet when a connection times out before sending a request line
        log.info("%s %s", getattr(self, "command", "-"), getattr(self, "path", "-").split("?")[0])

    # -- helpers --------------------------------------------------------
    def _send(self, status: int, body: bytes, ctype: str = "application/json", headers: dict | None = None) -> None:
        self.send_response(status)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Frame-Options", "DENY")
        if ctype.startswith("text/html"):
            self.send_header("Content-Security-Policy", CSP)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, obj, headers: dict | None = None) -> None:
        self._send(status, json.dumps(obj).encode(), headers=headers)

    def _error(self, status: int, detail: str, headers: dict | None = None, **extra) -> None:
        self._json(status, {"detail": detail, **extra}, headers)

    def _retry(self, status: int, detail: str, wait: float) -> None:
        self._error(status, detail, {"Retry-After": str(max(1, int(wait + 0.999)))})

    def _client(self) -> str:
        return self.server.security.client_key(self.client_address[0], self.headers.get("X-Forwarded-For"))

    def _run(self, fn) -> None:
        try:
            fn()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True
        except Exception as e:  # never leak internals; log the type only (messages can contain user text)
            log.error("unhandled %s in %s", type(e).__name__, self.command)
            try:
                self._error(500, "internal error")
            except Exception:
                self.close_connection = True

    # -- request gate ---------------------------------------------------
    def _gate(self, path: str, *, needs_auth: bool, chat: bool = False) -> bool:
        """Host -> origin -> rate limit -> auth (with lockout). Sends the error response itself."""
        sec = self.server.security
        host = self.headers.get("Host")
        if not sec.host_ok(host):
            self._error(403, "host not allowed")
            return False
        if self.command != "GET" and not sec.origin_ok(self.headers.get("Origin"), host):
            self._error(403, "cross-origin request refused")
            return False
        client = self._client()
        wait = sec.rate.allow(client) if path.startswith("/api/") else 0.0
        if not wait and chat:
            wait = sec.chat_rate.allow(client)
        if wait:
            self._retry(429, "rate limit exceeded", wait)
            return False
        if needs_auth and self.server.token:
            locked = sec.guard.retry_after(client)
            if locked:
                self._retry(429, "too many failed attempts; locked out", locked)
                return False
            supplied = self.headers.get("Authorization", "").removeprefix("Bearer ").strip()
            if not hmac.compare_digest(supplied.encode(), self.server.token.encode()):
                sec.guard.failure(client)
                self._error(401, "invalid or missing token")
                return False
            sec.guard.success(client)
        return True

    # -- routes ---------------------------------------------------------
    def do_GET(self) -> None:
        self._run(self._get)

    def do_POST(self) -> None:
        self._run(self._post)

    def _get(self) -> None:
        url = urlparse(self.path)
        path, query = url.path.rstrip("/") or "/", parse_qs(url.query)

        def num(key: str, default: int, lo: int, hi: int) -> int:
            v = query.get(key, [str(default)])[0]
            return max(lo, min(hi, int(v))) if v.lstrip("-").isdigit() else default

        if path in STATIC:
            if not self._gate(path, needs_auth=False):
                return
            name, ctype = STATIC[path]
            return self._send(200, (STATIC_DIR / name).read_bytes(), ctype)
        if not path.startswith("/api/"):
            return self._error(404, "not found")
        if not self._gate(path, needs_auth=path != "/api/health"):
            return
        if path == "/api/health":
            return self._json(200, {"status": "ok", "providers": len(self.server.providers)})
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
                models = asyncio.run(list_models_tracked(p))
            except ProviderError as e:
                return self._error(502, f"{e.kind}: {e}")
            return self._json(200, {"provider": p.name, "models": models})
        self._error(404, "not found")

    def _post(self) -> None:
        path = self.path.split("?")[0].rstrip("/")
        if path not in ("/api/chat", "/api/purge"):
            return self._error(404, "not found")
        if not self._gate(path, needs_auth=True, chat=path == "/api/chat"):
            return
        raw = self._read_body()
        if raw is None:
            return
        if path == "/api/purge":
            return self._purge(raw)
        self._chat(raw)

    def _read_body(self) -> bytes | None:
        """Read the request body (bounded). Sends the error response itself and returns None when it cannot."""
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._error(411, "Content-Length required")
            return None
        if not 0 < length <= MAX_BODY:
            self.close_connection = True
            remaining = min(length, 4 * MAX_BODY)  # drain a bounded amount so the client can read our 413
            while remaining > 0:
                chunk = self.rfile.read(min(65536, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
            self._error(413, "body too large or empty")
            return None
        self.connection.settimeout(self.BODY_TIMEOUT)
        return self.rfile.read(length)

    def _parse_chat(self, raw: bytes) -> tuple[ChatRequest, list[dict], int] | None:
        """Validate the body and screen it for secrets. Returns (request, findings, masked count) or None after an error reply."""
        try:
            req = ChatRequest.from_json(json.loads(raw))
        except (ValueError, UnicodeDecodeError, RecursionError) as e:  # JSONDecodeError and ValidationError are ValueErrors
            self._error(422, str(e) if isinstance(e, ValidationError) else "invalid JSON")
            return None
        if not self.server.providers:
            self._error(503, "no providers configured - see .env.example")
            return None
        sec = self.server.security
        findings, masked = sec.check_request(req)
        if findings and sec.sensitive_mode == "block":
            self._error(422, "request contains what looks like secrets or card numbers; nothing was sent to any "
                             "provider. Remove them, or resend with \"allow_sensitive\": true if this is intended.",
                        findings=findings)
            return None
        return req, findings, masked

    def _run_chat(self, req: ChatRequest) -> tuple[ChatResponse, str, int] | None:
        """Run the request under the concurrency cap. Returns (response, request id, milliseconds) or None after a 503."""
        sec = self.server.security
        if not sec.slots.acquire(blocking=False):
            self._retry(503, "too many concurrent requests", 1)
            return None
        try:
            rid = uuid.uuid4().hex[:12]
            REQUEST_ID.set(rid)
            start = time.monotonic()
            resp = asyncio.run(run_chat(req, self.server.providers))
            return resp, rid, int((time.monotonic() - start) * 1000)
        finally:
            sec.slots.release()

    def _chat(self, raw: bytes) -> None:
        parsed = self._parse_chat(raw)
        if parsed is None:
            return
        req, findings, masked = parsed
        ran = self._run_chat(req)
        if ran is None:
            return
        resp, rid, ms = ran
        if self.server.telemetry:
            try:
                self.server.telemetry.record_run(req, resp, rid, ms)
            except Exception:  # persistence problems must never fail the user's request
                log.error("could not record run")
        log.info("chat rid=%s mode=%s calls=%d ms=%d answered=%s masked=%d", rid, resp.mode, resp.calls, ms,
                 resp.answer is not None, masked)
        body = {**resp.to_dict(), "request_id": rid}
        if masked:
            body["sensitive_masked"] = [{"kind": f["kind"], "where": f["where"]} for f in findings]
        self._json(200, body, headers={"X-Request-Id": rid})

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
        except (ValueError, AttributeError, RecursionError):
            return self._error(422, "send {\"all\": true} or {\"older_than_days\": N}")
        self._json(200, {"deleted": tel.store.purge(cutoff)})
