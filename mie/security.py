"""Request-level protections: host/origin checks, rate limiting, auth lockout, concurrency cap."""
from __future__ import annotations

import ipaddress
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from urllib.parse import urlparse

from mie import sensitive
from mie.schemas import ChatRequest

LOCAL_NAMES = ("127.0.0.1", "localhost", "[::1]")
MAX_TRACKED = 10_000


class RateLimiter:
    """Token bucket per client key. Burst is deliberately small so a leaked token cannot drain quotas fast."""
    def __init__(self, per_minute: int, clock=time.monotonic):
        self.rate, self.clock = per_minute / 60.0, clock
        self.capacity = max(3, min(per_minute, per_minute // 4 + 1))
        self._b: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> float:
        """0.0 when allowed, else seconds to wait."""
        if self.rate <= 0:
            return 0.0
        now = self.clock()
        with self._lock:
            tokens, last = self._b.get(key, (float(self.capacity), now))
            tokens = min(self.capacity, tokens + (now - last) * self.rate)
            if len(self._b) > MAX_TRACKED:
                self._b.clear()
            if tokens >= 1:
                self._b[key] = (tokens - 1, now)
                return 0.0
            self._b[key] = (tokens, now)
            return (1 - tokens) / self.rate


class AuthGuard:
    """Locks a client out after repeated bad tokens. A locked client is refused even with the right token."""
    def __init__(self, max_failures: int = 5, window: float = 300, lockout: float = 300, clock=time.monotonic):
        self.max, self.window, self.lockout, self.clock = max_failures, window, lockout, clock
        self._fails: dict[str, deque] = {}
        self._locked: dict[str, float] = {}
        self._lock = threading.Lock()

    def retry_after(self, key: str) -> float:
        with self._lock:
            until = self._locked.get(key, 0.0)
            now = self.clock()
            if until > now:
                return until - now
            self._locked.pop(key, None)
            return 0.0

    def failure(self, key: str) -> None:
        now = self.clock()
        with self._lock:
            if len(self._fails) > MAX_TRACKED:
                self._fails.clear()
            q = self._fails.setdefault(key, deque())
            q.append(now)
            while q and q[0] < now - self.window:
                q.popleft()
            if len(q) >= self.max:
                self._locked[key] = now + self.lockout
                q.clear()

    def success(self, key: str) -> None:
        with self._lock:
            self._fails.pop(key, None)


@dataclass
class Security:
    rate_per_min: int = 120            # all /api/* requests per client
    chat_per_min: int = 30             # /api/chat per client
    max_concurrent: int = 8            # simultaneous chat requests
    sensitive_mode: str = "block"      # block | mask | off
    extra_hosts: set[str] = field(default_factory=set)
    known_secrets: frozenset = frozenset()
    trust_proxy: bool = False
    trusted_proxies: int = 1           # reverse proxies in front of this server (entries to count from the right)
    max_connections: int = 64          # simultaneous open connections (each one holds a thread)
    auth_max_failures: int = 5
    auth_lockout: float = 300

    def __post_init__(self):
        self.rate = RateLimiter(self.rate_per_min)
        self.chat_rate = RateLimiter(self.chat_per_min)
        self.guard = AuthGuard(self.auth_max_failures, lockout=self.auth_lockout)
        self.slots = threading.BoundedSemaphore(self.max_concurrent)
        self.allowed_hosts: set[str] = {h.lower() for h in self.extra_hosts}

    def bind(self, port: int) -> None:
        self.allowed_hosts |= {f"{n}:{port}" for n in LOCAL_NAMES}

    def host_ok(self, host_header: str | None) -> bool:
        """Defends against DNS rebinding: only hosts we are actually served under."""
        h = (host_header or "").lower().strip()
        if not h:
            return False
        bare = h.rsplit(":", 1)[0] if not h.endswith("]") and ":" in h else h
        return h in self.allowed_hosts or bare in self.allowed_hosts

    @staticmethod
    def origin_ok(origin: str | None, host_header: str | None) -> bool:
        """State-changing requests from a browser must be same-origin (blocks drive-by POSTs to localhost)."""
        if not origin:
            return True                       # non-browser clients (curl, scripts) send no Origin
        return urlparse(origin).netloc.lower() == (host_header or "").lower()

    def client_key(self, peer_ip: str, forwarded: str | None) -> str:
        """Address used for rate limiting and lockout.

        X-Forwarded-For is only believed when MIE_TRUST_PROXY=1, and then only its RIGHT-hand entries: a proxy appends the
        address it saw, so everything to the left was written by the client and can be forged. With N trusted proxies the
        client is the Nth entry from the right. Anything that is not a valid IP address, or a chain that is shorter than
        expected, falls back to the real peer address.
        """
        if not (self.trust_proxy and forwarded):
            return peer_ip
        hops = [h.strip() for h in forwarded.split(",") if h.strip()]
        if len(hops) < self.trusted_proxies:
            return peer_ip
        try:
            return str(ipaddress.ip_address(hops[-self.trusted_proxies]))
        except ValueError:
            return peer_ip

    def check_request(self, req: ChatRequest) -> tuple[list[dict], int]:
        """Scan every text field. Returns (findings without values, number masked). May modify `req` in mask mode."""
        if self.sensitive_mode == "off" or getattr(req, "allow_sensitive", False):
            return [], 0
        findings: list[dict] = []
        masked = 0

        def handle(text: str, where: str) -> str:
            nonlocal masked
            fs = sensitive.scan(text, self.known_secrets)
            for f in fs:
                findings.append({"kind": f.kind, "where": where})
            if fs and self.sensitive_mode == "mask":
                masked += len(fs)
                return sensitive.mask(text, fs)
            return text

        if req.prompt:
            req.prompt = handle(req.prompt, "prompt")
        if req.system:
            req.system = handle(req.system, "system")
        for i, m in enumerate(req.messages or []):
            m.content = handle(m.content, f"messages[{i}]")
        return findings, masked


LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1")


def from_env(env: dict[str, str]) -> Security:
    """Build the policy from environment variables. Configured API keys and the app token become 'known secrets'."""
    def num(key: str, default: int) -> int:
        v = env.get(key, "").strip()
        return int(v) if v.isdigit() else default

    mode = env.get("SENSITIVE_FILTER", "block").strip().lower()
    secrets = frozenset(v.strip() for k, v in env.items()
                        if (k.endswith("_API_KEY") or k in ("APP_TOKEN",)) and len(v.strip()) >= 8)
    return Security(
        rate_per_min=num("MIE_RATE_LIMIT", 120), chat_per_min=num("MIE_CHAT_RATE_LIMIT", 30),
        max_concurrent=max(1, num("MIE_MAX_CONCURRENT", 8)),
        sensitive_mode=mode if mode in ("block", "mask", "off") else "block",
        extra_hosts={h.strip().lower() for h in env.get("MIE_ALLOWED_HOSTS", "").split(",") if h.strip()},
        known_secrets=secrets, trust_proxy=env.get("MIE_TRUST_PROXY", "") == "1",
        trusted_proxies=max(1, num("MIE_TRUSTED_PROXIES", 1)), max_connections=max(1, num("MIE_MAX_CONNECTIONS", 64)))


def startup_problems(env: dict[str, str], host: str, env_file: str | None = None) -> tuple[list[str], list[str]]:
    """(fatal errors, warnings) for the configuration. Pure function so it can be tested."""
    import os
    errors, warnings = [], []
    token = env.get("APP_TOKEN", "")
    if host not in LOCAL_HOSTS:
        if len(token) < 16:
            errors.append("a non-local HOST requires APP_TOKEN of at least 16 characters")
        if not env.get("MIE_ALLOWED_HOSTS", "").strip():
            errors.append("a non-local HOST requires MIE_ALLOWED_HOSTS (the host name clients use, e.g. mie.example.com)")
    elif token and len(token) < 16:
        warnings.append("APP_TOKEN is shorter than 16 characters; use a long random value (python -c 'import secrets;print(secrets.token_urlsafe(32))')")
    if not token:
        warnings.append("APP_TOKEN is not set: anyone who can reach this port can spend your provider quotas")
    if env_file and os.path.exists(env_file) and os.name == "posix" and os.stat(env_file).st_mode & 0o077:
        warnings.append(f"{env_file} is readable by other users; run: chmod 600 {env_file}")
    if env.get("SENSITIVE_FILTER", "block").lower() == "off":
        warnings.append("SENSITIVE_FILTER=off: prompts are not checked for secrets before leaving this machine")
    return errors, warnings
