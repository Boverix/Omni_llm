"""Adapter for any OpenAI-compatible /chat/completions API, using only urllib.

Blocking urllib calls run in worker threads (asyncio.to_thread) so fan-out is parallel.
Redirects are refused: following one could forward the Authorization header elsewhere.
"""
from __future__ import annotations

import asyncio
import json
import socket
import time
import urllib.error
import urllib.request

from mie.providers.base import Provider, ProviderError, ProviderHealth
from mie.schemas import Message, ProviderResult


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)
Transport = "Callable[[urllib.request.Request, float], tuple[int, dict, bytes]]"


def _urllib_transport(req: urllib.request.Request, timeout: float) -> tuple[int, dict, bytes]:
    """Perform the request; map transport problems to ProviderError. Returns (status, headers, body)."""
    try:
        with _OPENER.open(req, timeout=timeout) as r:
            return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read(10_000_000)
    except urllib.error.HTTPError as e:
        try:
            body = e.read(100_000)
        except Exception:
            body = b""
        return e.code, {k.lower(): v for k, v in e.headers.items()}, body
    except (TimeoutError, socket.timeout) as e:
        raise ProviderError("timeout", f"timed out after {timeout}s") from e
    except urllib.error.URLError as e:
        if isinstance(e.reason, (TimeoutError, socket.timeout)):
            raise ProviderError("timeout", f"timed out after {timeout}s") from e
        raise ProviderError("network", type(e.reason).__name__) from e
    except OSError as e:
        raise ProviderError("network", type(e).__name__) from e


def _count(v) -> int | None:
    """Provider-supplied counters are untrusted: keep only plain non-negative integers."""
    return v if isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 10**12 else None


def _retry_after(headers: dict) -> float | None:
    try:
        return min(max(float(headers["retry-after"]), 1.0), 3600.0)
    except (KeyError, ValueError):
        return None


def _error_from_response(status: int, headers: dict, body: bytes) -> ProviderError:
    detail = ""
    try:
        data = json.loads(body)
        err = data.get("error", data) if isinstance(data, dict) else data
        detail = err.get("message", "") if isinstance(err, dict) else str(err)
    except ValueError:
        detail = body[:200].decode("utf-8", "replace")
    detail = (detail or "")[:200]
    if status in (401, 403):
        return ProviderError("auth", f"HTTP {status}: {detail}")
    if status == 429:
        return ProviderError("rate_limit", f"HTTP 429: {detail}", _retry_after(headers))
    if status in (400, 404, 413, 422):
        return ProviderError("bad_request", f"HTTP {status}: {detail}")
    return ProviderError("server", f"HTTP {status}: {detail}", _retry_after(headers))


class OpenAICompatProvider(Provider):
    def __init__(
        self, name: str, base_url: str, api_key: str, model: str, *,
        privacy: str = "unknown", rpm_limit: int | None = None,
        rpd_limit: int | None = None, tpd_limit: int | None = None,
        tags: frozenset = frozenset(), context_tokens: int | None = None,
        health: ProviderHealth | None = None, transport=_urllib_transport,
    ):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key  # never logged or serialized
        self.model = model
        self.privacy = privacy
        self.tags = frozenset(tags)
        self.context_tokens = context_tokens
        self.health = health or ProviderHealth(rpm_limit=rpm_limit, rpd_limit=rpd_limit, tpd_limit=tpd_limit)
        self._transport = transport

    def __repr__(self) -> str:  # keep the key out of tracebacks and logs
        return f"<OpenAICompatProvider {self.name} model={self.model}>"

    def _request(self, path: str, payload: dict | None) -> urllib.request.Request:
        return urllib.request.Request(
            f"{self.base_url}{path}",
            data=None if payload is None else json.dumps(payload).encode(),
            method="GET" if payload is None else "POST",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "mie/0.1",  # some CDNs reject the default Python-urllib agent
            },
        )

    async def complete(self, messages: list[Message], *, temperature, max_tokens, timeout) -> ProviderResult:
        payload = {
            "model": self.model,
            "messages": [m.to_dict() for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        start = time.monotonic()
        status, headers, body = await asyncio.to_thread(
            self._transport, self._request("/chat/completions", payload), timeout
        )
        if status != 200:
            raise _error_from_response(status, headers, body)
        try:
            data = json.loads(body)
            choice = data["choices"][0]
            text = choice["message"].get("content") or ""
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
            raise ProviderError("server", "malformed response body") from e
        if not text.strip():
            raise ProviderError("server", "empty completion")
        u = data.get("usage") or {}
        return ProviderResult(
            provider=self.name, model=self.model, ok=True, text=text,
            latency_ms=int((time.monotonic() - start) * 1000),
            usage={k: _count(u.get(k)) if isinstance(u, dict) else None
                   for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
            finish_reason=fr[:40] if isinstance(fr := choice.get("finish_reason"), str) else None,
        )

    async def list_models(self, timeout: float = 15.0) -> list[str]:
        status, headers, body = await asyncio.to_thread(
            self._transport, self._request("/models", None), timeout
        )
        if status != 200:
            raise _error_from_response(status, headers, body)
        try:
            items = json.loads(body).get("data", [])
            return sorted(str(m.get("id") or m.get("name")) for m in items if isinstance(m, dict))
        except (ValueError, AttributeError) as e:
            raise ProviderError("server", "malformed models body") from e
