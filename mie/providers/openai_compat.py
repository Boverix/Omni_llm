"""Adapter for any OpenAI-compatible /chat/completions API, using only urllib.

Blocking urllib calls run in worker threads (asyncio.to_thread) so fan-out is parallel.
Redirects are refused: following one could forward the Authorization header elsewhere.
"""
from __future__ import annotations

import asyncio
import http.client
import json
import re
import socket
import time
import urllib.error
import urllib.request

from mie.providers.base import Provider, ProviderError, ProviderHealth
from mie.ratelimit import parse_limits
from mie.retry import retry_after_seconds
from mie.schemas import Message, ProviderResult
from mie.streaming import MAX_LINE, read_chunk, sse_data


MAX_BODY_BYTES = 2_000_000    # a provider reply larger than this is refused, not buffered
MAX_REPLY_CHARS = 200_000     # answer text kept per reply


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)
Transport = "Callable[[urllib.request.Request, float], tuple[int, dict, bytes]]"


def _transport_error(e: Exception, timeout: float) -> ProviderError | None:
    """Map a transport problem to a ProviderError (None when `e` is not one)."""
    if isinstance(e, (TimeoutError, socket.timeout)):
        return ProviderError("timeout", f"timed out after {timeout}s")
    if isinstance(e, urllib.error.URLError):
        if isinstance(e.reason, (TimeoutError, socket.timeout)):
            return ProviderError("timeout", f"timed out after {timeout}s")
        return ProviderError("network", type(e.reason).__name__)
    if isinstance(e, OSError):
        return ProviderError("network", type(e).__name__)
    return None


def _urllib_transport(req: urllib.request.Request, timeout: float) -> tuple[int, dict, bytes]:
    """Perform the request; map transport problems to ProviderError. Returns (status, headers, body)."""
    try:
        with _OPENER.open(req, timeout=timeout) as r:
            body = r.read(MAX_BODY_BYTES + 1)
            if len(body) > MAX_BODY_BYTES:
                raise ProviderError("server", "provider reply too large")
            return r.status, {k.lower(): v for k, v in r.headers.items()}, body
    except urllib.error.HTTPError as e:
        try:
            body = e.read(100_000)
        except Exception:
            body = b""
        return e.code, {k.lower(): v for k, v in e.headers.items()}, body
    except ProviderError:
        raise
    except Exception as e:
        err = _transport_error(e, timeout)
        if err is None:
            raise
        raise err from e


STREAM_TOTAL_FACTOR = 4   # a stream may run this many times the per-read timeout before it is cut off


def _urllib_stream(req: urllib.request.Request, timeout: float, on_line, cancel=None) -> tuple[int, dict, bytes | None]:
    """Perform a streaming request, calling `on_line(bytes)` for every line of an event stream (it returns False to stop).

    Returns (status, headers, None) after a stream, or (status, headers, body) when the provider answered with an error or
    ignored the streaming request and sent one ordinary reply. Cancelling closes the connection, which unblocks the read."""
    deadline = time.monotonic() + STREAM_TOTAL_FACTOR * timeout
    try:
        r = _OPENER.open(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        try:
            body = e.read(100_000)
        except Exception:
            body = b""
        return e.code, {k.lower(): v for k, v in e.headers.items()}, body
    except Exception as e:
        if cancel is not None and cancel.is_set():
            raise ProviderError("cancelled", "cancelled by the client") from e
        err = _transport_error(e, timeout)
        if err is None:
            raise
        raise err from e
    with r:
        headers = {k.lower(): v for k, v in r.headers.items()}
        if r.status != 200 or "event-stream" not in headers.get("content-type", ""):
            return r.status, headers, r.read(MAX_BODY_BYTES + 1)[:MAX_BODY_BYTES]
        withdraw = cancel.on_cancel(r.close) if cancel is not None else (lambda: None)
        total = 0
        try:
            while True:
                line = r.readline(MAX_LINE + 1)
                if not line:
                    break
                if len(line) > MAX_LINE:
                    raise ProviderError("server", "stream line too large")
                total += len(line)
                if total > MAX_BODY_BYTES:
                    raise ProviderError("server", "provider reply too large")
                if cancel is not None and cancel.is_set():
                    raise ProviderError("cancelled", "cancelled by the client")
                if time.monotonic() > deadline:
                    raise ProviderError("timeout", f"stream still running after {STREAM_TOTAL_FACTOR * timeout:.0f}s")
                if on_line(line.rstrip(b"\r\n")) is False:
                    break
        except ProviderError:
            raise
        except (OSError, ValueError, http.client.HTTPException) as e:
            if cancel is not None and cancel.is_set():
                raise ProviderError("cancelled", "cancelled by the client") from e
            raise (_transport_error(e, timeout) if isinstance(e, OSError) else None) or ProviderError("network", type(e).__name__) from e
        finally:
            withdraw()
        return r.status, headers, None


def _count(v) -> int | None:
    """Provider-supplied counters are untrusted: keep only plain non-negative integers."""
    return v if isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 10**12 else None


HTML_START = re.compile(r"\s*<(!doctype|html|head|body)", re.I)
HTML_MARK = "got a web page instead of an API reply"
CONTEXT_HINTS = ("context length", "context_length", "context window", "maximum context", "prompt is too long",
                 "input is too long", "reduce the length", "exceeds the context", "exceed the context",
                 "too many tokens in", "maximum number of tokens allowed")


def _error_from_response(status: int, headers: dict, body: bytes) -> ProviderError:
    """Map an HTTP error to one canonical kind (see ProviderHealth.record_failure for what each kind does)."""
    detail, code = "", ""
    try:
        data = json.loads(body)
        err = data.get("error", data) if isinstance(data, dict) else data
        if isinstance(err, dict):
            detail, code = str(err.get("message", "")), str(err.get("code", "") or err.get("type", ""))
        else:
            detail = str(err)
    except ValueError:
        text = body[:2000].decode("utf-8", "replace")
        if HTML_START.match(text):   # a web page, not an API reply: something else is answering at this URL
            title = re.search(r"<title[^>]*>(.*?)</title>", text, re.I | re.S)
            page_title = re.sub(r"\s+", " ", title.group(1)).strip()[:60] if title else ""
            detail = f"{HTML_MARK} ({page_title})" if page_title else HTML_MARK
        else:
            detail = text
    detail = detail[:200]
    haystack = f"{detail} {code}".lower()
    wait = retry_after_seconds(headers.get("retry-after"))
    if status in (400, 413, 422) and any(h in haystack for h in CONTEXT_HINTS):
        return ProviderError("context_exceeded", f"HTTP {status}: {detail}")   # try a bigger-context provider
    if status == 401:
        return ProviderError("auth", f"HTTP {status}: {detail}")
    if status == 402:
        return ProviderError("billing", f"HTTP {status}: {detail}")
    if status == 403:
        return ProviderError("permission", f"HTTP {status}: {detail}")
    if status == 429:
        return ProviderError("rate_limit", f"HTTP 429: {detail}", wait)
    if status == 413:
        return ProviderError("too_large", f"HTTP {status}: {detail}")
    if status in (400, 404, 422):
        return ProviderError("bad_request", f"HTTP {status}: {detail}")
    if status == 529 or "overload" in haystack:
        return ProviderError("overloaded", f"HTTP {status}: {detail}", wait)
    return ProviderError("server", f"HTTP {status}: {detail}", wait)


class OpenAICompatProvider(Provider):
    supports_stream = True

    def __init__(
        self, name: str, base_url: str, api_key: str, model: str, *,
        privacy: str = "unknown", rpm_limit: int | None = None,
        rpd_limit: int | None = None, tpd_limit: int | None = None,
        tags: frozenset = frozenset(), context_tokens: int | None = None, timeout: float | None = None,
        health: ProviderHealth | None = None, transport=_urllib_transport, stream_transport=_urllib_stream,
    ):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key  # never logged or serialized
        self.model = model
        self.privacy = privacy
        self.tags = frozenset(tags)
        self.timeout = timeout
        self.context_tokens = context_tokens
        self.health = health or ProviderHealth(rpm_limit=rpm_limit, rpd_limit=rpd_limit, tpd_limit=tpd_limit)
        self._transport = transport
        self._stream_transport = stream_transport

    def __repr__(self) -> str:  # keep the key out of tracebacks and logs
        return f"<OpenAICompatProvider {self.name} model={self.model}>"

    def _request(self, path: str, payload: dict | None) -> urllib.request.Request:
        return urllib.request.Request(
            f"{self.base_url}{path}",
            data=None if payload is None else json.dumps(payload).encode(),
            method="GET" if payload is None else "POST",
            headers={
                **({"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}),  # local servers need none
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "mie/0.1",  # some CDNs reject the default Python-urllib agent
            },
        )

    async def complete(self, messages: list[Message], *, temperature, max_tokens, timeout,
                       on_delta=None, cancel=None) -> ProviderResult:
        """One chat completion. With `on_delta` the provider is asked to stream and `on_delta(text)` is called (from a worker
        thread) for every piece of the answer as it arrives; the result is the same complete answer either way."""
        payload = {
            "model": self.model,
            "messages": [m.to_dict() for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": on_delta is not None,
        }
        start = time.monotonic()
        if on_delta is not None:
            return await self._complete_stream(payload, timeout, on_delta, cancel, start)
        status, headers, body = await asyncio.to_thread(
            self._transport, self._request("/chat/completions", payload), timeout
        )
        return self._from_body(status, headers, body, start)

    def _observe(self, headers: dict) -> None:
        try:
            self.health.observe_limits(parse_limits(headers))   # errors carry the most useful numbers (429)
        except Exception:    # headers are hostile input; they must never break a request
            pass

    def _from_body(self, status: int, headers: dict, body: bytes, start: float) -> ProviderResult:
        self._observe(headers)
        if status != 200:
            raise _error_from_response(status, headers, body)
        try:
            data = json.loads(body)
            choice = data["choices"][0]
            message = choice["message"]
            text = message.get("content") or ""
            reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
            usage = data.get("usage")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
            raise ProviderError("server", "malformed response body") from e
        return self._result(text, reasoning, choice.get("finish_reason"), usage, start)

    def _result(self, text, reasoning, finish, usage, start: float) -> ProviderResult:
        text = text[:MAX_REPLY_CHARS]
        if not text.strip():
            if finish == "length" or (isinstance(reasoning, str) and reasoning.strip()):
                # Reasoning ("thinking") models spend tokens on hidden reasoning first; with a small max_tokens nothing
                # is left for the answer. That is a request-sizing problem, not a broken provider.
                raise ProviderError("truncated", "no answer text: the model used its whole max_tokens budget before "
                                                 "answering (reasoning models think first); raise max_tokens or turn thinking off")
            raise ProviderError("server", "empty completion")
        u = usage or {}
        return ProviderResult(
            provider=self.name, model=self.model, ok=True, text=text,
            latency_ms=int((time.monotonic() - start) * 1000),
            usage={k: _count(u.get(k)) if isinstance(u, dict) else None
                   for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
            finish_reason=finish[:40] if isinstance(finish, str) else None,
        )

    async def _complete_stream(self, payload: dict, timeout: float, on_delta, cancel, start: float) -> ProviderResult:
        parts: list[str] = []
        state = {"chars": 0, "reasoning": False, "finish": None, "usage": None, "error": None}

        def on_line(line: bytes):
            data = sse_data(line)
            if data is None:
                return True
            if data == "[DONE]":
                return False
            try:
                chunk = read_chunk(data)
            except (ValueError, RecursionError):
                return True                     # a malformed line is skipped, not fatal
            if "error" in chunk:
                state["error"] = chunk["error"][:150]
                return False
            if chunk.get("reasoning"):
                state["reasoning"] = True
            state["finish"] = chunk.get("finish") or state["finish"]
            state["usage"] = chunk.get("usage") or state["usage"]
            piece = chunk.get("text")
            if piece and state["chars"] < MAX_REPLY_CHARS:
                piece = piece[:MAX_REPLY_CHARS - state["chars"]]
                state["chars"] += len(piece)
                parts.append(piece)
                try:
                    on_delta(piece)
                except Exception:               # a failing listener must not break the call
                    pass
            return True

        status, headers, body = await asyncio.to_thread(
            self._stream_transport, self._request("/chat/completions", payload), timeout, on_line, cancel)
        if body is not None:       # an error, or a provider that ignored "stream" and answered in one piece
            result = self._from_body(status, headers, body, start)
            try:
                on_delta(result.text)
            except Exception:
                pass
            return result
        self._observe(headers)
        if state["error"]:
            raise ProviderError("server", f"error in the reply stream: {state['error']}")
        return self._result("".join(parts), "x" if state["reasoning"] else "", state["finish"], state["usage"], start)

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
