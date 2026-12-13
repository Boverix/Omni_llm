"""Live progress and token streaming for one request.

A request that is streamed carries a sink (`EMIT`): a function `(event name, data)` that may be called from any thread. The
server turns each call into one server-sent event. Nothing here reaches a provider by itself: `calls._call` looks the sink up
and, when the request asked for tokens, runs the provider in streaming mode.

Events (the first three are the original progress interface and are unchanged):

    start     {request_id, mode}
    call      {provider, ok, latency_ms, error_kind}          one per finished provider attempt
    done      the complete response
    status    {provider, role, state}                          started | streaming | restarted | cancelled
    token     {provider, role, text}                           only for requests with "stream_tokens": true
    stage     {agent, provider, ok, round, output}             an intermediate result of verify / agents / debate
    synthesis {mode, text}                                     the final answer, as soon as the mode has produced it

A client that knows only start / call / done keeps working: unknown event names are ignored by SSE readers.

Cancellation: the request owns a `CancelToken`. Setting it (the client left, or POST /api/chat/cancel) stops new provider
attempts and closes the connections of attempts in flight, so an abandoned request stops spending quota.
"""
from __future__ import annotations

import contextvars
import json
import threading
from typing import Callable

EMIT: contextvars.ContextVar[Callable[[str, dict], None] | None] = contextvars.ContextVar("mie_emit", default=None)
CANCEL: contextvars.ContextVar["CancelToken | None"] = contextvars.ContextVar("mie_cancel", default=None)
WANT_TOKENS: contextvars.ContextVar[bool] = contextvars.ContextVar("mie_want_tokens", default=False)

MAX_LINE = 65_536          # one event line from a provider
MAX_STAGE_OUTPUT = 2000    # characters of an agent's output sent in a stage event


class CancelToken:
    """A thread-safe flag that can also close what is blocked on I/O (registered with `on_cancel`)."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._closers: list[Callable[[], None]] = []

    def is_set(self) -> bool:
        return self._event.is_set()

    def set(self) -> None:
        with self._lock:
            self._event.set()
            closers, self._closers = self._closers, []
        for fn in closers:
            try:
                fn()
            except Exception:       # closing an already closed connection is fine
                pass

    def on_cancel(self, fn: Callable[[], None]) -> Callable[[], None]:
        """Run `fn` when cancelled (at once if already cancelled). Returns a function that withdraws it."""
        with self._lock:
            if not self._event.is_set():
                self._closers.append(fn)
                return lambda: self._withdraw(fn)
        fn()
        return lambda: None

    def _withdraw(self, fn) -> None:
        with self._lock:
            if fn in self._closers:
                self._closers.remove(fn)


def emit(event: str, data: dict) -> None:
    """Send an event to the current request's stream, if it has one. Never raises."""
    sink = EMIT.get()
    if sink is not None:
        try:
            sink(event, data)
        except Exception:
            pass


def cancelled() -> bool:
    token = CANCEL.get()
    return token is not None and token.is_set()


# -- reading a provider's event stream ------------------------------------------------
def sse_data(line: bytes) -> str | None:
    """The payload of one `data:` line of an event stream, or None for anything else (comments, other fields, blank lines)."""
    if not line.startswith(b"data:"):
        return None
    return line[5:].decode("utf-8", "replace").strip()


def read_chunk(payload: str) -> dict:
    """What one streamed chunk adds: {"text", "reasoning", "finish", "usage", "error"}; absent keys mean nothing.

    The chunk is hostile input: only plain strings and dicts are accepted, the rest is ignored. Raises ValueError for text
    that is not JSON."""
    obj = json.loads(payload)
    out: dict = {}
    if not isinstance(obj, dict):
        return out
    if obj.get("error"):
        err = obj["error"]
        out["error"] = str(err.get("message", "")) if isinstance(err, dict) else str(err)
    if isinstance(obj.get("usage"), dict):
        out["usage"] = obj["usage"]
    choices = obj.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
    if isinstance(delta.get("content"), str):
        out["text"] = delta["content"]
    reasoning = delta.get("reasoning_content") or delta.get("reasoning")
    if isinstance(reasoning, str):
        out["reasoning"] = reasoning
    if isinstance(choice.get("finish_reason"), str):
        out["finish"] = choice["finish_reason"]
    return out
