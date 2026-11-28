"""Adapter for any OpenAI-compatible /chat/completions API."""
from __future__ import annotations

import time

import httpx

from app.providers.base import Provider, ProviderError, ProviderHealth
from app.schemas import Message, ProviderResult, Usage


def _retry_after(resp: httpx.Response) -> float | None:
    raw = resp.headers.get("retry-after")
    if raw:
        try:
            return min(max(float(raw), 1.0), 3600.0)
        except ValueError:
            return None
    return None


def _error_from_response(resp: httpx.Response) -> ProviderError:
    code = resp.status_code
    detail = ""
    try:
        body = resp.json()
        err = body.get("error", body) if isinstance(body, dict) else body
        detail = err.get("message", "") if isinstance(err, dict) else str(err)
    except Exception:
        detail = resp.text[:200]
    detail = (detail or "")[:200]
    if code in (401, 403):
        return ProviderError("auth", f"HTTP {code}: {detail}")
    if code == 429:
        return ProviderError("rate_limit", f"HTTP 429: {detail}", _retry_after(resp))
    if code in (400, 404, 413, 422):
        return ProviderError("bad_request", f"HTTP {code}: {detail}")
    return ProviderError("server", f"HTTP {code}: {detail}", _retry_after(resp))


class OpenAICompatProvider(Provider):
    def __init__(
        self,
        name: str,
        base_url: str,
        api_key: str,
        model: str,
        *,
        privacy: str = "unknown",
        rpm_limit: int | None = None,
        client: httpx.AsyncClient | None = None,
        health: ProviderHealth | None = None,
    ):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key  # never logged or serialized
        self.model = model
        self.privacy = privacy
        self.health = health or ProviderHealth(rpm_limit=rpm_limit)
        self._client = client or httpx.AsyncClient()

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}

    async def complete(self, messages, *, temperature, max_tokens, timeout) -> ProviderResult:
        payload = {
            "model": self.model,
            "messages": [m.model_dump() for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        start = time.monotonic()
        try:
            resp = await self._client.post(
                f"{self.base_url}/chat/completions",
                json=payload, headers=self._headers(), timeout=timeout,
            )
        except httpx.TimeoutException as e:
            raise ProviderError("timeout", f"timed out after {timeout}s") from e
        except httpx.HTTPError as e:
            raise ProviderError("network", type(e).__name__) from e

        if resp.status_code != 200:
            raise _error_from_response(resp)
        try:
            data = resp.json()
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
            usage=Usage(
                prompt_tokens=u.get("prompt_tokens"),
                completion_tokens=u.get("completion_tokens"),
                total_tokens=u.get("total_tokens"),
            ),
            finish_reason=choice.get("finish_reason"),
        )

    async def list_models(self, timeout: float = 15.0) -> list[str]:
        try:
            resp = await self._client.get(f"{self.base_url}/models", headers=self._headers(), timeout=timeout)
        except httpx.HTTPError as e:
            raise ProviderError("network", type(e).__name__) from e
        if resp.status_code != 200:
            raise _error_from_response(resp)
        try:
            items = resp.json().get("data", [])
            return sorted(str(m.get("id") or m.get("name")) for m in items if isinstance(m, dict))
        except ValueError as e:
            raise ProviderError("server", "malformed models body") from e
