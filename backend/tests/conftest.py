import pytest

from app.providers.base import ProviderError, ProviderHealth, Provider
from app.schemas import ProviderResult


class FakeProvider(Provider):
    """Deterministic provider for orchestrator/API tests."""
    def __init__(self, name, *, text="ok", error: ProviderError | None = None, delay=0.0, clock=None):
        self.name, self.model, self.privacy = name, f"{name}-model", "unknown"
        kw = {"clock": clock} if clock else {}
        self.health = ProviderHealth(**kw)
        self.text, self.error, self.delay = text, error, delay
        self.calls = 0

    async def complete(self, messages, *, temperature, max_tokens, timeout):
        import asyncio
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        return ProviderResult(provider=self.name, model=self.model, ok=True, text=self.text, latency_ms=1)

    async def list_models(self, timeout=15.0):
        return [self.model]


@pytest.fixture
def fake():
    return FakeProvider
