"""Public request/response schemas and the normalized provider response."""
from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class Mode(str, Enum):
    single = "single"  # Mode A: one provider, automatic failover
    multi = "multi"    # Mode B: several providers in parallel


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=100_000)


class ChatRequest(BaseModel):
    prompt: str | None = Field(default=None, max_length=100_000)
    messages: list[Message] | None = Field(default=None, max_length=100)
    system: str | None = Field(default=None, max_length=20_000)
    mode: Mode = Mode.single
    providers: list[str] | None = Field(default=None, max_length=20)
    temperature: float = Field(default=0.7, ge=0, le=2)
    max_tokens: int = Field(default=1024, ge=1, le=16_384)

    @model_validator(mode="after")
    def _need_input(self) -> "ChatRequest":
        if not self.prompt and not self.messages:
            raise ValueError("provide 'prompt' or 'messages'")
        return self

    def to_messages(self) -> list[Message]:
        msgs: list[Message] = []
        if self.system:
            msgs.append(Message(role="system", content=self.system))
        if self.messages:
            msgs.extend(self.messages)
        if self.prompt:
            msgs.append(Message(role="user", content=self.prompt))
        return msgs


class Usage(BaseModel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class ProviderResult(BaseModel):
    """Normalized outcome of one provider call (success or failure)."""
    provider: str
    model: str
    ok: bool
    text: str = ""
    error: str | None = None
    error_kind: str | None = None  # rate_limit | auth | timeout | server | bad_request | network
    latency_ms: int = 0
    usage: Usage = Usage()
    finish_reason: str | None = None


class ChatResponse(BaseModel):
    mode: Mode
    answer: str | None
    results: list[ProviderResult]
    attempted: list[str]
    skipped: dict[str, str] = {}
