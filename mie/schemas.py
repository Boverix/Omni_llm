"""Request validation and the normalized provider result (stdlib dataclasses only)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

MODES = ("single", "multi", "consensus", "auto", "debate", "verify", "agents")
PRIVACY = ("any", "no-training")
ROLES = ("system", "user", "assistant")


class ValidationError(ValueError):
    """Raised with a human-readable message; the server maps it to HTTP 422."""


@dataclass
class Message:
    role: str
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass
class ChatRequest:
    prompt: str | None = None
    messages: list[Message] | None = None
    system: str | None = None
    mode: str = "single"
    providers: list[str] | None = None
    temperature: float = 0.7
    max_tokens: int = 1024
    privacy: str = "any"
    max_providers: int | None = None
    rounds: int = 2
    max_calls: int = 12
    allow_sensitive: bool = False

    @classmethod
    def from_json(cls, data: Any) -> "ChatRequest":
        if not isinstance(data, dict):
            raise ValidationError("body must be a JSON object")

        def text(key: str, limit: int) -> str | None:
            v = data.get(key)
            if v is None or v == "":
                return None
            if not isinstance(v, str) or len(v) > limit:
                raise ValidationError(f"'{key}' must be a string up to {limit} chars")
            return v

        prompt, system = text("prompt", 100_000), text("system", 20_000)

        messages = None
        raw = data.get("messages")
        if raw is not None:
            if not isinstance(raw, list) or len(raw) > 100:
                raise ValidationError("'messages' must be a list of up to 100 items")
            messages = []
            for m in raw:
                if (not isinstance(m, dict) or m.get("role") not in ROLES
                        or not isinstance(m.get("content"), str)
                        or not 1 <= len(m["content"]) <= 100_000):
                    raise ValidationError("each message needs role (system|user|assistant) and non-empty content")
                messages.append(Message(m["role"], m["content"]))
        if not prompt and not messages:
            raise ValidationError("provide 'prompt' or 'messages'")

        mode = data.get("mode", "single")
        if mode not in MODES:
            raise ValidationError(f"'mode' must be one of {MODES}")

        providers = data.get("providers")
        if providers is not None and (
            not isinstance(providers, list) or len(providers) > 20
            or not all(isinstance(p, str) for p in providers)
        ):
            raise ValidationError("'providers' must be a list of up to 20 strings")

        temperature = data.get("temperature", 0.7)
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2:
            raise ValidationError("'temperature' must be a number between 0 and 2")
        max_tokens = data.get("max_tokens", 1024)
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 1 <= max_tokens <= 16_384:
            raise ValidationError("'max_tokens' must be an integer between 1 and 16384")

        privacy = data.get("privacy", "any")
        if privacy not in PRIVACY:
            raise ValidationError(f"'privacy' must be one of {PRIVACY}")
        max_providers = data.get("max_providers")
        if max_providers is not None and (
            isinstance(max_providers, bool) or not isinstance(max_providers, int) or not 1 <= max_providers <= 6
        ):
            raise ValidationError("'max_providers' must be an integer between 1 and 6")

        rounds = data.get("rounds", 2)
        if isinstance(rounds, bool) or not isinstance(rounds, int) or not 1 <= rounds <= 3:
            raise ValidationError("'rounds' must be an integer between 1 and 3")
        max_calls = data.get("max_calls", 12)
        if isinstance(max_calls, bool) or not isinstance(max_calls, int) or not 2 <= max_calls <= 20:
            raise ValidationError("'max_calls' must be an integer between 2 and 20")

        allow = data.get("allow_sensitive", False)
        if not isinstance(allow, bool):
            raise ValidationError("'allow_sensitive' must be true or false")

        return cls(prompt, messages, system, mode, providers, float(temperature), max_tokens,
                   privacy, max_providers, rounds, max_calls, allow)

    def to_messages(self) -> list[Message]:
        out: list[Message] = []
        if self.system:
            out.append(Message("system", self.system))
        out.extend(self.messages or [])
        if self.prompt:
            out.append(Message("user", self.prompt))
        return out


@dataclass
class ProviderResult:
    """Normalized outcome of one provider call (success or failure)."""
    provider: str
    model: str
    ok: bool
    text: str = ""
    error: str | None = None
    error_kind: str | None = None  # rate_limit | auth | timeout | server | bad_request | network
    latency_ms: int = 0
    usage: dict[str, int | None] = field(default_factory=dict)
    finish_reason: str | None = None


@dataclass
class ChatResponse:
    mode: str
    answer: str | None
    results: list[ProviderResult]
    attempted: list[str]
    skipped: dict[str, str] = field(default_factory=dict)
    requested_mode: str = ""
    routing: dict | None = None
    consensus: dict | None = None
    workflow: dict | None = None
    calls: int = 0  # provider calls made, judge included
    tokens: int = 0  # total tokens the providers reported for those calls

    def to_dict(self) -> dict:
        return asdict(self)
