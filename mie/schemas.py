"""Request validation and the normalized provider result (stdlib dataclasses only)."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from mie.verifiers import schema_problem

MODES = ("single", "multi", "consensus", "auto", "debate", "verify", "agents")
PRIVACY = ("any", "no-training")
REVISE_WHEN = ("any", "agreement", "tool")   # when verify/agents may overrule a draft: see workflows._revision_allowed
HISTORY_OVERFLOW = ("trim", "summarize")   # what happens to turns beyond max_history_tokens (see mie/history.py)
JUDGE_STYLES = ("select", "synthesize")   # consensus/debate judge: pick and consolidate, or write a fresh synthesis (see consensus.SYNTHESIS_RULE)
ROLES = ("system", "user", "assistant")
CONVERSATION_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


class ValidationError(ValueError):
    """Raised with a human-readable message; the server maps it to HTTP 422."""


def _text(data: dict, key: str, limit: int) -> str | None:
    v = data.get(key)
    if v is None or v == "":
        return None
    if not isinstance(v, str) or len(v) > limit:
        raise ValidationError(f"'{key}' must be a string up to {limit} chars")
    return v


def _integer(data: dict, key: str, default: int | None, lo: int, hi: int) -> int | None:
    """An integer in [lo, hi] (booleans are rejected: True is an int in Python). `default=None` means optional."""
    v = data.get(key, default)
    if v is None and default is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise ValidationError(f"'{key}' must be an integer between {lo} and {hi}")
    return v


def _messages(raw: Any) -> list["Message"] | None:
    if raw is None:
        return None
    if not isinstance(raw, list) or len(raw) > 100:
        raise ValidationError("'messages' must be a list of up to 100 items")
    out = []
    for m in raw:
        if (not isinstance(m, dict) or m.get("role") not in ROLES or not isinstance(m.get("content"), str)
                or not 1 <= len(m["content"]) <= 100_000):
            raise ValidationError("each message needs role (system|user|assistant) and non-empty content")
        out.append(Message(m["role"], m["content"]))
    return out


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
    grow: bool = False   # retry once with more tokens when a reasoning model runs out before answering
    judge_style: str = "select"   # consensus/debate: "synthesize" asks the judge to rework the answers instead of choosing one
    revise_when: str = "any"   # verify/agents: "any" reason, "agreement" of two reviewers (or the calculator), or only "tool" evidence
    max_history_tokens: int | None = None   # opt-in: keep the conversation within this many (estimated) tokens
    history_overflow: str = "trim"   # with max_history_tokens: "trim" the oldest turns, or "summarize" them in one extra call
    json_schema: dict | None = None   # optional: a JSON Schema subset the answer's JSON is checked against (mie/verifiers.py)
    research: bool = False   # opt-in: search the web and cite sources (mie/research.py; needs MIE_SEARCH_URL)
    stream_tokens: bool = False   # on /api/chat/stream: also send the answer piece by piece as `token` events (mie/streaming.py)
    conversation_id: str | None = None   # optional thread: the server keeps the history of this conversation (mie/conversations.py)

    @classmethod
    def from_json(cls, data: Any) -> "ChatRequest":
        if not isinstance(data, dict):
            raise ValidationError("body must be a JSON object")
        prompt, system = _text(data, "prompt", 100_000), _text(data, "system", 20_000)
        messages = _messages(data.get("messages"))
        if not prompt and not messages:
            raise ValidationError("provide 'prompt' or 'messages'")
        mode = data.get("mode", "single")
        if mode not in MODES:
            raise ValidationError(f"'mode' must be one of {MODES}")
        privacy = data.get("privacy", "any")
        if privacy not in PRIVACY:
            raise ValidationError(f"'privacy' must be one of {PRIVACY}")
        providers = data.get("providers")
        if providers is not None and (not isinstance(providers, list) or len(providers) > 20
                                      or not all(isinstance(p, str) for p in providers)):
            raise ValidationError("'providers' must be a list of up to 20 strings")
        temperature = data.get("temperature", 0.7)
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2:
            raise ValidationError("'temperature' must be a number between 0 and 2")
        revise = data.get("revise_when", "any")
        if revise not in REVISE_WHEN:
            raise ValidationError(f"'revise_when' must be one of {REVISE_WHEN}")
        style = data.get("judge_style", "select")
        if style not in JUDGE_STYLES:
            raise ValidationError(f"'judge_style' must be one of {JUDGE_STYLES}")
        overflow = data.get("history_overflow", "trim")
        if overflow not in HISTORY_OVERFLOW:
            raise ValidationError(f"'history_overflow' must be one of {HISTORY_OVERFLOW}")
        research, tokens = data.get("research", False), data.get("stream_tokens", False)
        if not isinstance(research, bool) or not isinstance(tokens, bool):
            raise ValidationError("'research' and 'stream_tokens' must be true or false")
        cid = data.get("conversation_id")
        if cid is not None and (not isinstance(cid, str) or not CONVERSATION_ID.fullmatch(cid)):
            raise ValidationError("'conversation_id' must be 'new' or 1-64 letters, digits, '-' or '_'")
        if cid is not None and not prompt:
            raise ValidationError("'prompt' is required with 'conversation_id'")
        if cid is not None and messages:
            raise ValidationError("send 'prompt' with 'conversation_id': the server already holds the earlier messages")
        schema = data.get("json_schema")
        if schema is not None and (problem := schema_problem(schema)):
            raise ValidationError(f"'json_schema' {problem}")
        allow, grow = data.get("allow_sensitive", False), data.get("grow_on_truncation", False)
        if not isinstance(allow, bool):
            raise ValidationError("'allow_sensitive' must be true or false")
        if not isinstance(grow, bool):
            raise ValidationError("'grow_on_truncation' must be true or false")
        return cls(prompt, messages, system, mode, providers, float(temperature),
                   _integer(data, "max_tokens", 1024, 1, 16_384), privacy,
                   _integer(data, "max_providers", None, 1, 6), _integer(data, "rounds", 2, 1, 3),
                   _integer(data, "max_calls", 12, 2, 20), allow, grow, style, revise,
                   _integer(data, "max_history_tokens", None, 256, 200_000), overflow, schema, research, tokens, cid)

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
    assurance: dict | None = None  # separate measurements of the answer: agreement, independent checks, evidence, consistency
    research: dict | None = None  # with research=true: the sources (provenance, dates) and which statements rest on them

    def to_dict(self) -> dict:
        return asdict(self)
