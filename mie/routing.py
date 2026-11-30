"""Task profiling and provider ranking. Pure heuristics: no model calls, no extra quota.

Inputs the router uses: task kind and complexity, estimated context size, privacy
requirement, provider health/cooldowns, local RPM headroom, observed latency and the
capability tags you set per provider (`<NAME>_TAGS`, `<NAME>_CONTEXT` in .env).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from mie.providers.base import Provider
from mie.schemas import ChatRequest

PREFER_BONUS = 100.0   # MIE_PREFER outranks every other score component (tags, latency, headroom top out near +3)

KINDS = {
    "code": ("```", "python", "javascript", "typescript", "function", "bug", "traceback", "stack trace",
             "regex", "sql", "refactor", "unit test", "compile", "def ", "class ", "algorithm", "code"),
    "reasoning": ("prove", "step by step", "why ", "trade-off", "tradeoff", "calculate", "puzzle",
                  "how many", "logic", "deduce", "compare", "analy", "estimate", "probability"),
    "data": ("csv", "dataset", "table", "average", "median", "correlation", "regression", "statistic",
             "percentile", "outlier", "spreadsheet"),
    "research": ("latest", "news", "today", "recent", "sources", "cite", "research", "who is", "history of",
                 "statistics", "study", "studies"),
}
HIGH_COMPLEXITY = ("design", "architecture", "in depth", "in-depth", "comprehensive", "detailed", "trade-off",
                   "tradeoff", "prove", "optimi", "step by step")


@dataclass
class Profile:
    kinds: list[str]
    complexity: str  # "low" | "high"
    est_tokens: int

    def to_dict(self) -> dict:
        return {"kinds": self.kinds, "complexity": self.complexity, "est_tokens": self.est_tokens}


@dataclass
class Routing:
    profile: Profile
    ranked: list[Provider] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)
    reasons: dict[str, list[str]] = field(default_factory=dict)
    excluded: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "profile": self.profile.to_dict(),
            "ranking": [{"provider": p.name, "score": round(self.scores[p.name], 2),
                         "reasons": self.reasons[p.name]} for p in self.ranked],
            "excluded": self.excluded,
        }


def classify(req: ChatRequest) -> Profile:
    text = " ".join(m.content for m in req.to_messages()).lower()
    kinds = [k for k, words in KINDS.items() if any(w in text for w in words)]
    if re.search(r"\d\s*[-+*/^=]\s*\d", text) and "reasoning" not in kinds:
        kinds.append("reasoning")
    high = len(text) > 800 or len(kinds) >= 2 or any(w in text for w in HIGH_COMPLEXITY)
    return Profile(kinds or ["general"], "high" if high else "low", len(text) // 3)  # conservative chars->tokens


def rank(profile: Profile, providers: dict[str, Provider], req: ChatRequest) -> Routing:
    routing = Routing(profile)
    explicit = req.providers is not None
    names = req.providers if explicit else list(providers)
    need = profile.est_tokens + req.max_tokens
    for name in dict.fromkeys(names):  # de-duplicate, keep order
        p = providers.get(name)
        if p is None:
            routing.excluded[name] = "not configured"
            continue
        if (why := p.health.unavailable_reason()):
            routing.excluded[name] = why
            continue
        if req.privacy == "no-training" and p.privacy != "no-training":
            routing.excluded[name] = f"privacy: class is '{p.privacy}', 'no-training' required"
            continue
        if p.context_tokens and need > p.context_tokens:
            routing.excluded[name] = f"context: needs ~{need} tokens, limit {p.context_tokens}"
            continue
        score, why_list = 1.0, ["base"]
        for kind in profile.kinds:
            if kind in p.tags:
                score += 1.0
                why_list.append(f"+1 tag '{kind}'")
        if profile.complexity == "high" and "strong" in p.tags:
            score += 0.5
            why_list.append("+0.5 'strong' for complex task")
        if profile.complexity == "low":
            if "fast" in p.tags:
                score += 0.5
                why_list.append("+0.5 'fast' for simple task")
            if p.health.last_latency_ms:
                score -= min(p.health.last_latency_ms / 20000, 0.5)
                why_list.append(f"-latency {p.health.last_latency_ms}ms")
        if p.health.rpm_limit:
            used = p.health.snapshot()["calls_last_minute"]
            headroom = max(0.0, 1 - used / p.health.rpm_limit)
            score += 0.5 * headroom
            why_list.append(f"+{0.5 * headroom:.2f} quota headroom")
        u = p.health.usage_probe() if p.health.usage_probe else None
        if u and p.health.rpd_limit:
            frac = u["calls_today"] / p.health.rpd_limit
            score += 0.5 * max(0.0, 1 - frac)
            why_list.append(f"+{0.5 * max(0.0, 1 - frac):.2f} daily headroom ({u['calls_today']}/{p.health.rpd_limit})")
            if frac >= 0.9:
                score -= 1.0
                why_list.append("-1 near daily cap")
        near_cap = bool(u and p.health.rpd_limit and u["calls_today"] / p.health.rpd_limit >= 0.9)
        if p.priority is not None and not near_cap:   # a preferred provider close to its daily cap yields to the others
            score += PREFER_BONUS - 10.0 * p.priority
            why_list.append(f"+{PREFER_BONUS - 10.0 * p.priority:.0f} preferred (MIE_PREFER #{p.priority + 1})")
        routing.scores[p.name] = score
        routing.reasons[p.name] = why_list
        routing.ranked.append(p)
    if not explicit:  # an explicit provider list keeps the caller's order
        routing.ranked.sort(key=lambda p: (-routing.scores[p.name], p.name))
    return routing
