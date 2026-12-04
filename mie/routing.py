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

ADAPTIVE_MIN_JUDGED = 5     # answers the judge must have rated (for this task kind) before it moves a provider
ADAPTIVE_FULL_JUDGED = 20   # ... and the number at which the effect reaches full strength
ADAPTIVE_MAX = 1.0          # largest adjustment either way: tags and headroom still matter, MIE_PREFER still wins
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


HIGH_THRESHOLD = 1.0
SCORE_CHARS = 20_000
STEP_WORDS = ("first,", "then ", "after that", "finally", "next,", "step 1", "step 2", "afterwards")
CONSTRAINT_WORDS = ("exactly", "must ", "at least", "at most", "no more than", "without using", "do not ", "don't ",
                    "only if", "unless", "each of", "every ")
LIST_ITEM = re.compile(r"^[ \t]*(?:\d{1,2}[.)]|[-*\u2022])\s+\S", re.M)


@dataclass
class Profile:
    kinds: list[str]
    complexity: str  # "low" | "high"
    est_tokens: int
    score: float = 0.0
    signals: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"kinds": self.kinds, "complexity": self.complexity, "est_tokens": self.est_tokens,
                "complexity_score": self.score, "complexity_signals": self.signals}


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


def complexity_score(text: str, kinds: list[str]) -> tuple[float, list[str]]:
    """Weighted evidence that a request is hard enough to deserve several models. Local rules, no model call.

    Any one of the original strong signals (long text, two task kinds, a design/proof word) reaches the threshold by
    itself; weaker signals (a multi-step list, several questions, many constraints) need to add up."""
    score, why = 0.0, []
    length = len(text)
    text = text[:SCORE_CHARS]   # the signals below are all visible in the first part; never scan unbounded text

    def add(points: float, label: str) -> None:
        nonlocal score
        score += points
        why.append(f"+{points:g} {label}")

    if length > 800:
        add(1.0, "long request")
    elif length > 400:
        add(0.5, "medium-length request")
    if len(kinds) >= 2:
        add(1.0, "several task kinds")
    if any(w in text for w in HIGH_COMPLEXITY):
        add(1.0, "design/proof wording")
    if len(LIST_ITEM.findall(text)) >= 3:
        add(0.5, "list of three or more items")
    if sum(text.count(w) for w in STEP_WORDS) >= 2:
        add(0.5, "sequence of steps")
    if text.count("?") >= 3:
        add(0.5, "several questions")
    if sum(text.count(w) for w in CONSTRAINT_WORDS) >= 3:
        add(0.5, "many constraints")
    if len(re.findall(r"\d\s*[-+*/^]\s*\d", text)) >= 3:
        add(0.5, "long calculation")
    return score, why


def classify(req: ChatRequest) -> Profile:
    text = " ".join(m.content for m in req.to_messages()).lower()
    kinds = [k for k, words in KINDS.items() if any(w in text for w in words)]
    if re.search(r"\d\s*[-+*/^=]\s*\d", text) and "reasoning" not in kinds:
        kinds.append("reasoning")
    score, why = complexity_score(text, kinds)
    return Profile(kinds or ["general"], "high" if score >= HIGH_THRESHOLD else "low", len(text) // 3, round(score, 2), why)


def headroom(p: Provider) -> float | None:
    """Smallest known fraction (0-1) of quota still free: local RPM window, local daily cap, and what the provider
    itself reported in its headers. None when nothing is known (an unlimited or unmetered provider)."""
    fracs = []
    if p.health.rpm_limit:
        fracs.append(1 - p.health.snapshot()["calls_last_minute"] / p.health.rpm_limit)
    u = p.health.usage_probe() if p.health.usage_probe else None
    if u and p.health.rpd_limit:
        fracs.append(1 - u["calls_today"] / p.health.rpd_limit)
    if (learned := p.health.learned_headroom()) is not None:
        fracs.append(learned)
    return max(0.0, min(fracs)) if fracs else None


def learned_skill(profile: Profile, providers: list[Provider]) -> dict[str, tuple[float, float]]:
    """name -> (mean judge score for this kind of task, confidence 0-1) for providers with enough judged answers.

    Only meaningful relative to the others (judges rate everyone high), so callers compare against the average."""
    out = {}
    for p in providers:
        if p.skill_probe is None:
            continue
        seen = [r for k in profile.kinds if (r := p.skill_probe(k)) and r[1] >= ADAPTIVE_MIN_JUDGED]
        if seen:
            out[p.name] = (sum(m for m, _ in seen) / len(seen), min(1.0, min(n for _, n in seen) / ADAPTIVE_FULL_JUDGED))
    return out


def rank(profile: Profile, providers: dict[str, Provider], req: ChatRequest) -> Routing:
    routing = Routing(profile)
    explicit = req.providers is not None
    names = req.providers if explicit else list(providers)
    need = profile.est_tokens + req.max_tokens
    skills = learned_skill(profile, [pr for n in dict.fromkeys(names) if (pr := providers.get(n))])
    skill_base = sum(m for m, _ in skills.values()) / len(skills) if len(skills) >= 2 else None   # one rater alone proves nothing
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
        if skill_base is not None and p.name in skills:
            mean, confidence = skills[p.name]
            adj = max(-ADAPTIVE_MAX, min(ADAPTIVE_MAX, (mean - skill_base) * 5)) * confidence   # 0.2 apart = full strength
            score += adj
            why_list.append(f"{adj:+.2f} judged {mean:.2f} vs average {skill_base:.2f} on past '{'/'.join(profile.kinds)}' tasks")
        if (learned := p.health.learned_headroom()) is not None:
            score += 0.5 * learned
            why_list.append(f"+{0.5 * learned:.2f} reported headroom ({learned:.0%} of the provider's own limit)")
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
