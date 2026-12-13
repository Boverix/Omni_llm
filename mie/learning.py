"""Learning from outcomes: which provider is dependable and good at which kind of task.

What is recorded (numbers and names only, see `outcomes_of`), per provider and task kind:

* `answered`  - it produced an answer (1) or ran out of tokens / returned nothing (0). Reliability.
* `judge`     - in a consensus run the judge rated its answer among the best (1) or below the best (0). Quality, relative:
                judges rate everybody high, so only the ranking among the answers is used, never the absolute score.
* `tool`      - arithmetic claims in its draft were all confirmed (1) or one was refuted (0) by the calculator. Quality,
                objective, therefore counted three times.

Estimate: a win rate per group, with old evidence fading (half-life 14 days) and shrunk toward the average of all rated
providers, so a provider with few outcomes is neither trusted nor condemned. Everything is relative to the other providers
and bounded: the total effect on ranking is at most `LEARNED_MAX`, far below `MIE_PREFER`.
"""
from __future__ import annotations

from dataclasses import dataclass

from mie.schemas import ChatResponse

SIGNAL_WEIGHT = {"answered": 1.0, "judge": 1.0, "tool": 3.0}
QUALITY, RELIABILITY = ("judge", "tool"), ("answered",)
JUDGE_KIND = "_judge"            # the role of judging is tracked like a task kind
HALF_LIFE_DAYS = 14.0
PRIOR = 5.0                      # pseudo-observations at the average: how strongly a new provider is pulled toward it
MIN_SEEN = 5.0                   # weighted outcomes needed before a provider's record counts at all
FULL_SEEN = 20.0                 # ... and the amount at which it counts fully
QUALITY_MAX, RELIABILITY_MAX = 2.0, 1.0
LEARNED_MAX = QUALITY_MAX + RELIABILITY_MAX
TRUNCATION_KINDS = frozenset({"truncated", "empty"})


def outcomes_of(resp: ChatResponse) -> list[tuple[str, str, str, int]]:
    """(provider, task kind, signal, good 0/1) for one response. Never any text."""
    if not resp.routing:
        return []
    kinds = resp.routing.get("profile", {}).get("kinds") or ["general"]
    out: list[tuple[str, str, str, int]] = []
    for r in resp.results:
        if r.ok:
            out += [(r.provider, k, "answered", 1) for k in kinds]
        elif r.error_kind in TRUNCATION_KINDS:      # a limit or an outage says nothing about the task: only these count
            out += [(r.provider, k, "answered", 0) for k in kinds]
    c = resp.consensus
    if c and c.get("method") == "judge":
        out += _judge_wins(c, kinds)
        decided = c.get("judge")
        out += [(a["provider"], JUDGE_KIND, "answered", int(a["provider"] == decided))
                for a in c.get("judge_attempts") or [] if isinstance(a.get("provider"), str)]
    for provider, counts in (resp.assurance or {}).get("per_answer", {}).items():   # independent checks of each competing answer
        out += [(provider, k, "tool", int(counts["refuted"] == 0)) for k in kinds]
    w = resp.workflow
    if w and w.get("tool_checks"):
        verdicts = [t.get("match") for t in w["tool_checks"] if t.get("match") is not None]
        drafter = next((s.get("provider") for s in w.get("stages") or [] if s.get("agent") == w.get("draft_agent") and s.get("ok")), None)
        if verdicts and drafter:
            out += [(drafter, k, "tool", int(all(verdicts))) for k in kinds]
    return out


def _judge_wins(c: dict, kinds: list[str]) -> list[tuple[str, str, str, int]]:
    means: dict[str, float] = {}
    for label, dims in (c.get("scores") or {}).items():
        provider, values = (c.get("labels") or {}).get(label), [v for v in dims.values() if isinstance(v, (int, float))]
        if provider and values and not (c.get("judge_is_participant") and provider == c.get("judge")):   # no self-rating
            means[provider] = sum(values) / len(values)
    if len(means) < 2 or len(set(means.values())) < 2:
        return []        # nothing to rank, or a tie that says nothing
    best = max(means.values())
    return [(p, k, "judge", int(m >= best - 1e-9)) for p, m in means.items() for k in kinds]


# -- estimating ---------------------------------------------------------------------
def aggregate(rows: list[tuple], now: float) -> dict[tuple[str, str], dict[str, tuple[float, float]]]:
    """Store rows (provider, kind, signal, day, good, total) -> (provider, kind) -> {"quality"|"reliability": (wins, seen)}.

    Each day's counts fade with age (half-life) and carry their signal's weight."""
    table: dict[tuple[str, str], dict[str, list[float]]] = {}
    for provider, kind, signal, day, good, total in rows:
        group = "reliability" if signal in RELIABILITY else "quality" if signal in QUALITY else None
        if group is None:
            continue
        w = SIGNAL_WEIGHT[signal] * 0.5 ** (max(0.0, now / 86400 - day - 0.5) / HALF_LIFE_DAYS)   # a day's outcomes count from its middle
        cell = table.setdefault((provider, kind), {}).setdefault(group, [0.0, 0.0])
        cell[0] += good * w
        cell[1] += total * w
    return {key: {g: (v[0], v[1]) for g, v in groups.items()} for key, groups in table.items()}


@dataclass(frozen=True)
class Estimate:
    rate: float          # shrunk win rate 0-1
    average: float       # the same for the average rated provider
    seen: float          # weighted outcomes behind it
    confidence: float    # 0-1, grows with `seen`


def estimate(kinds: list[str], providers: list, group: str) -> dict[str, Estimate]:
    """name -> Estimate for the providers that have a record for these task kinds (via `Provider.skill_probe`).

    Empty unless at least two providers are rated: one provider on its own has nothing to be compared with."""
    seen: dict[str, list[float]] = {}
    for p in providers:
        if p.skill_probe is None:
            continue
        for k in kinds:
            cell = (p.skill_probe(k) or {}).get(group)
            if cell:
                s = seen.setdefault(p.name, [0.0, 0.0])
                s[0] += cell[0]
                s[1] += cell[1]
    rated = {n: v for n, v in seen.items() if v[1] >= MIN_SEEN}
    if len(rated) < 2:
        return {}
    pooled = sum(v[0] for v in rated.values()) / sum(v[1] for v in rated.values())
    rates = {n: (v[0] + PRIOR * pooled) / (v[1] + PRIOR) for n, v in rated.items()}
    average = sum(rates.values()) / len(rates)
    return {n: Estimate(rates[n], average, rated[n][1], min(1.0, rated[n][1] / FULL_SEEN)) for n in rated}


def _clamp(x: float, limit: float) -> float:
    return max(-limit, min(limit, x))


def adjustment(q: Estimate | None, r: Estimate | None) -> tuple[float, list[str]]:
    """Ranking adjustment and its explanation: 0.2 above the average quality is worth the full QUALITY_MAX."""
    total, why = 0.0, []
    if q:
        adj = _clamp((q.rate - q.average) * 10, QUALITY_MAX) * q.confidence
        total += adj
        why.append(f"{adj:+.2f} quality {q.rate:.0%} vs average {q.average:.0%} ({q.seen:.0f} outcomes)")
    if r:
        adj = _clamp((r.rate - r.average) * 6, RELIABILITY_MAX) * r.confidence
        total += adj
        why.append(f"{adj:+.2f} reliability {r.rate:.0%} vs average {r.average:.0%} ({r.seen:.0f} outcomes)")
    return total, why


def bias(kinds: list[str], providers: list, group: str = "quality") -> dict[str, float]:
    """name -> how much better (+) or worse (-) than the average this provider has been, scaled by confidence.
    Used to order otherwise equal choices (drafter, judge); empty when nothing is learned."""
    return {n: (e.rate - e.average) * e.confidence for n, e in estimate(kinds, providers, group).items()}
