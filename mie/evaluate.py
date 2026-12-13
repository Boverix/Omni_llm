"""Evaluation harness: does routing/consensus beat the best single provider?

    python -m mie.evaluate --limit 20 --modes single,consensus,auto --yes

Runs the questions in eval/questions.jsonl against every configured provider alone (baseline)
and against the chosen orchestration modes, scoring answers with regexes. It makes REAL calls
against your free-tier quotas, so it prints an estimate first and asks for confirmation.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import random
import re
import sys
import time
from pathlib import Path

from mie import __version__
from mie.config import load_env_file
from mie.evalgen import generate
from mie.orchestrator import run_chat
from mie.providers.base import Provider
from mie.providers.registry import build_providers
from mie.recording import attach_cli_recording
from mie.smoke import check_provider
from mie.schemas import REVISE_WHEN, ChatRequest

DEFAULT_QUESTIONS = Path(__file__).resolve().parent.parent / "eval" / "questions.jsonl"
INSTRUCTION = "\n\nAnswer concisely. Put the final answer on the last line as 'ANSWER: <answer>'."


def load_questions(path: Path = DEFAULT_QUESTIONS, limit: int | None = None) -> list[dict]:
    qs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return qs[:limit] if limit else qs


def extract_answer(text: str | None) -> str:
    """Text after the last 'ANSWER:' marker, else the last non-empty line; markdown emphasis stripped."""
    if not text:
        return ""
    m = list(re.finditer(r"answer\s*:\s*", text, re.I))
    out = text[m[-1].end():] if m else next((ln for ln in reversed(text.splitlines()) if ln.strip()), "")
    return out.strip().replace("**", "").replace("`", "").strip()


def is_correct(text: str | None, expect: str) -> bool:
    return bool(re.search(expect, extract_answer(text), re.I))


async def _run_one(cfg: dict, q: dict, providers: dict[str, Provider], max_tokens: int = 512, grow: bool = False,
                   save_answers: bool = False) -> dict:
    req = ChatRequest(prompt=q["question"] + INSTRUCTION, temperature=0.0, max_tokens=max_tokens, grow=grow, **cfg["request"])
    start = time.monotonic()
    resp = await run_chat(req, providers)
    c, w = resp.consensus or {}, resp.workflow or {}
    judge_calls = c.get("judge_attempts", [])
    stages = w.get("stages") or []
    draft = stages[0].get("output") if w.get("name") in ("verify", "agents") and stages and stages[0].get("ok") else None
    truncated = sum(r.error_kind == "truncated" for r in resp.results) + sum(j.get("error_kind") == "truncated" for j in judge_calls)
    row = {"id": q["id"], "category": q["category"], "correct": is_correct(resp.answer, q["expect"]),
            "question": q["question"][:300], "gold": q.get("gold"), "unanswered_truncated": resp.answer is None and truncated > 0,
            "answered": resp.answer is not None, "calls": resp.calls, "tokens": resp.tokens, "mode": resp.mode,
            "latency_s": round(time.monotonic() - start, 2), "answer": extract_answer(resp.answer)[:120],
            # what actually happened inside the mode, so a result can be interpreted:
            "method": c.get("method"), "judge": c.get("judge"), "judge_participant": c.get("judge_is_participant"),
            "agreement": c.get("agreement"),
            "drafter": stages[0].get("provider") if draft else None,
            "draft": extract_answer(draft)[:120] if draft else None,
            "draft_correct": is_correct(draft, q["expect"]) if draft else None,       # was the draft right BEFORE review?
            "revision_sources": w.get("revision_sources", []), "revision_blocked": bool(w.get("revision_blocked")),
            "revised": bool(w.get("revised")), "unreviewed": any("unreviewed" in x for x in w.get("warnings", [])),
            "truncated": truncated,
            "failed_calls": sum(not r.ok for r in resp.results) + sum(not j.get("ok") for j in judge_calls),
            "warnings": [x[:120] for x in (c.get("warnings", []) + w.get("warnings", []))][:5]}
    if save_answers:   # lets --regrade re-score this run offline after a fix to the answer key, without spending quota
        row.update(expect=q["expect"], answer_full=(resp.answer or "")[:MAX_SAVED], draft_full=(draft or "")[:MAX_SAVED] if draft else None)
    return row


MULTI_MODES = ("consensus", "debate", "multi")
MAX_SAVED = 4000   # characters of a full answer kept per row with --save-answers


JUDGE_POLICIES = {"synth": "synthesize"}   # consensus:synth / debate:synth -> the judge rewrites instead of choosing


def parse_mode(spec: str) -> tuple[str, str | None]:
    """'verify:tool' -> ('verify', 'tool'); 'consensus:synth' -> ('consensus', 'synth').
    verify/agents take a revision policy (see workflows._revision_allowed); consensus/debate take a judge style."""
    mode, _, policy = spec.partition(":")
    if mode not in ("single", "multi", "consensus", "auto", "debate", "verify", "agents"):
        raise ValueError(f"unknown mode {mode!r}")
    if policy:
        allowed = REVISE_WHEN if mode in ("verify", "agents") else tuple(JUDGE_POLICIES) if mode in ("consensus", "debate") else ()
        if policy not in allowed:
            raise ValueError(f"{spec!r}: verify/agents accept {', '.join(REVISE_WHEN)}; consensus/debate accept {', '.join(JUDGE_POLICIES)}")
    return mode, policy or None


def configurations(providers: dict[str, Provider], modes: list[str], max_providers: int | None = None) -> list[dict]:
    cfgs = [{"name": f"single:{n}", "request": {"mode": "single", "providers": [n]}} for n in providers]
    for m in modes:
        if m == "multi-vote":
            continue
        mode, policy = parse_mode(m)
        req: dict = {"mode": mode}
        if policy in JUDGE_POLICIES:
            req["judge_style"] = JUDGE_POLICIES[policy]
        elif policy:
            req["revise_when"] = policy
        if max_providers and mode in MULTI_MODES:      # e.g. 2 answerers + a third provider left over as an independent judge
            req["max_providers"] = max_providers
        cfgs.append({"name": m, "request": req})
    return cfgs


def estimate_calls(cfgs: list[dict], n_providers: int, n_questions: int) -> int:
    per = 0
    for c in cfgs:
        mode = c["request"]["mode"]
        per += {"single": 1, "auto": 2, "consensus": min(3, n_providers) + 1,
                "verify": 4, "agents": 5, "debate": 3 * min(3, n_providers) + 1}.get(mode, 1)  # typical, not worst case
    return per * n_questions


AGREEMENT_BUCKETS = ("high (>=0.6)", 0.6), ("middle (0.3-0.6)", 0.3), ("low (<0.3)", 0.0)   # word overlap between the answers


def _diagnostics(rows: list[dict]) -> dict:
    """Counts of what happened inside each run. Tolerates rows from older reports that lack the newer fields."""
    n = len(rows)
    count = lambda key, value=True: sum(r.get(key) == value for r in rows)
    total = lambda key: sum(int(r.get(key) or 0) for r in rows)
    with_draft = [r for r in rows if r.get("draft_correct") is not None]
    revised = [r for r in with_draft if r.get("revised")]
    def split(group):
        return {"revised": len(group), "fixed": sum((not r["draft_correct"]) and r["correct"] for r in group),
                "broke": sum(r["draft_correct"] and not r["correct"] for r in group)}
    drafters: dict[str, int] = {}
    for r in with_draft:
        drafters[r.get("drafter") or "?"] = drafters.get(r.get("drafter") or "?", 0) + 1
    review = {"drafters": drafters, "drafts": len(with_draft), "drafts_right": sum(bool(r["draft_correct"]) for r in with_draft),
              "blocked": sum(bool(r.get("revision_blocked")) for r in with_draft), **split(revised),
              "on_tool": split([r for r in revised if "tool" in r.get("revision_sources", [])]),
              "on_opinion": split([r for r in revised if "tool" not in r.get("revision_sources", [])])}
    calibration = {name: [0, 0] for name, _ in AGREEMENT_BUCKETS}
    for r in rows:
        if isinstance(r.get("agreement"), (int, float)):
            cell = calibration[next(name for name, floor in AGREEMENT_BUCKETS if r["agreement"] >= floor)]
            cell[0] += 1
            cell[1] += bool(r["correct"])
    return {"calibration": {k: {"n": v[0], "correct": v[1]} for k, v in calibration.items() if v[0]},
            "review": review, "unanswered": sum(not r.get("answered", True) for r in rows),
            "unanswered_truncated": sum(bool(r.get("unanswered_truncated")) for r in rows),
            "judged": count("method", "judge"), "heuristic_fallbacks": count("method", "heuristic"),
            "single_response": count("method", "single-response"), "no_responders": count("method", "none"),
            "judge_participant": sum(bool(r.get("judge_participant")) for r in rows),
            "unreviewed": sum(bool(r.get("unreviewed")) for r in rows), "revised": sum(bool(r.get("revised")) for r in rows),
            "truncated_calls": total("truncated"), "failed_calls": total("failed_calls"),
            "tokens": total("tokens"), "tokens_per_question": round(total("tokens") / n) if n else 0}


async def evaluate(providers: dict[str, Provider], questions: list[dict], modes: list[str], delay: float = 0.0,
                   max_tokens: int = 512, repeat: int = 1, grow: bool = False, max_providers: int | None = None,
                   save_answers: bool = False, progress=None) -> dict:
    """Run every configuration over every question (`repeat` times: model answers vary between runs even at temperature 0)."""
    report = {}
    cfgs = configurations(providers, modes, max_providers)
    total = len(questions) * repeat
    for ci, cfg in enumerate(cfgs, 1):
        rows = []
        for rep in range(repeat):
            for q in questions:  # sequential: be gentle with free-tier rate limits
                qq = {**q, "id": f"{q['id']}#{rep + 1}"} if repeat > 1 else q
                rows.append(await _run_one(cfg, qq, providers, max_tokens, grow, save_answers))
                if progress:   # one short line per question: where we are, never any question or answer text
                    r = rows[-1]
                    progress(f"[{ci}/{len(cfgs)}] {cfg['name']}: {len(rows)}/{total} "
                             f"{'right' if r['correct'] else 'wrong' if r['answered'] else 'no answer'} ({r['latency_s']}s, {r['calls']} calls)")
                if delay:
                    await asyncio.sleep(delay)
        report[cfg["name"]] = _summarize(rows)
    return report


def _summarize(rows: list[dict]) -> dict:
    """One configuration's result block from its per-question rows (also used to re-score a saved run)."""
    n = len(rows)
    correct = sum(r["correct"] for r in rows)
    lo, hi = wilson(correct, n)
    return {
        "accuracy": round(correct / n, 3) if n else None, "ci95": [round(lo, 3), round(hi, 3)],
        "correct_when_answered": (round(correct / sum(r["answered"] for r in rows), 3)
                                  if sum(r["answered"] for r in rows) else None),
        "answered": sum(r["answered"] for r in rows), "questions": n,
        "calls": sum(r["calls"] for r in rows),
        "avg_latency_s": round(sum(r["latency_s"] for r in rows) / n, 2) if n else None,
        "by_category": {c: round(sum(r["correct"] for r in rows if r["category"] == c) /
                                 sum(1 for r in rows if r["category"] == c), 3)
                        for c in sorted({r["category"] for r in rows})},
        "diagnostics": _diagnostics(rows), "rows": rows,
    }


def regrade(report: dict, answer_key: dict[str, str] | None = None) -> tuple[dict, dict]:
    """Re-score a saved report (made with --save-answers) offline. `answer_key` maps question id -> corrected expected
    pattern; ids missing from it keep the pattern saved in the row. Returns (new report, {changed, regraded, skipped})."""
    out, stats = {}, {"changed": 0, "regraded": 0, "skipped": 0}
    for name, r in report.items():
        rows = []
        for row in r["rows"]:
            row = dict(row)
            if "answer_full" not in row:
                stats["skipped"] += 1
            else:
                expect = (answer_key or {}).get(str(row["id"]).split("#")[0], row["expect"])
                before = row["correct"]
                row["expect"], row["correct"] = expect, is_correct(row["answer_full"], expect)
                if row.get("draft_full") is not None:
                    row["draft_correct"] = is_correct(row["draft_full"], expect)
                stats["regraded"] += 1
                stats["changed"] += before != row["correct"]
            rows.append(row)
        out[name] = _summarize(rows)
    return out, stats


async def preflight(providers: dict[str, Provider], timeout: float = 25.0) -> tuple[dict[str, Provider], dict[str, str]]:
    """One tiny request per provider; drop the ones that would waste the run (auth/billing/model errors, or slower than
    `timeout`). Returns (usable providers, {name: reason it was dropped})."""
    usable: dict[str, Provider] = {}
    dropped: dict[str, str] = {}
    for name, p in providers.items():
        reason = p.health.unavailable_reason()          # cooling down after errors, or a daily cap (<NAME>_RPD) is used up
        if reason:
            dropped[name] = f"unavailable right now: {reason}"
            continue
        r = await check_provider(p, timeout, check_models=False, force_timeout=True)
        if r["chat_ok"]:
            usable[name] = p
        elif r["error_kind"] == "timeout":
            dropped[name] = f"no answer within {timeout:.0f} s (too slow for an evaluation)"
        else:
            dropped[name] = f"{r['error_kind']}: {r['hint']}"
    return usable, dropped


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson confidence interval for k successes out of n (sensible even at 0% and 100%)."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def sign_test_p(fixed: int, broke: int) -> float:
    """Exact two-sided sign test on the questions where two configs disagree: how likely is a split this uneven by chance?"""
    n = fixed + broke
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(fixed, broke) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired(report: dict, mode: str, baseline: str) -> dict:
    """Question-by-question comparison of one config against a baseline: the number that matters at small sample sizes."""
    base = {r["id"]: r["correct"] for r in report[baseline]["rows"]}
    fixed = broke = same_right = same_wrong = 0
    for r in report[mode]["rows"]:
        if r["id"] not in base:
            continue
        b, m = base[r["id"]], r["correct"]
        fixed += m and not b
        broke += b and not m
        same_right += m and b
        same_wrong += (not m) and (not b)
    return {"fixed": fixed, "broke": broke, "same_right": same_right, "same_wrong": same_wrong}


def _unanswered_lines(report: dict, max_tokens: int | None) -> list[str]:
    """Questions that got NO answer count as wrong, but that measures the token budget, not the model: say so."""
    out = []
    for name, r in report.items():
        d, n = r["diagnostics"], r["questions"]
        if d.get("unanswered"):
            cause = f"{d['unanswered_truncated']} of them ran out of tokens" if d["unanswered_truncated"] else "no provider answered"
            when = r.get("correct_when_answered")
            out.append(f"  {name}: {d['unanswered']}/{n} unanswered ({cause})" +
                       (f"; right on {when:.0%} of the questions it did answer" if when is not None else ""))
    total = sum(r["diagnostics"].get("unanswered_truncated", 0) for r in report.values())
    if total:
        at = f" at --max-tokens {max_tokens}" if max_tokens else ""
        out.append(f"  {total} answers were lost to the token limit{at}. They are counted as wrong, so this table partly measures how "
                   "much thinking room each model got. Raise --max-tokens (reasoning models often need 4096-8192) or keep "
                   "answer growth on (the default; --no-grow turns it off).")
    return out


def _question_for(row: dict) -> dict:
    """The question and gold answer behind a row. Reports written before rows carried them are regenerated from the id."""
    if row.get("question") and row.get("gold") is not None:
        return {"question": row["question"], "gold": row["gold"]}
    base = row["id"].split("#")[0]
    m = re.fullmatch(r"h(\d+)(?:L(\d))?-(\d+)", base)
    if m:
        seed, level, idx = int(m[1]), int(m[2] or 1), int(m[3])
        q = generate(idx, seed, level)[idx - 1]
        return {"question": q["question"], "gold": q["gold"]}
    for q in load_questions():
        if q["id"] == base:
            return {"question": q["question"], "gold": q.get("gold")}
    return {"question": "(question text not available)", "gold": None}


def explain(report: dict, only: str | None = None) -> str:
    """Question by question: where did each mode differ from the best single provider, and what did each answer?"""
    singles = {k: r for k, r in report.items() if k.startswith("single:") and r["accuracy"] is not None}
    if not singles:
        return "No single-provider results to compare against."
    best = max(singles, key=lambda k: (singles[k]["accuracy"], -singles[k]["calls"]))
    base = {r["id"]: r for r in report[best]["rows"]}
    out = [f"Comparing against {best} ({singles[best]['accuracy']:.0%}).  FIXED = mode right, {best} wrong.  BROKE = the reverse."]
    for name, r in report.items():
        if name.startswith("single:") or (only and not name.startswith(only)):
            continue
        diffs = [(row, base[row["id"]]) for row in r["rows"] if row["id"] in base and row["correct"] != base[row["id"]]["correct"]]
        out += ["", f"== {name}: {sum(d[0]['correct'] for d in diffs)} fixed, {sum(d[1]['correct'] for d in diffs)} broke"]
        for row, b in diffs:
            q = _question_for(row)
            flags = [f"revised" if row.get("revised") else None, f"judge={row.get('method')}" if row.get("method") else None,
                     "unreviewed draft" if row.get("unreviewed") else None, f"{row['truncated']} out of tokens" if row.get("truncated") else None,
                     f"{row['failed_calls']} failed calls" if row.get("failed_calls") else None]
            out += [f"{'FIXED' if row['correct'] else 'BROKE'}  {row['id']} [{row['category']}]",
                    f"    question: {q['question'].splitlines()[0][:150]}", f"    gold:     {q['gold']}",
                    f"    {best}: {b['answer']!r}  ({'right' if b['correct'] else 'wrong'}{'' if b['answered'] else ', unanswered'})",
                    f"    {name}: {row['answer']!r}  ({'right' if row['correct'] else 'wrong'}{'' if row['answered'] else ', unanswered'})"
                    + (f"   [{', '.join(f for f in flags if f)}]" if any(flags) else "")]
            if row.get("draft") is not None:
                out.append(f"    draft before review: {row['draft']!r} ({'right' if row.get('draft_correct') else 'wrong'})"
                           + (f"; revised because of: {', '.join(row.get('revision_sources', [])) or 'n/a'}" if row.get("revised") else "")
                           + ("; revision blocked by policy" if row.get("revision_blocked") else ""))
            for w in row.get("warnings", [])[:2]:
                out.append(f"    note: {w}")
    return "\n".join(out)


def _diagnostic_lines(report: dict) -> list[str]:
    """What happened INSIDE the multi-provider modes. Without this a 'consensus' number cannot be interpreted."""
    out = []
    for name, r in report.items():
        d, n = r["diagnostics"], r["questions"]
        if name.startswith("single:") or not n:
            continue
        bits = []
        if d["judged"] + d["heuristic_fallbacks"] + d["single_response"] + d["no_responders"]:
            bits.append(f"judge decided {d['judged']}/{n}, similarity fallback {d['heuristic_fallbacks']}, "
                        f"single answer {d['single_response']}, none {d['no_responders']}; judge also wrote an answer in {d['judge_participant']}")
        if name.startswith(("verify", "agents")) or d["revised"] or d["unreviewed"]:
            bits.append(f"revised {d['revised']}, unreviewed drafts {d['unreviewed']}")
        rv = d.get("review")
        if rv and rv["drafts"]:
            t, o = rv["on_tool"], rv["on_opinion"]
            who = ", ".join(f"{n} x{c}" for n, c in sorted(rv.get("drafters", {}).items()))
            bits.append(f"drafts written by {who}; right BEFORE review {rv['drafts_right']}/{rv['drafts']}; review fixed {rv['fixed']} and broke {rv['broke']} "
                        f"(net {rv['fixed'] - rv['broke']:+d}); on calculator evidence revised {t['revised']} (fixed {t['fixed']}, broke {t['broke']}); "
                        f"on reviewer opinion only revised {o['revised']} (fixed {o['fixed']}, broke {o['broke']})"
                        + (f"; policy blocked {rv['blocked']}" if rv["blocked"] else ""))
        if d.get("calibration"):
            bits.append("answers right by how much the models agreed: " + ", ".join(
                f"{k} {v['correct']}/{v['n']}" for k, v in d["calibration"].items()) + " (if the groups are about equally right, agreement tells you nothing)")
        if d["truncated_calls"] or d["failed_calls"]:
            bits.append(f"{d['failed_calls']} failed calls ({d['truncated_calls']} out of tokens)")
        bits.append(f"{d['tokens_per_question']} tokens/question")
        out.append(f"  {name}: " + "; ".join(bits))
        if d["heuristic_fallbacks"] or d["no_responders"]:
            out.append(f"    WARNING: {d['heuristic_fallbacks'] + d['no_responders']} answers were NOT judged. Those measure "
                       "'pick the most similar answer', not consensus. Fix the judge (python -m mie.smoke) before trusting this number.")
        if d["unreviewed"]:
            out.append(f"    WARNING: {d['unreviewed']} drafts were never reviewed (reviewers returned nothing usable).")
        if rv and rv["broke"] > rv["fixed"]:
            out.append(f"    WARNING: review made answers WORSE ({rv['broke']} right drafts overruled, {rv['fixed']} wrong ones repaired)."
                       " Try the stricter policies (--modes verify:agreement,verify:tool) and read --explain.")
    return out


def suggest(report: dict) -> list[str]:
    """Turn the single-provider results into settings: which provider to prefer and who should judge. A hint, not a verdict."""
    singles = {k[len("single:"):]: r for k, r in report.items() if k.startswith("single:") and r["accuracy"] is not None}
    if len(singles) < 2:
        return []
    order = sorted(singles, key=lambda n: (-singles[n]["accuracy"], singles[n]["calls"], singles[n]["avg_latency_s"] or 0, n))
    top, second = singles[order[0]], singles[order[1]]
    out = ["", "suggested from this run (single-provider accuracy, then fewer calls, then speed):",
           f"  MIE_PREFER={','.join(order)}", f"  JUDGE_PROVIDER={order[0]}"]
    if second["ci95"][1] >= top["ci95"][0] and second["accuracy"] >= top["accuracy"] - 0.2:
        out.append(f"  note: {order[0]} and {order[1]} are within each other's confidence interval; their order is a hint, not a finding.")
    return out + _route_suggestions(singles)


CATEGORY_KIND = {"code": "code", "math": "reasoning", "logic": "reasoning", "trap": "reasoning", "fact": "research"}
MIN_CATEGORY_N = 5     # fewer questions than this per provider and category say nothing about who is better
MIN_CATEGORY_GAP = 0.2


def _tags_setting(name: str) -> str:
    return "_".join(name.upper().split(":")) + "_TAGS"      # 'groq:strong' -> GROQ_STRONG_TAGS


def _route_suggestions(singles: dict) -> list[str]:
    """Which provider is clearly best at each kind of question, as `<NAME>_TAGS` routing hints. Only when the lead is large
    and the category has enough questions; a hint to try, not a finding (the best was picked after seeing the results)."""
    cats: dict[str, dict[str, tuple[int, int]]] = {}
    for name, r in singles.items():
        for row in r.get("rows", []):
            k, n = cats.setdefault(row["category"], {}).get(name, (0, 0))
            cats[row["category"]][name] = (k + bool(row["correct"]), n + 1)
    tags: dict[str, set[str]] = {}
    lines = []
    for cat, per in sorted(cats.items()):
        kind = CATEGORY_KIND.get(cat) or ("reasoning" if cat.startswith("hard-") else None)
        scored = sorted(((k / n, name, n) for name, (k, n) in per.items() if n >= MIN_CATEGORY_N), reverse=True)
        if not kind or len(scored) < 2 or scored[0][0] - scored[1][0] < MIN_CATEGORY_GAP:
            continue
        tags.setdefault(scored[0][1], set()).add(kind)
        lines.append(f"  {cat}: {scored[0][1]} {scored[0][0]:.0%} vs next {scored[1][1]} {scored[1][0]:.0%} (n={scored[0][2]})")
    if not tags:
        return []
    return (["", "clear category leaders among single providers (tags make routing prefer them for that kind of task):"] + lines
            + [f"  {_tags_setting(n)}={','.join(sorted(t))}" for n, t in sorted(tags.items())]
            + ["  These come from small samples: treat them as something to try, then re-check with --repeat."])


def _result_rows(report: dict) -> list[str]:
    lines = [f"{'config':<26}{'accuracy':>9}{'95% CI':>13}{'answered':>10}{'if answered':>13}{'calls':>7}{'avg s':>7}"]
    for name, r in sorted(report.items(), key=lambda kv: -(kv[1]["accuracy"] or 0)):
        lo, hi = r["ci95"]
        when = r.get("correct_when_answered")
        lines.append(f"{name:<26}{r['accuracy']:>9.1%}{f'{lo:.0%}-{hi:.0%}':>13}{r['answered']:>7}/{r['questions']:<3}"
                     f"{(f'{when:.0%}' if when is not None else '-'):>13}{r['calls']:>7}{r['avg_latency_s']:>7}")
    return lines


def _category_lines(report: dict) -> list[str]:
    cats = sorted({c for r in report.values() for c in r["by_category"]})
    if len(cats) < 2:
        return []
    lines = ["", "accuracy by category:", f"{'config':<26}" + "".join(f"{c[:11]:>12}" for c in cats)]
    for name, r in report.items():
        lines.append(f"{name:<26}" + "".join(f"{r['by_category'].get(c, float('nan')):>12.0%}" for c in cats))
    return lines


def _own_draft_lines(report: dict, singles: dict) -> list[str]:
    """verify/agents measured against the drafts THEY wrote: the fair test of a review step."""
    lines = []
    for k, r in report.items():
        rv = r["diagnostics"].get("review") if not k.startswith("single:") else None
        if not rv or not rv["drafts"]:
            continue
        drafters = rv.get("drafters", {})
        alone = [f"{d} alone {singles['single:' + d]['accuracy']:.0%}" for d in drafters if "single:" + d in singles]
        solo = f" ({', '.join(alone)})" if alone else ""
        lines.append(f"  {k} vs its OWN drafts from {', '.join(drafters)}{solo}: review fixed {rv['fixed']}, broke {rv['broke']} "
                     f"(net {rv['fixed'] - rv['broke']:+d}; sign test p={sign_test_p(rv['fixed'], rv['broke']):.2f}). This, not the line above, "
                     "is the fair test of a review step when the drafter is not the best provider.")
    return lines


def _comparison_lines(report: dict) -> list[str]:
    singles = {k: r for k, r in report.items() if k.startswith("single:") and r["accuracy"] is not None}
    if not singles:
        return []
    best = max(singles, key=lambda k: (singles[k]["accuracy"], -singles[k]["calls"]))
    n = singles[best]["questions"]
    lines = ["", f"vs the best single provider ({best}, {singles[best]['accuracy']:.0%}), question by question:"]
    for k, r in report.items():
        if k.startswith("single:") or r["accuracy"] is None:
            continue
        c = paired(report, k, best)
        per_q = r["calls"] / max(1, r["questions"])
        lines.append(f"  {k}: fixed {c['fixed']}, broke {c['broke']} (net {c['fixed'] - c['broke']:+d} of {n}; "
                     f"sign test p={sign_test_p(c['fixed'], c['broke']):.2f}); "
                     f"{per_q:.1f} calls/question vs {singles[best]['calls'] / max(1, n):.1f}")
    lines += _own_draft_lines(report, singles)
    lines.append(f"  With {n} questions one question is {100 / max(1, n):.1f} points. p is the chance of a split at least this uneven "
                 "if the mode made no real difference; below 0.05 is reasonable evidence, above 0.2 is noise. "
                 "'Best single' was picked after seeing these results, which favours the baseline.")
    if all(r["accuracy"] >= 0.98 for r in singles.values()):
        lines.append("  Every single provider is near 100%: this question set is too easy to compare anything. "
                     "Add --hard 30 (and --hard-level 2) for questions single models actually get wrong.")
    return lines


def format_table(report: dict, max_tokens: int | None = None) -> str:
    lines = _result_rows(report)
    for title, section in (("unanswered questions:", _unanswered_lines(report, max_tokens)),
                           ("inside the modes:", _diagnostic_lines(report))):
        if section:
            lines += ["", title] + section
    return "\n".join(lines + _category_lines(report) + _comparison_lines(report) + suggest(report))


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N questions of the file set")
    ap.add_argument("--sample", type=int, default=None, help="use N random questions from the file set (see --seed)")
    ap.add_argument("--categories", default="", help="file set only: comma list, e.g. logic,code,trap")
    ap.add_argument("--hard", type=int, default=0, help="add N generated hard questions (long arithmetic, calendar, letter "
                    "counting ...) with machine-computed answers")
    ap.add_argument("--hard-level", type=int, choices=(1, 2, 3), default=1,
                    help="difficulty of --hard questions: 1 original, 2 harder, 3 hardest (use when the best provider already scores ~90%%)")
    ap.add_argument("--hard-only", action="store_true", help="skip the file set; use only --hard questions")
    ap.add_argument("--seed", type=int, default=1, help="seed for --sample and --hard (same seed, same questions)")
    ap.add_argument("--modes", default="consensus,auto", help="comma list of modes to compare besides each provider alone, e.g. consensus,verify,debate,agents; verify and agents take a policy: verify:agreement, verify:tool (when may a review overrule the draft)")
    ap.add_argument("--max-providers", type=int, default=None, help="answerers per consensus/debate/multi run; with 2 of 3 providers the third can judge independently")
    ap.add_argument("--delay", type=float, default=0.0, help="seconds to wait between questions (rate limits)")
    ap.add_argument("--out", type=Path, default=Path("eval-report.json"))
    ap.add_argument("--yes", action="store_true", help="skip the quota confirmation")
    ap.add_argument("--providers", default="", help="comma list of providers to evaluate (default: all configured)")
    ap.add_argument("--no-preflight", action="store_true", help="do not pre-check providers (default drops failing or slow ones)")
    ap.add_argument("--preflight-timeout", type=float, default=25.0, help="seconds a provider may take for the pre-check")
    ap.add_argument("--no-record", action="store_true", help="do not record these requests in the usage database (MIE_DB)")
    ap.add_argument("--repeat", type=int, default=1, help="run the whole set N times (1-5); answers vary between runs")
    ap.add_argument("--no-grow", action="store_true", help="do not retry once with more tokens when a model runs out before answering")
    ap.add_argument("--explain", type=Path, metavar="REPORT", help="show, per question, what each mode fixed or broke in a saved report, then exit")
    ap.add_argument("--save-answers", action="store_true", help="keep each full answer and its answer key in the report so --regrade can re-score it offline")
    ap.add_argument("--regrade", type=Path, metavar="REPORT", help="re-score a report saved with --save-answers against the CURRENT question files (no provider calls), then exit")
    ap.add_argument("--only", default="", help="with --explain: only configs starting with this (e.g. verify)")
    ap.add_argument("--max-tokens", type=int, default=512, help="reply budget; reasoning models may need 1024 or more")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = _build_parser().parse_args(argv)
    if a.explain:                     # offline: reads a saved report, needs no providers
        try:
            print(explain(json.loads(a.explain.read_text()), a.only or None))
        except (OSError, ValueError, KeyError) as e:
            print(f"cannot read {a.explain}: {e}", file=sys.stderr)
            return 2
        return 0
    if a.regrade:
        return _regrade_cli(a)
    if not 1 <= a.repeat <= 5:
        print("--repeat must be between 1 and 5", file=sys.stderr)
        return 2

    print(f"MIE {__version__} evaluation")
    load_env_file(os.environ.get("MIE_ENV_FILE", ".env"))
    providers = build_providers()
    if not providers:
        print("No providers configured (see .env.example).", file=sys.stderr)
        return 2
    recording = attach_cli_recording(providers, dict(os.environ), a.no_record)
    try:
        return _run(a, providers)
    finally:
        if recording:
            recording.detach()


def _question_list(a: argparse.Namespace) -> list[dict]:
    """The questions selected by the command-line flags (file set, sampling, generated hard ones)."""
    questions = [] if a.hard_only else load_questions(a.questions)
    if a.categories:
        keep = {c for c in a.categories.split(",") if c}
        questions = [q for q in questions if q["category"] in keep]
    if a.sample:
        questions = random.Random(a.seed).sample(questions, min(a.sample, len(questions)))
    elif a.limit:
        questions = questions[:a.limit]
    if a.hard:
        questions += generate(a.hard, a.seed, a.hard_level)
    return questions


def _regrade_cli(a: argparse.Namespace) -> int:
    try:
        report = json.loads(a.regrade.read_text())
        key = {q["id"]: q["expect"] for q in load_questions(a.questions)}
        if a.hard:
            key.update({q["id"]: q["expect"] for q in generate(a.hard, a.seed, a.hard_level)})
        new, stats = regrade(report, key)
    except (OSError, ValueError, KeyError) as e:
        print(f"cannot regrade {a.regrade}: {e}", file=sys.stderr)
        return 2
    if not stats["regraded"]:
        print("This report has no saved answers: run the evaluation with --save-answers first.", file=sys.stderr)
        return 2
    a.out.write_text(json.dumps(new, indent=1))
    print(format_table(new, a.max_tokens))
    print(f"Regraded {stats['regraded']} answers against the current answer key ({stats['changed']} changed, "
          f"{stats['skipped']} without saved answers). Written to {a.out}")
    return 0


def _run(a: argparse.Namespace, providers: dict[str, Provider]) -> int:
    wanted = [n for n in a.providers.split(",") if n]
    unknown = [n for n in wanted if n not in providers]
    if unknown:
        print(f"Not configured: {', '.join(unknown)}", file=sys.stderr)
        return 2
    if wanted:
        providers = {n: providers[n] for n in wanted}
    if not a.no_preflight:
        print(f"Pre-check: 1 small request per provider ({len(providers)}) ...")
        providers, dropped = asyncio.run(preflight(providers, a.preflight_timeout))
        for name, why in dropped.items():
            print(f"  skipping {name}: {why}")
        if not providers:
            print("No provider passed the pre-check; fix them with python -m mie.smoke.", file=sys.stderr)
            return 2
    questions = _question_list(a)
    if not questions:
        print("No questions selected.", file=sys.stderr)
        return 2
    modes = [m for m in a.modes.split(",") if m]
    try:
        configurations({}, modes)
    except ValueError as e:
        print(f"--modes: {e}", file=sys.stderr)
        return 2
    if len(providers) < 2 and any(m in ("consensus", "debate", "verify", "agents", "auto") for m in modes):
        print(f"Note: only {len(providers)} provider(s) usable, so multi-provider modes cannot show a real comparison.")
    cfgs = configurations(providers, modes, a.max_providers)
    est = estimate_calls(cfgs, len(providers), len(questions) * a.repeat)
    print(f"{len(questions)} questions x {a.repeat} run(s) x {len(providers)} providers + modes {modes}: about {est} provider calls.")
    if not a.yes and input("This uses your free-tier quota. Continue? [y/N] ").strip().lower() != "y":
        return 1
    pkg_logger = logging.getLogger("mie")
    old_level = pkg_logger.level
    pkg_logger.setLevel(logging.ERROR)    # one warning per failed attempt would bury the table; the report counts them instead
    try:
        report = asyncio.run(evaluate(providers, questions, modes, a.delay, a.max_tokens, a.repeat, grow=not a.no_grow,
                                      max_providers=a.max_providers, save_answers=a.save_answers,
                                      progress=lambda line: print(line, file=sys.stderr, flush=True)))
    finally:
        pkg_logger.setLevel(old_level)
    a.out.write_text(json.dumps(report, indent=1))
    print(format_table(report, a.max_tokens))
    print(f"Details: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
