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
from mie.schemas import ChatRequest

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


async def _run_one(cfg: dict, q: dict, providers: dict[str, Provider], max_tokens: int = 512) -> dict:
    req = ChatRequest(prompt=q["question"] + INSTRUCTION, temperature=0.0, max_tokens=max_tokens, **cfg["request"])
    start = time.monotonic()
    resp = await run_chat(req, providers)
    c, w = resp.consensus or {}, resp.workflow or {}
    judge_calls = c.get("judge_attempts", [])
    return {"id": q["id"], "category": q["category"], "correct": is_correct(resp.answer, q["expect"]),
            "answered": resp.answer is not None, "calls": resp.calls, "tokens": resp.tokens, "mode": resp.mode,
            "latency_s": round(time.monotonic() - start, 2), "answer": extract_answer(resp.answer)[:120],
            # what actually happened inside the mode, so a result can be interpreted:
            "method": c.get("method"), "judge": c.get("judge"), "judge_participant": c.get("judge_is_participant"),
            "revised": bool(w.get("revised")), "unreviewed": any("unreviewed" in x for x in w.get("warnings", [])),
            "truncated": sum(r.error_kind == "truncated" for r in resp.results) + sum(j.get("error_kind") == "truncated" for j in judge_calls),
            "failed_calls": sum(not r.ok for r in resp.results) + sum(not j.get("ok") for j in judge_calls),
            "warnings": [x[:120] for x in (c.get("warnings", []) + w.get("warnings", []))][:5]}


def configurations(providers: dict[str, Provider], modes: list[str]) -> list[dict]:
    cfgs = [{"name": f"single:{n}", "request": {"mode": "single", "providers": [n]}} for n in providers]
    for m in modes:
        if m == "multi-vote":
            continue
        cfgs.append({"name": m, "request": {"mode": m}})
    return cfgs


def estimate_calls(cfgs: list[dict], n_providers: int, n_questions: int) -> int:
    per = 0
    for c in cfgs:
        mode = c["request"]["mode"]
        per += {"single": 1, "auto": 2, "consensus": min(3, n_providers) + 1,
                "verify": 4, "agents": 5, "debate": 3 * min(3, n_providers) + 1}.get(mode, 1)  # typical, not worst case
    return per * n_questions


def _diagnostics(rows: list[dict]) -> dict:
    """Counts of what happened inside each run. Tolerates rows from older reports that lack the newer fields."""
    n = len(rows)
    count = lambda key, value=True: sum(r.get(key) == value for r in rows)
    total = lambda key: sum(int(r.get(key) or 0) for r in rows)
    return {"judged": count("method", "judge"), "heuristic_fallbacks": count("method", "heuristic"),
            "single_response": count("method", "single-response"), "no_responders": count("method", "none"),
            "judge_participant": sum(bool(r.get("judge_participant")) for r in rows),
            "unreviewed": sum(bool(r.get("unreviewed")) for r in rows), "revised": sum(bool(r.get("revised")) for r in rows),
            "truncated_calls": total("truncated"), "failed_calls": total("failed_calls"),
            "tokens": total("tokens"), "tokens_per_question": round(total("tokens") / n) if n else 0}


async def evaluate(providers: dict[str, Provider], questions: list[dict], modes: list[str], delay: float = 0.0,
                   max_tokens: int = 512, repeat: int = 1) -> dict:
    """Run every configuration over every question (`repeat` times: model answers vary between runs even at temperature 0)."""
    report = {}
    for cfg in configurations(providers, modes):
        rows = []
        for rep in range(repeat):
            for q in questions:  # sequential: be gentle with free-tier rate limits
                qq = {**q, "id": f"{q['id']}#{rep + 1}"} if repeat > 1 else q
                rows.append(await _run_one(cfg, qq, providers, max_tokens))
                if delay:
                    await asyncio.sleep(delay)
        n = len(rows)
        correct = sum(r["correct"] for r in rows)
        lo, hi = wilson(correct, n)
        report[cfg["name"]] = {
            "accuracy": round(correct / n, 3) if n else None, "ci95": [round(lo, 3), round(hi, 3)],
            "answered": sum(r["answered"] for r in rows), "questions": n,
            "calls": sum(r["calls"] for r in rows),
            "avg_latency_s": round(sum(r["latency_s"] for r in rows) / n, 2) if n else None,
            "by_category": {c: round(sum(r["correct"] for r in rows if r["category"] == c) /
                                     sum(1 for r in rows if r["category"] == c), 3)
                            for c in sorted({r["category"] for r in rows})},
            "diagnostics": _diagnostics(rows), "rows": rows,
        }
    return report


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
        if d["truncated_calls"] or d["failed_calls"]:
            bits.append(f"{d['failed_calls']} failed calls ({d['truncated_calls']} out of tokens)")
        bits.append(f"{d['tokens_per_question']} tokens/question")
        out.append(f"  {name}: " + "; ".join(bits))
        if d["heuristic_fallbacks"] or d["no_responders"]:
            out.append(f"    WARNING: {d['heuristic_fallbacks'] + d['no_responders']} answers were NOT judged. Those measure "
                       "'pick the most similar answer', not consensus. Fix the judge (python -m mie.smoke) before trusting this number.")
        if d["unreviewed"]:
            out.append(f"    WARNING: {d['unreviewed']} drafts were never reviewed (reviewers returned nothing usable).")
    return out


def format_table(report: dict) -> str:
    lines = [f"{'config':<26}{'accuracy':>9}{'95% CI':>13}{'answered':>10}{'calls':>7}{'avg s':>7}"]
    for name, r in sorted(report.items(), key=lambda kv: -(kv[1]["accuracy"] or 0)):
        lo, hi = r["ci95"]
        lines.append(f"{name:<26}{r['accuracy']:>9.1%}{f'{lo:.0%}-{hi:.0%}':>13}{r['answered']:>7}/{r['questions']:<3}{r['calls']:>7}{r['avg_latency_s']:>7}")
    diag = _diagnostic_lines(report)
    if diag:
        lines += ["", "inside the modes:"] + diag
    singles = {k: r for k, r in report.items() if k.startswith("single:") and r["accuracy"] is not None}
    cats = sorted({c for r in report.values() for c in r["by_category"]})
    if len(cats) > 1:
        lines.append("")
        lines.append("accuracy by category:")
        lines.append(f"{'config':<26}" + "".join(f"{c[:11]:>12}" for c in cats))
        for name, r in report.items():
            lines.append(f"{name:<26}" + "".join(f"{r['by_category'].get(c, float('nan')):>12.0%}" for c in cats))
    if singles:
        best = max(singles, key=lambda k: (singles[k]["accuracy"], -singles[k]["calls"]))
        n = singles[best]["questions"]
        lines.append("")
        lines.append(f"vs the best single provider ({best}, {singles[best]['accuracy']:.0%}), question by question:")
        for k, r in report.items():
            if k.startswith("single:") or r["accuracy"] is None:
                continue
            c = paired(report, k, best)
            per_q = r["calls"] / max(1, r["questions"])
            lines.append(f"  {k}: fixed {c['fixed']}, broke {c['broke']} (net {c['fixed'] - c['broke']:+d} of {n}; "
                         f"sign test p={sign_test_p(c['fixed'], c['broke']):.2f}); "
                         f"{per_q:.1f} calls/question vs {singles[best]['calls'] / max(1, n):.1f}")
        lines.append(f"  With {n} questions one question is {100 / max(1, n):.1f} points. p is the chance of a split at least this uneven "
                     "if the mode made no real difference; below 0.05 is reasonable evidence, above 0.2 is noise. "
                     f"'Best single' was picked after seeing these results, which favours the baseline.")
        if all(r["accuracy"] >= 0.98 for r in singles.values()):
            lines.append("  Every single provider is near 100%: this question set is too easy to compare anything. "
                         "Add --hard 30 for questions single models actually get wrong.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N questions of the file set")
    ap.add_argument("--sample", type=int, default=None, help="use N random questions from the file set (see --seed)")
    ap.add_argument("--categories", default="", help="file set only: comma list, e.g. logic,code,trap")
    ap.add_argument("--hard", type=int, default=0, help="add N generated hard questions (long arithmetic, calendar, letter "
                    "counting ...) with machine-computed answers")
    ap.add_argument("--hard-only", action="store_true", help="skip the file set; use only --hard questions")
    ap.add_argument("--seed", type=int, default=1, help="seed for --sample and --hard (same seed, same questions)")
    ap.add_argument("--modes", default="consensus,auto", help="comma list of modes to compare besides each provider alone, e.g. consensus,verify,debate,agents")
    ap.add_argument("--delay", type=float, default=0.0, help="seconds to wait between questions (rate limits)")
    ap.add_argument("--out", type=Path, default=Path("eval-report.json"))
    ap.add_argument("--yes", action="store_true", help="skip the quota confirmation")
    ap.add_argument("--providers", default="", help="comma list of providers to evaluate (default: all configured)")
    ap.add_argument("--no-preflight", action="store_true", help="do not pre-check providers (default drops failing or slow ones)")
    ap.add_argument("--preflight-timeout", type=float, default=25.0, help="seconds a provider may take for the pre-check")
    ap.add_argument("--no-record", action="store_true", help="do not record these requests in the usage database (MIE_DB)")
    ap.add_argument("--repeat", type=int, default=1, help="run the whole set N times (1-5); answers vary between runs")
    ap.add_argument("--max-tokens", type=int, default=512, help="reply budget; reasoning models may need 1024 or more")
    a = ap.parse_args(argv)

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
    questions = [] if a.hard_only else load_questions(a.questions)
    if a.categories:
        keep = {c for c in a.categories.split(",") if c}
        questions = [q for q in questions if q["category"] in keep]
    if a.sample:
        questions = random.Random(a.seed).sample(questions, min(a.sample, len(questions)))
    elif a.limit:
        questions = questions[:a.limit]
    if a.hard:
        questions += generate(a.hard, a.seed)
    if not questions:
        print("No questions selected.", file=sys.stderr)
        return 2
    modes = [m for m in a.modes.split(",") if m]
    if len(providers) < 2 and any(m in ("consensus", "debate", "verify", "agents", "auto") for m in modes):
        print(f"Note: only {len(providers)} provider(s) usable, so multi-provider modes cannot show a real comparison.")
    est = estimate_calls(configurations(providers, modes), len(providers), len(questions) * a.repeat)
    print(f"{len(questions)} questions x {a.repeat} run(s) x {len(providers)} providers + modes {modes}: about {est} provider calls.")
    if not a.yes and input("This uses your free-tier quota. Continue? [y/N] ").strip().lower() != "y":
        return 1
    report = asyncio.run(evaluate(providers, questions, modes, a.delay, a.max_tokens, a.repeat))
    a.out.write_text(json.dumps(report, indent=1))
    print(format_table(report))
    print(f"Details: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
