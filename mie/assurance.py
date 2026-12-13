"""What can honestly be said about an answer, as separate measurements that are never merged into one score.

* agreement   - how alike the answers are (word overlap). It says nothing about whether they are right.
* correctness - only what independent, deterministic checks (mie/verifiers.py) confirmed or refuted. Everything they did not
                look at is unverified, however many models agree.
* evidence    - what the consensus judge found: how well supported each answer was and how many claims lacked support.
* consistency - contradictions between the answers, and how many the judge resolved.

Calibration (does high agreement go with being right?) cannot be read off one answer: `python -m mie.evaluate` measures it
against a known answer key.
"""
from __future__ import annotations

from mie.schemas import ChatRequest, ChatResponse
from mie.verifiers import CONFIRMED, INCONCLUSIVE, REFUTED, Check, Context, run_checks

MAX_ANSWERS_CHECKED = 6
WORKFLOW_MODES = ("verify", "agents", "debate")


def _counts(checks: list[Check]) -> dict:
    strong = [c for c in checks if not (c.weak and c.status == CONFIRMED)]
    return {"confirmed": sum(c.status == CONFIRMED and not c.weak for c in checks),
            "refuted": sum(c.status == REFUTED for c in checks),
            "inconclusive": sum(c.status == INCONCLUSIVE for c in checks),
            "weak": len(checks) - len(strong)}


def build(req: ChatRequest, resp: ChatResponse) -> dict:
    ctx = Context(json_schema=req.json_schema)
    checks = run_checks(resp.answer, ctx)
    n = _counts(checks)
    if n["refuted"]:
        status, note = "refuted", "at least one checked claim is wrong; the answer should not be relied on as it stands"
    elif n["confirmed"]:
        status, note = "partly verified", "only the claims listed below were checked; the rest of the answer is unverified"
    else:
        status, note = "unverified", "no independent check applied to this answer; agreement between models is not a check"
    out: dict = {"correctness": {"status": status, "note": note, **n, "checks": [c.to_dict() for c in checks]}}

    per_answer: dict[str, dict] = {}
    if resp.mode not in WORKFLOW_MODES:       # a workflow's replies are reviews and drafts, not competing answers
        for r in [r for r in resp.results if r.ok][:MAX_ANSWERS_CHECKED]:
            counts = _counts(run_checks(r.text, ctx))
            if counts["confirmed"] or counts["refuted"]:
                per_answer[r.provider] = {"confirmed": counts["confirmed"], "refuted": counts["refuted"]}
    if per_answer:
        out["per_answer"] = per_answer

    c = resp.consensus
    if c and c.get("agreement") is not None:
        out["agreement"] = {"lexical_overlap": c["agreement"], "note": "how alike the answers are; not evidence that they are right"}
    if c and c.get("method") == "judge":
        scores = [d["evidence"] for d in (c.get("scores") or {}).values() if isinstance(d.get("evidence"), (int, float))]
        out["evidence"] = {"judge_evidence_score": round(sum(scores) / len(scores), 1) if scores else None,
                           "unsupported_claims": len(c.get("unsupported_claims") or []),
                           "note": "the judge's opinion of how well the answers were supported, out of 10; a model's view, not a source check"}
        contradictions = c.get("contradictions") or []
        out["consistency"] = {"contradictions": len(contradictions), "unresolved": sum(not x.get("resolved") for x in contradictions)}
        out["uncertainties_listed"] = len(c.get("uncertainties") or [])
    elif c and c.get("method") in ("heuristic", "single-response"):
        out["evidence"] = {"judge_evidence_score": None, "unsupported_claims": None,
                           "note": "no judge assessed these answers (method: %s)" % c["method"]}
    return out
