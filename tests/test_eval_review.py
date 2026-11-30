import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mie import evaluate as ev
from mie.evalgen import generate
from tests.helpers import FakeProvider, FakeUpstream

QS = generate(4, 1)


def scripted(draft_right=True, critic="major", synth_right=False, checks=None):
    """A provider that plays every agent role. Reviewers raise `critic`; the synthesis agent answers right or wrong on purpose."""
    def reply(messages):
        role = messages[0].content.split("\n")[0]
        text = " ".join(m.content for m in messages)
        q = next(q for q in QS if q["question"] in text)
        if role == "ROLE: verification":
            return json.dumps({"verdict": "pass", "issues": [], "checks": checks(q) if checks else [], "notes": ""})
        if role == "ROLE: critic":
            return json.dumps({"severity": critic, "weaknesses": ["w"], "missing": []})
        if role == "ROLE: synthesis":
            return json.dumps({"final_answer": f"ANSWER: {q['gold'] if synth_right else 'WRONG'}", "changes": [], "open_issues": []})
        return f"ANSWER: {q['gold'] if draft_right else 'WRONG'}"
    return {n: FakeProvider(n, text=reply) for n in "abc"}


class ModeSpecTests(unittest.TestCase):
    def test_parse_mode(self):
        self.assertEqual(ev.parse_mode("verify"), ("verify", None))
        self.assertEqual(ev.parse_mode("verify:tool"), ("verify", "tool"))
        self.assertEqual(ev.parse_mode("agents:agreement"), ("agents", "agreement"))
        for bad in ("verify:bogus", "consensus:tool", "single:any", "nope", "debate:agreement"):
            with self.assertRaises(ValueError, msg=bad):
                ev.parse_mode(bad)

    def test_configurations(self):
        cfgs = {c["name"]: c["request"] for c in ev.configurations({"a": 1, "b": 2}, ["verify:tool", "consensus", "verify"], max_providers=2)}
        self.assertEqual(cfgs["verify:tool"], {"mode": "verify", "revise_when": "tool"})
        self.assertEqual(cfgs["consensus"], {"mode": "consensus", "max_providers": 2})
        self.assertEqual(cfgs["verify"], {"mode": "verify"})                      # max_providers does not apply to pipelines
        self.assertEqual(cfgs["single:a"], {"mode": "single", "providers": ["a"]})


class ReviewAnalyticsTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_review_that_overrules_right_drafts_is_measured_and_called_out(self):
        rep = await ev.evaluate(scripted(draft_right=True, critic="major", synth_right=False), QS, ["verify"])
        rv = rep["verify"]["diagnostics"]["review"]
        self.assertEqual((rv["drafts"], rv["drafts_right"], rv["revised"], rv["fixed"], rv["broke"]), (4, 4, 4, 0, 4))
        self.assertEqual((rv["on_opinion"]["revised"], rv["on_opinion"]["broke"], rv["on_tool"]["revised"]), (4, 4, 0))
        self.assertEqual(rep["verify"]["accuracy"], 0.0)
        text = ev.format_table(rep)
        self.assertIn("right BEFORE review 4/4; review fixed 0 and broke 4 (net -4)", text)
        self.assertIn("on reviewer opinion only revised 4 (fixed 0, broke 4)", text)
        self.assertIn("review made answers WORSE", text)

    async def test_review_is_compared_with_its_own_drafter_not_only_with_the_best_provider(self):
        # the drafter is the alphabetically first provider ("a"), which is weak; "z" is strong. Review repairs a's drafts.
        qs = QS
        gold = {q["question"]: q["gold"] for q in qs}
        def reply(strength):
            def f(messages):
                role = messages[0].content.split("\n")[0]
                text = " ".join(m.content for m in messages)
                q = next(q for q in qs if q["question"] in text)
                if role == "ROLE: verification":
                    return json.dumps({"verdict": "pass", "issues": [], "checks": [{"expression": "1+1", "claimed": "3"}], "notes": ""})
                if role == "ROLE: critic":
                    return json.dumps({"severity": "none", "weaknesses": [], "missing": []})
                if role == "ROLE: synthesis":
                    return json.dumps({"final_answer": f"ANSWER: {gold[q['question']]}", "changes": [], "open_issues": []})
                return f"ANSWER: {gold[q['question']] if strength else 'wrong'}"
            return f
        providers = {"a": FakeProvider("a", text=reply(False)), "b": FakeProvider("b", text=reply(True)), "z": FakeProvider("z", text=reply(True))}
        rep = await ev.evaluate(providers, qs, ["verify"])
        rv = rep["verify"]["diagnostics"]["review"]
        self.assertEqual(rv["drafters"], {"a": 4})
        self.assertEqual((rep["single:a"]["accuracy"], rep["single:z"]["accuracy"], rep["verify"]["accuracy"]), (0.0, 1.0, 1.0))
        text = ev.format_table(rep)
        self.assertIn("drafts written by a x4", text)
        self.assertIn("verify vs its OWN drafts from a (a alone 0%): review fixed 4, broke 0 (net +4; sign test p=0.12)", text)
        self.assertEqual(rep["verify"]["rows"][0]["drafter"], "a")

    async def test_calculator_evidence_that_repairs_wrong_drafts_is_credited_separately(self):
        checks = lambda q: [{"expression": "1+1", "claimed": "3"}]               # always a mismatch: ground truth says 2
        rep = await ev.evaluate(scripted(draft_right=False, critic="none", synth_right=True, checks=checks), QS, ["verify"])
        rv = rep["verify"]["diagnostics"]["review"]
        self.assertEqual((rv["drafts_right"], rv["fixed"], rv["broke"]), (0, 4, 0))
        self.assertEqual((rv["on_tool"]["revised"], rv["on_tool"]["fixed"], rv["on_opinion"]["revised"]), (4, 4, 0))
        self.assertEqual(rep["verify"]["accuracy"], 1.0)
        self.assertNotIn("WORSE", ev.format_table(rep))

    async def test_the_strict_policy_protects_right_drafts_and_says_so(self):
        rep = await ev.evaluate(scripted(draft_right=True, critic="major", synth_right=False), QS, ["verify", "verify:tool"])
        self.assertEqual((rep["verify"]["accuracy"], rep["verify:tool"]["accuracy"]), (0.0, 1.0))
        rv = rep["verify:tool"]["diagnostics"]["review"]
        self.assertEqual((rv["revised"], rv["blocked"]), (0, 4))
        self.assertIn("policy blocked 4", ev.format_table(rep))
        row = rep["verify:tool"]["rows"][0]
        self.assertEqual((row["revision_blocked"], row["revised"], row["draft_correct"], row["correct"]), (True, False, True, True))

    async def test_explain_shows_the_draft_and_why_it_was_overruled(self):
        providers = scripted(draft_right=True, critic="major", synth_right=False)
        providers["solo"] = FakeProvider("solo", text=lambda m: "ANSWER: " + next(q["gold"] for q in QS if q["question"] in m[-1].content))
        rep = await ev.evaluate(providers, QS, ["verify"])
        text = ev.explain(rep, only="verify")
        self.assertIn("draft before review:", text)
        self.assertIn("(right); revised because of: critic", text)

    async def test_rows_from_reports_without_review_fields_still_summarise(self):
        old = [{"id": "q1", "category": "x", "correct": True, "answered": True, "calls": 1, "latency_s": 1.0, "answer": ""}]
        self.assertEqual(ev._diagnostics(old)["review"]["drafts"], 0)


class IndependentJudgeTests(unittest.IsolatedAsyncioTestCase):
    async def test_max_providers_leaves_a_provider_free_to_judge_independently(self):
        verdict = json.dumps({"final_answer": "ANSWER: 1", "agreements": [], "contradictions": [], "unsupported_claims": [], "scores": {}, "uncertainties": []})
        text = lambda m: verdict if "impartial evaluator" in m[0].content else "ANSWER: 1"
        providers = {n: FakeProvider(n, text=text) for n in "abc"}
        everyone = await ev.evaluate(providers, QS[:2], ["consensus"])
        independent = await ev.evaluate(providers, QS[:2], ["consensus"], max_providers=2)
        self.assertEqual(everyone["consensus"]["diagnostics"]["judge_participant"], 2)       # every question: the judge also answered
        self.assertEqual(independent["consensus"]["diagnostics"]["judge_participant"], 0)    # now the judge never saw its own answer
        self.assertEqual(independent["consensus"]["diagnostics"]["judged"], 2)


class CliTests(unittest.TestCase):
    def setUp(self):
        self.up = FakeUpstream()
        self.addCleanup(self.up.close)
        self.up.json(200, {"choices": [{"message": {"content": "ANSWER: 1"}}]})
        self.env = {"MIE_ENV_FILE": "/nonexistent", "MIE_DB": "off", "GEMINI_API_KEY": "k", "GEMINI_MODEL": "m", "GEMINI_BASE_URL": self.up.url}

    def test_bad_modes_are_rejected_before_any_request_is_sent(self):
        for modes in ("verify:bogus", "consensus:tool", "nonsense"):
            with mock.patch.dict(os.environ, self.env, clear=True), contextlib.redirect_stderr(io.StringIO()) as err, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ev.main(["--hard", "1", "--hard-only", "--yes", "--no-preflight", "--modes", modes]), 2, modes)
            self.assertIn("--modes", err.getvalue())
        self.assertEqual(self.up.requests, [])

    def test_policy_modes_run_from_the_command_line(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, self.env, clear=True), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            out = Path(d, "r.json")
            code = ev.main(["--hard", "1", "--hard-only", "--yes", "--no-preflight", "--modes", "verify:tool", "--out", str(out)])
            self.assertEqual(code, 0)
            self.assertIn("verify:tool", json.loads(out.read_text()))


if __name__ == "__main__":
    unittest.main()
