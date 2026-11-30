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
from mie.orchestrator import run_chat
from mie.providers.base import ProviderError
from mie.schemas import ChatRequest, ValidationError
from tests.helpers import FakeProvider, FakeUpstream
from tests.test_eval_observability import TruncatingProvider


def answers(good_for):
    """A provider that answers correctly only for the given gold values (found in its prompt by question text)."""
    def f(messages):
        text = " ".join(m.content for m in messages)
        for q in good_for:
            if q["question"] in text:
                return f"ANSWER: {q['gold']}"
        return "ANSWER: 0"
    return f


class GrowFlagTests(unittest.IsolatedAsyncioTestCase):
    def test_request_field(self):
        self.assertTrue(ChatRequest.from_json({"prompt": "x", "grow_on_truncation": True}).grow)
        self.assertFalse(ChatRequest.from_json({"prompt": "x"}).grow)
        with self.assertRaises(ValidationError):
            ChatRequest.from_json({"prompt": "x", "grow_on_truncation": "yes"})

    async def test_single_multi_consensus_and_workflows_honour_it(self):
        for mode in ("single", "multi", "consensus", "verify"):
            for grow in (False, True):
                ps = {n: TruncatingProvider(n, needs=3000, text="ANSWER: 1") for n in "abc"}
                r = await run_chat(ChatRequest(prompt="Design a comprehensive comparison", mode=mode, grow=grow, max_tokens=1024), ps)
                sizes = {s for p in ps.values() for s in p.max_tokens_seen}
                if grow:
                    self.assertTrue(any(s >= 2048 for s in sizes), (mode, sizes))        # a larger budget was tried
                else:
                    self.assertTrue(all(s <= 2048 for s in sizes), (mode, sizes))        # structured reviewers may still grow, answers do not
        ps = {"a": TruncatingProvider("a", needs=3000, text="ANSWER: 1")}
        r = await run_chat(ChatRequest(prompt="x", grow=True, max_tokens=2000), ps)
        self.assertEqual((r.answer, r.calls), ("ANSWER: 1", 2))                          # truncated at 2000, answered at 4000
        r = await run_chat(ChatRequest(prompt="x", grow=False, max_tokens=2000), {"a": TruncatingProvider("a", needs=3000, text="x")})
        self.assertIsNone(r.answer)

    async def test_evaluate_grows_by_default_so_truncation_does_not_masquerade_as_wrong(self):
        qs = generate(4, 1)
        gold = answers(qs)
        providers = lambda: {"r": TruncatingProvider("r", needs=3000, text=gold)}
        grown = await ev.evaluate(providers(), qs, [], max_tokens=1500, grow=True)             # 1500 -> 3000 on the single retry
        fixed_budget = await ev.evaluate(providers(), qs, [], max_tokens=1500, grow=False)
        self.assertEqual(grown["single:r"]["accuracy"], 1.0)
        self.assertEqual(fixed_budget["single:r"]["accuracy"], 0.0)
        d = fixed_budget["single:r"]["diagnostics"]
        self.assertEqual((d["unanswered"], d["unanswered_truncated"]), (4, 4))
        self.assertIsNone(fixed_budget["single:r"]["correct_when_answered"])


class ReportSectionTests(unittest.IsolatedAsyncioTestCase):
    async def test_unanswered_questions_are_explained_for_every_row_including_single_providers(self):
        qs = generate(4, 1)
        rep = await ev.evaluate({"deep": TruncatingProvider("deep", needs=10**9, text="x"), "ok": FakeProvider("ok", text=answers(qs[:3]))},
                                qs, [], grow=False)
        text = ev.format_table(rep, max_tokens=2048)
        self.assertIn("unanswered questions:", text)
        self.assertIn("single:deep: 4/4 unanswered (4 of them ran out of tokens)", text)
        self.assertIn("answers were lost to the token limit at --max-tokens 2048", text)
        self.assertIn("if answered", text)
        self.assertNotIn("single:ok: 0", text)                                     # a clean row is not mentioned

    async def test_accuracy_when_answered_separates_wrong_from_missing(self):
        qs = generate(4, 1)
        flaky = FakeProvider("flaky", text=answers(qs))
        calls = {"n": 0}
        real = flaky.complete

        async def sometimes(messages, **kw):
            calls["n"] += 1
            if calls["n"] % 2 == 0:
                raise ProviderError("truncated", "out of tokens")
            return await real(messages, **kw)
        flaky.complete = sometimes
        rep = await ev.evaluate({"flaky": flaky}, qs, [], grow=False)
        r = rep["single:flaky"]
        self.assertEqual((r["accuracy"], r["answered"], r["correct_when_answered"]), (0.5, 2, 1.0))     # half missing, none wrong


class ExplainTests(unittest.IsolatedAsyncioTestCase):
    async def make_report(self):
        qs = generate(6, 1)
        judge = lambda m: json.dumps({"final_answer": "ANSWER: 0", "agreements": [], "contradictions": [], "unsupported_claims": [],
                                      "scores": {}, "uncertainties": []}) if "impartial evaluator" in m[0].content else answers(qs[:4])(m)
        providers = {"strong": FakeProvider("strong", text=answers(qs[:5])), "weak": FakeProvider("weak", text=judge)}
        return await ev.evaluate(providers, qs, ["consensus"])

    async def test_lists_fixed_and_broke_questions_with_both_answers(self):
        rep = await self.make_report()
        text = ev.explain(rep)
        self.assertIn("Comparing against single:strong", text)
        self.assertIn("== consensus:", text)
        self.assertIn("BROKE", text)
        broke = text[text.index("BROKE"):]
        self.assertIn("question: ", broke)
        self.assertIn("gold:     ", broke)
        self.assertIn("single:strong: ", broke)
        self.assertIn("consensus: ", broke)

    async def test_works_on_reports_from_before_rows_carried_the_question(self):
        rep = await self.make_report()
        for config in rep.values():
            for row in config["rows"]:
                row.pop("question", None), row.pop("gold", None)                    # what a v0.6.0 report looks like
        text = ev.explain(rep)
        q = generate(6, 1)[5]
        self.assertTrue(any(q["gold"] in line for line in text.splitlines() if "gold:" in line) or "BROKE" in text)
        self.assertNotIn("question text not available", text)

    def test_rows_regenerate_from_ids_for_every_level_and_the_file_set(self):
        for level in (1, 2, 3):
            q = generate(9, 3, level)[8]
            got = ev._question_for({"id": q["id"] + "#2"})
            self.assertEqual((got["question"], got["gold"]), (q["question"], q["gold"]), level)
        first = ev.load_questions()[0]
        self.assertEqual(ev._question_for({"id": first["id"]})["question"], first["question"])
        self.assertIn("not available", ev._question_for({"id": "zzz"})["question"])

    async def test_only_filter_and_no_baseline(self):
        rep = await self.make_report()
        self.assertNotIn("== consensus", ev.explain(rep, only="verify"))
        self.assertIn("No single-provider results", ev.explain({"consensus": rep["consensus"]}))

    def test_cli_reads_a_saved_report(self):
        import asyncio
        rep = asyncio.run(self.make_report())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "r.json")
            path.write_text(json.dumps(rep))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(ev.main(["--explain", str(path), "--only", "consensus"]), 0)
            self.assertIn("== consensus", out.getvalue())
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(ev.main(["--explain", str(Path(d, "missing.json"))]), 2)
                path.write_text("not json")
                self.assertEqual(ev.main(["--explain", str(path)]), 2)
            self.assertIn("cannot read", err.getvalue())


class EvaluateCliTests(unittest.TestCase):
    def setUp(self):
        self.up = FakeUpstream()
        self.addCleanup(self.up.close)
        self.up.json(200, {"choices": [{"message": {"content": "ANSWER: 1"}}]})
        self.env = {"MIE_ENV_FILE": "/nonexistent", "MIE_DB": "off", "GEMINI_API_KEY": "k", "GEMINI_MODEL": "m", "GEMINI_BASE_URL": self.up.url}

    def run_main(self, extra):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, self.env, clear=True), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            code = ev.main(["--modes", "", "--yes", "--no-preflight", "--out", str(Path(d, "r.json"))] + extra)
        return code, out.getvalue()

    def test_hard_level_flag_selects_the_harder_questions(self):
        code, _ = self.run_main(["--hard-only", "--hard", "3", "--hard-level", "3"])
        self.assertEqual(code, 0)
        sent = [json.loads(r["body"])["messages"][-1]["content"] for r in self.up.requests]
        self.assertEqual(sent, [q["question"] + ev.INSTRUCTION for q in generate(3, 1, 3)])
        self.up.requests.clear()
        self.run_main(["--hard-only", "--hard", "3"])                                          # default level 1 is unchanged
        sent = [json.loads(r["body"])["messages"][-1]["content"] for r in self.up.requests]
        self.assertEqual(sent, [q["question"] + ev.INSTRUCTION for q in generate(3, 1, 1)])

    def test_repeat_is_bounded_and_runs_the_set_that_many_times(self):
        for bad in ("0", "6", "-1"):
            with contextlib.redirect_stderr(io.StringIO()) as err:
                self.assertEqual(ev.main(["--repeat", bad, "--hard", "1", "--yes"]), 2, bad)
            self.assertIn("between 1 and 5", err.getvalue())
        code, _ = self.run_main(["--hard-only", "--hard", "2", "--repeat", "3"])
        self.assertEqual((code, len(self.up.requests)), (0, 6))

    def test_grow_is_on_by_default_and_no_grow_turns_it_off(self):
        for flags, expected in (([], True), (["--no-grow"], False)):
            self.up.requests.clear()
            self.up.json(200, {"choices": [{"message": {"content": ""}, "finish_reason": "length"}]})      # always out of tokens
            self.run_main(["--hard-only", "--hard", "1"] + flags)
            self.assertEqual(len(self.up.requests), 2 if expected else 1, flags)              # one retry with more tokens, or none
            if expected:
                first, second = (json.loads(r["body"])["max_tokens"] for r in self.up.requests)
                self.assertEqual(second, first * 2)

    def test_per_attempt_warnings_do_not_bury_the_report(self):
        self.up.json(401, {"error": {"message": "bad"}})
        with self.assertNoLogs("mie", level="WARNING"):
            self.run_main(["--hard-only", "--hard", "2"])


if __name__ == "__main__":
    unittest.main()
