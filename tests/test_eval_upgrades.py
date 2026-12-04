"""Evaluation upgrades: synthesis style, saved answers with offline regrade, category leaders as routing tags."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mie import consensus as cons
from mie import evaluate as ev
from mie.orchestrator import run_chat
from mie.schemas import ChatRequest, Message, ProviderResult, ValidationError
from tests.helpers import FakeProvider, FakeUpstream
from tests.test_eval_explain import answers
from tests.test_orchestrator_consensus import judge_reply


class JudgeStyleTests(unittest.IsolatedAsyncioTestCase):
    def test_request_field(self):
        self.assertEqual(ChatRequest.from_json({"prompt": "x"}).judge_style, "select")
        self.assertEqual(ChatRequest.from_json({"prompt": "x", "judge_style": "synthesize"}).judge_style, "synthesize")
        for bad in ("pick", 1, None, True):
            with self.assertRaises(ValidationError):
                ChatRequest.from_json({"prompt": "x", "judge_style": bad})

    def test_only_the_synthesis_style_adds_the_rule(self):
        labeled = {"R1": ProviderResult("a", "m", True, text="x"), "R2": ProviderResult("b", "m", True, text="y")}
        q = [Message("user", "q?")]
        self.assertNotIn("Synthesis mode", cons.build_judge_messages(q, labeled)[0].content)
        self.assertIn("Synthesis mode", cons.build_judge_messages(q, labeled, "synthesize")[0].content)
        self.assertIn("Return ONLY one JSON object", cons.build_judge_messages(q, labeled, "synthesize")[0].content)

    async def test_the_style_reaches_the_judge(self):
        for style, expect in (("select", False), ("synthesize", True)):
            ps = {"a": FakeProvider("a", text="x"), "b": FakeProvider("b", text="y"), "j": FakeProvider("j", text=judge_reply())}
            await run_chat(ChatRequest(prompt="Design a comprehensive comparison", mode="consensus", judge_style=style,
                                       providers=["a", "b", "j"], max_providers=2), ps)
            self.assertEqual("Synthesis mode" in ps["j"].last_messages[0].content, expect, style)

    def test_the_cache_distinguishes_styles_and_policies(self):
        from mie.cache import ResponseCache
        base = dict(prompt="x", temperature=0)
        keys = {ResponseCache.key(ChatRequest(**base, **kw)) for kw in ({}, {"judge_style": "synthesize"}, {"revise_when": "tool"}, {"grow": True})}
        self.assertEqual(len(keys), 4)

    def test_evaluate_modes(self):
        self.assertEqual(ev.parse_mode("consensus:synth"), ("consensus", "synth"))
        cfg = ev.configurations({"a": 1}, ["consensus:synth", "verify:tool", "debate:synth"])
        self.assertEqual(cfg[1]["request"], {"mode": "consensus", "judge_style": "synthesize"})
        self.assertEqual(cfg[2]["request"], {"mode": "verify", "revise_when": "tool"})
        for bad in ("verify:synth", "consensus:tool", "single:synth", "auto:synth"):
            with self.assertRaises(ValueError):
                ev.parse_mode(bad)


QUESTIONS = [{"id": f"q{i}", "category": "math", "question": f"What is {i}+{i}?", "expect": f"^{2 * i}$", "gold": str(2 * i)} for i in range(1, 7)]


class SaveAndRegradeTests(unittest.IsolatedAsyncioTestCase):
    async def run_eval(self, **kw):
        good = QUESTIONS[:4]
        ps = {"a": FakeProvider("a", text=answers(good)), "b": FakeProvider("b", text=answers(QUESTIONS[2:]))}
        return await ev.evaluate(ps, QUESTIONS, [], **kw)

    async def test_answers_are_kept_only_on_request(self):
        plain = await self.run_eval()
        self.assertNotIn("answer_full", plain["single:a"]["rows"][0])
        saved = await self.run_eval(save_answers=True)
        row = saved["single:a"]["rows"][0]
        self.assertEqual((row["answer_full"], row["expect"]), ("ANSWER: 2", "^2$"))

    async def test_regrading_with_a_corrected_key_changes_the_score_without_calls(self):
        saved = await self.run_eval(save_answers=True)
        self.assertEqual(saved["single:a"]["accuracy"], round(4 / 6, 3))
        new, stats = ev.regrade(saved, {"q5": "^0$", "q6": "^0$"})       # the key now accepts what the model said for q5, q6
        self.assertEqual(new["single:a"]["accuracy"], 1.0)
        self.assertEqual(stats["regraded"], 12)
        self.assertEqual(stats["changed"], 4)                              # a: q5, q6 now right; b: q5, q6 now wrong
        self.assertEqual(new["single:b"]["by_category"], {"math": round(2 / 6, 3)})

    async def test_rows_without_saved_answers_are_skipped_not_guessed(self):
        plain = await self.run_eval()
        new, stats = ev.regrade(plain, {"q1": "^0$"})
        self.assertEqual((stats["regraded"], stats["skipped"]), (0, 12))
        self.assertEqual(new["single:a"]["accuracy"], plain["single:a"]["accuracy"])

    async def test_repeat_suffixes_map_to_the_question_id(self):
        saved = await self.run_eval(save_answers=True, repeat=2)
        new, _ = ev.regrade(saved, {"q5": "^0$", "q6": "^0$"})
        self.assertEqual(new["single:a"]["accuracy"], 1.0)

    def test_the_command_line_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            qfile = Path(d, "q.jsonl")
            qfile.write_text("\n".join(json.dumps(q) for q in QUESTIONS))
            up = FakeUpstream()
            self.addCleanup(up.close)
            up.json(200, {"choices": [{"message": {"content": "ANSWER: 0"}}]})
            env = {"MIE_ENV_FILE": "/nonexistent", "MIE_DB": "off", "GEMINI_API_KEY": "k", "GEMINI_MODEL": "m", "GEMINI_BASE_URL": up.url}
            out = Path(d, "r.json")
            argv = ["--questions", str(qfile), "--modes", "", "--yes", "--no-preflight", "--out", str(out)]
            with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ev.main(argv + ["--save-answers"]), 0)
            self.assertEqual(json.loads(out.read_text())["single:gemini"]["accuracy"], 0.0)
            qfile.write_text("\n".join(json.dumps({**q, "expect": "^0$"}) for q in QUESTIONS))       # the corrected answer key
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(ev.main(["--regrade", str(out), "--questions", str(qfile), "--out", str(out)]), 0)
            self.assertEqual(json.loads(out.read_text())["single:gemini"]["accuracy"], 1.0)
            self.assertIn("6 changed", buf.getvalue())
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(ev.main(["--regrade", str(Path(d, "missing.json"))]), 2)
                plain = Path(d, "plain.json")
                plain.write_text(json.dumps({"single:x": {"rows": [{"id": "q1", "correct": True}]}}))
                self.assertEqual(ev.main(["--regrade", str(plain), "--questions", str(qfile)]), 2)


class ProgressTests(unittest.IsolatedAsyncioTestCase):
    async def test_one_line_per_question_without_any_text(self):
        lines = []
        ps = {"a": FakeProvider("a", text=answers(QUESTIONS[:2]))}
        await ev.evaluate(ps, QUESTIONS[:3], ["auto"], progress=lines.append)
        self.assertEqual(len(lines), 6)                               # (single:a + auto) x 3 questions
        self.assertTrue(lines[0].startswith("[1/2] single:a: 1/3 right"))
        self.assertTrue(lines[-1].startswith("[2/2] auto: 3/3 wrong"))
        self.assertFalse(any("What is" in x or "ANSWER" in x for x in lines))

    async def test_progress_is_optional(self):
        await ev.evaluate({"a": FakeProvider("a")}, QUESTIONS[:1], [])


class RouteSuggestionTests(unittest.IsolatedAsyncioTestCase):
    def report(self, a_ok, b_ok, category="code", n=6):
        def rows(ok):
            return [{"category": category, "correct": i < ok, "answered": True, "calls": 1, "latency_s": 1, "id": str(i)} for i in range(n)]
        return {f"single:{name}": {"accuracy": ok / n, "ci95": [0, 1], "calls": n, "avg_latency_s": 1, "rows": rows(ok),
                                   "by_category": {category: ok / n}} for name, ok in (("a", a_ok), ("b", b_ok))}

    def test_a_clear_leader_gets_a_tag_suggestion(self):
        lines = "\n".join(ev.suggest(self.report(6, 2)))
        self.assertIn("A_TAGS=code", lines)
        self.assertNotIn("B_TAGS", lines)

    def test_a_small_gap_or_tiny_category_gives_nothing(self):
        self.assertNotIn("_TAGS=", "\n".join(ev.suggest(self.report(5, 5))))
        self.assertNotIn("_TAGS=", "\n".join(ev.suggest(self.report(4, 3))))
        self.assertNotIn("_TAGS=", "\n".join(ev.suggest(self.report(4, 0, n=4))))     # n below the minimum

    def test_unknown_categories_and_tier_names(self):
        self.assertNotIn("_TAGS=", "\n".join(ev.suggest(self.report(6, 0, category="format"))))
        self.assertIn("hard-x", "\n".join(ev.suggest(self.report(6, 0, category="hard-x"))))
        rep = self.report(6, 0)
        rep = {k.replace("single:a", "single:groq:strong"): v for k, v in rep.items()}
        self.assertIn("GROQ_STRONG_TAGS=code", "\n".join(ev.suggest(rep)))


if __name__ == "__main__":
    unittest.main()
