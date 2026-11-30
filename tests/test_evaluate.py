import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mie import evaluate as ev
from mie.providers.base import ProviderError
from tests.helpers import FakeProvider, FakeUpstream


class ScoringTests(unittest.TestCase):
    def test_extract_answer(self):
        self.assertEqual(ev.extract_answer("blah\nANSWER: **391**"), "391")
        self.assertEqual(ev.extract_answer("a\nanswer: x\nmore\nAnswer: Final"), "Final")
        self.assertEqual(ev.extract_answer("line1\n\nlast line  "), "last line")
        self.assertEqual(ev.extract_answer(None), "")

    def test_is_correct_uses_final_answer_only(self):
        self.assertTrue(ev.is_correct("17*23 = 391\nANSWER: 391", r"\b391\b"))
        self.assertFalse(ev.is_correct("I think 391\nANSWER: 392", r"\b391\b"))  # earlier text must not count
        self.assertFalse(ev.is_correct(None, r"x"))

    def test_question_file_is_valid(self):
        import re
        qs = ev.load_questions()
        self.assertGreaterEqual(len(qs), 50)
        self.assertEqual(len({q["id"] for q in qs}), len(qs))
        for q in qs:
            re.compile(q["expect"])
            self.assertTrue(q["question"].strip())
            self.assertTrue(ev.is_correct("ANSWER: " + q["gold"], q["expect"]), q["id"])  # regex accepts its own gold answer
            self.assertFalse(ev.is_correct("ANSWER: zzz-wrong", q["expect"]), q["id"])


class HarnessTests(unittest.IsolatedAsyncioTestCase):
    async def test_evaluate_runs_and_compares(self):
        qs = ev.load_questions(limit=3)
        good = FakeProvider("good", text=lambda m: "ANSWER: 391 33 1024 canberra")  # contains many right strings
        bad = FakeProvider("bad", text="ANSWER: nope")
        report = await ev.evaluate({"good": good, "bad": bad}, qs, ["consensus"])
        self.assertEqual(set(report), {"single:good", "single:bad", "consensus"})
        self.assertGreater(report["single:good"]["accuracy"], report["single:bad"]["accuracy"])
        self.assertEqual(report["single:bad"]["accuracy"], 0.0)
        self.assertEqual(report["single:good"]["calls"], 3)
        self.assertIn("accuracy", ev.format_table(report))

    async def test_preflight_drops_failing_and_slow_providers_without_touching_the_good(self):
        good = FakeProvider("good", text="OK")
        auth = FakeProvider("auth", error=ProviderError("auth", "bad key"))
        billing = FakeProvider("billing", error=ProviderError("billing", "no credits"))
        slow = FakeProvider("slow", error=ProviderError("timeout", "timed out"))
        usable, dropped = await ev.preflight({"good": good, "auth": auth, "billing": billing, "slow": slow}, timeout=9)
        self.assertEqual(set(usable), {"good"})
        self.assertIn("auth", dropped["auth"])
        self.assertIn("too slow", dropped["slow"])
        self.assertIn("9 s", dropped["slow"])
        self.assertEqual(good.calls, 1)                          # exactly one request per provider

    def test_main_filters_providers_runs_preflight_and_writes_the_report(self):
        ok, bad = FakeUpstream(), FakeUpstream()
        self.addCleanup(ok.close)
        self.addCleanup(bad.close)
        ok.json(200, {"choices": [{"message": {"content": "ANSWER: 391"}, "finish_reason": "stop"}], "usage": {"total_tokens": 3}})
        bad.json(402, {"error": {"message": "Insufficient credits"}})
        env = {"MIE_ENV_FILE": "/nonexistent", "MIE_DB": "off",
               "GEMINI_API_KEY": "k", "GEMINI_MODEL": "m", "GEMINI_BASE_URL": ok.url,
               "OPENROUTER_API_KEY": "k", "OPENROUTER_MODEL": "m", "OPENROUTER_BASE_URL": bad.url,
               "GROQ_API_KEY": "k", "GROQ_MODEL": "m", "GROQ_BASE_URL": ok.url}
        with tempfile.TemporaryDirectory() as d:
            out = Path(d, "r.json")
            argv = ["--limit", "2", "--modes", "", "--yes", "--out", str(out)]
            with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(ev.main(argv), 0)
            self.assertIn("skipping openrouter", stdout.getvalue())
            self.assertIn("billing", stdout.getvalue())
            report = __import__("json").loads(out.read_text())
            self.assertEqual(set(report), {"single:gemini", "single:groq"})       # the failing provider never ran a question
            self.assertEqual(len(bad.requests), 1)                               # only the pre-check reached it
            # --providers restricts, --no-preflight skips the check
            with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ev.main(argv + ["--providers", "gemini"]), 0)
            self.assertEqual(set(__import__("json").loads(out.read_text())), {"single:gemini"})
            before = len(bad.requests)
            with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(io.StringIO()):
                ev.main(argv + ["--providers", "openrouter", "--no-preflight"])
            self.assertGreater(len(bad.requests), before)                        # explicitly asked for, so it is attempted
            with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(ev.main(argv + ["--providers", "nope"]), 2)
                self.assertEqual(ev.main(argv + ["--providers", "openrouter"]), 2)   # nothing passes the pre-check

    def test_max_tokens_is_passed_through(self):
        up = FakeUpstream()
        self.addCleanup(up.close)
        up.json(200, {"choices": [{"message": {"content": "ANSWER: 1"}}]})
        env = {"MIE_ENV_FILE": "/nonexistent", "MIE_DB": "off", "GEMINI_API_KEY": "k", "GEMINI_MODEL": "m", "GEMINI_BASE_URL": up.url}
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(io.StringIO()):
            ev.main(["--limit", "1", "--modes", "", "--yes", "--no-preflight", "--max-tokens", "1500", "--out", str(Path(d, "r.json"))])
        self.assertEqual(__import__("json").loads(up.requests[-1]["body"])["max_tokens"], 1500)

    def test_estimate(self):
        cfgs = ev.configurations({"a": 1, "b": 2}, ["consensus", "auto"])
        self.assertEqual(ev.estimate_calls(cfgs, 2, 10), (1 + 1 + 3 + 2) * 10)


if __name__ == "__main__":
    unittest.main()
