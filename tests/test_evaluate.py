import unittest

from mie import evaluate as ev
from tests.helpers import FakeProvider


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

    def test_estimate(self):
        cfgs = ev.configurations({"a": 1, "b": 2}, ["consensus", "auto"])
        self.assertEqual(ev.estimate_calls(cfgs, 2, 10), (1 + 1 + 3 + 2) * 10)


if __name__ == "__main__":
    unittest.main()
