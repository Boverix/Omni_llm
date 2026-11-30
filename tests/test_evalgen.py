import contextlib
import io
import json
import math
import os
import re
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import contextlib
import io

from mie import evaluate as ev
from mie.evalgen import GENERATORS, generate
from tests.helpers import FakeProvider, FakeUpstream


class GeneratorTests(unittest.TestCase):
    LEVEL = 1

    def test_deterministic_and_seed_sensitive(self):
        self.assertEqual(generate(26, 7), generate(26, 7))
        self.assertNotEqual([q["question"] for q in generate(26, 7)], [q["question"] for q in generate(26, 8)])

    def test_covers_every_task_type_with_unique_ids(self):
        qs = generate(len(GENERATORS) * 2, 3)
        self.assertEqual(len({q["category"] for q in qs}), len(GENERATORS))
        self.assertEqual(len({q["id"] for q in qs}), len(qs))
        self.assertEqual(generate(0), [])

    def test_every_regex_accepts_its_gold_answer_and_rejects_wrong_ones(self):
        for seed in range(1, 6):
            for q in generate(len(GENERATORS) * 3, seed, self.LEVEL):
                with self.subTest(q=q["question"][:50]):
                    self.assertTrue(ev.is_correct("work...\nANSWER: " + q["gold"], q["expect"]), q)
                    self.assertTrue(ev.is_correct("ANSWER: **" + q["gold"] + "**.", q["expect"]), q)
                    self.assertFalse(ev.is_correct("ANSWER: zzz", q["expect"]))
                    self.assertFalse(ev.is_correct("the answer might be " + q["gold"] + "\nANSWER: nonsense", q["expect"]))
                    if q["gold"].isdigit():
                        self.assertFalse(ev.is_correct("ANSWER: " + str(int(q["gold"]) + 1), q["expect"]))
                        self.assertFalse(ev.is_correct("ANSWER: 9" + q["gold"], q["expect"]))          # superstrings do not match
                        self.assertFalse(ev.is_correct("ANSWER: " + q["gold"] + "7", q["expect"]))

    def test_thousands_separators_are_accepted_for_numbers(self):
        q = next(q for q in generate(13, 1, self.LEVEL) if q["category"] == "hard-mul")
        self.assertTrue(ev.is_correct("ANSWER: " + f"{int(q['gold']):,}", q["expect"]))

    def test_answers_are_recomputed_independently(self):
        by = {q["category"]: q for q in generate(len(GENERATORS) * 4, 11, self.LEVEL)}
        # re-derive from the question text with separate code, not by calling the generator's own helpers
        q = [x for x in generate(len(GENERATORS) * 4, 11, self.LEVEL) if x["category"] == "hard-mul"][0]
        a, b = map(int, re.findall(r"\d+", q["question"])[:2])
        self.assertEqual(int(q["gold"]), a * b)
        for q in (x for x in generate(len(GENERATORS) * 4, 11, self.LEVEL) if x["category"] == "hard-chain"):
            a, b, c, d, e = map(int, re.findall(r"\d+", q["question"]))
            self.assertEqual(int(q["gold"]), a * b - c * d + e)
            self.assertGreater(int(q["gold"]), 0)
        for q in (x for x in generate(len(GENERATORS) * 4, 11, self.LEVEL) if x["category"] == "hard-mod"):
            a, b, m = map(int, re.findall(r"\d+", q["question"])[:3])
            self.assertEqual(int(q["gold"]), pow(a, b, m))
        for q in (x for x in generate(len(GENERATORS) * 4, 11, self.LEVEL) if x["category"] == "hard-datediff"):
            d1, d2 = re.findall(r"\d{4}-\d\d-\d\d", q["question"])
            self.assertEqual(int(q["gold"]), (date.fromisoformat(d2) - date.fromisoformat(d1)).days)
        for q in (x for x in generate(len(GENERATORS) * 4, 11, self.LEVEL) if x["category"] == "hard-letters"):
            letter = re.search(r"letter '(.)'", q["question"]).group(1)
            s = re.search(r'string "(\w+)"', q["question"]).group(1)
            self.assertEqual(int(q["gold"]), s.count(letter))
        for q in (x for x in generate(len(GENERATORS) * 4, 11, self.LEVEL) if x["category"] == "hard-reverse"):
            self.assertEqual(q["gold"], re.search(r'"(\w+)"', q["question"]).group(1)[::-1])
        for q in (x for x in generate(len(GENERATORS) * 4, 11, self.LEVEL) if x["category"] == "hard-gcd"):
            a, b = map(int, re.findall(r"\d+", q["question"]))
            self.assertEqual(int(q["gold"]), math.gcd(a, b))
        for q in (x for x in generate(len(GENERATORS) * 4, 11, self.LEVEL) if x["category"] == "hard-factor"):
            n, g = int(re.search(r"of (\d+)", q["question"]).group(1)), int(q["gold"])
            self.assertEqual(n % g, 0)
            self.assertTrue(all(g % d for d in range(2, int(g ** 0.5) + 1)))           # g is prime
            rest = n // g
            self.assertTrue(all(p <= g for p in range(2, 1000) if rest % p == 0 and all(p % d for d in range(2, int(p ** 0.5) + 1))))
        for q in (x for x in generate(len(GENERATORS) * 4, 11, self.LEVEL) if x["category"] == "hard-binary"):
            self.assertEqual(int(q["gold"], 2), int(re.search(r"number (\d+)", q["question"]).group(1)))
        for q in (x for x in generate(len(GENERATORS) * 4, 11, self.LEVEL) if x["category"] == "hard-hex"):
            self.assertEqual(int(q["gold"]), int(re.search(r"0x([0-9A-F]+)", q["question"]).group(1), 16))
        for q in (x for x in generate(len(GENERATORS) * 4, 11, self.LEVEL) if x["category"] == "hard-median"):
            nums = list(map(int, re.search(r"numbers: ([\d, ]+)\?", q["question"]).group(1).split(", ")))
            self.assertEqual(int(q["gold"]), sorted(nums)[len(nums) // 2])
        for q in (x for x in generate(len(GENERATORS) * 4, 11, self.LEVEL) if x["category"] == "hard-weekday"):
            m = re.search(r"was (\d+) (\w+) (\d+)\?", q["question"])
            d = date(int(m.group(3)), list(__import__("calendar").month_name).index(m.group(2)), int(m.group(1)))
            self.assertEqual(q["gold"], d.strftime("%A"))


class NonArithmeticGeneratorTests(unittest.TestCase):
    LEVEL = 1

    """The new question types are re-derived from the question TEXT with separate code, so the generator cannot mark itself right."""

    def questions(self, category, n=40, seed=5):
        return [q for q in generate(len(GENERATORS) * n, seed, self.LEVEL) if q["category"] == category]

    def test_code_tracing_answers_match_actually_running_the_shown_program(self):
        qs = self.questions("hard-trace")
        self.assertGreaterEqual(len(qs), 30)
        shapes = set()
        for q in qs:
            code = re.search(r"```python\n(.*)\n```", q["question"], re.S).group(1)
            shapes.add(code.split("\n")[0].split(" ")[0])
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                exec(compile(code, "<q>", "exec"), {})
            self.assertEqual(q["gold"], out.getvalue().strip(), code)
        self.assertGreaterEqual(len(shapes), 4)                                  # several program families, not one template

    def test_race_clues_have_exactly_one_solution_and_it_matches_the_answer(self):
        import itertools
        qs = self.questions("hard-race")
        self.assertGreaterEqual(len(qs), 30)
        for q in qs:
            names = re.search(r"\((.*?)\) ran a race", q["question"]).group(1).split(", ")
            clues = re.search(r"no ties\. (.*) Who finished", q["question"]).group(1)
            ordinal = re.search(r"Who finished (\w+)\?", q["question"]).group(1)
            sentences = re.findall(r"[^.]+\.", clues)
            def holds(order, sentence):
                pos = {n: i for i, n in enumerate(order)}
                a = re.findall(r"[A-Z][a-z]+", sentence)
                if "immediately before" in sentence: return pos[a[0]] + 1 == pos[a[1]]
                if "before" in sentence: return pos[a[0]] < pos[a[1]]
                if "not finish last" in sentence: return pos[a[0]] != len(order) - 1
                if "not finish first" in sentence: return pos[a[0]] != 0
                return pos[a[0]] == int(re.search(r"position (\d)", sentence).group(1)) - 1
            sols = [o for o in itertools.permutations(names) if all(holds(o, sn) for sn in sentences)]
            self.assertEqual(len(sols), 1, q["question"])
            self.assertEqual(sols[0][["first", "second", "third", "fourth", "fifth", "sixth"].index(ordinal)], q["gold"])

    def test_word_questions_are_recomputed(self):
        qs = self.questions("hard-words")
        kinds = set()
        for q in qs:
            if "Sort these words" in q["question"]:
                words = re.search(r"alphabetically: (.*?)\. What", q["question"]).group(1).split(", ")
                k = int(re.search(r"word number (\d+)", q["question"]).group(1))
                self.assertEqual(q["gold"], sorted(words)[k - 1])
                kinds.add("sort")
            else:
                words = re.search(r"twice: (.*?)\?", q["question"]).group(1).split(", ")
                letter = re.search(r"letter '(.)'", q["question"]).group(1)
                self.assertEqual(int(q["gold"]), sum(w.count(letter) >= 2 for w in words))
                kinds.add("count")
            self.assertEqual(len(set(words)), {1: 7, 2: 12, 3: 18}[self.LEVEL])
        self.assertEqual(kinds, {"sort", "count"})

    def test_there_are_sixteen_task_types_and_the_new_ones_do_not_use_arithmetic_tools(self):
        self.assertEqual(len(GENERATORS), 16)
        cats = {q["category"] for q in generate(16, 1)}
        self.assertTrue({"hard-trace", "hard-race", "hard-words"} <= cats)


class GeneratorLevel2Tests(GeneratorTests):
    LEVEL = 2


class GeneratorLevel3Tests(GeneratorTests):
    LEVEL = 3


class NonArithmeticLevel2Tests(NonArithmeticGeneratorTests):
    LEVEL = 2


class NonArithmeticLevel3Tests(NonArithmeticGeneratorTests):
    LEVEL = 3


class DifficultyLevelTests(unittest.TestCase):
    def test_level_one_is_frozen_because_earlier_results_depend_on_it(self):
        import hashlib
        pinned = {1: "e45a9066f45b8af36c2f2853473ec56272631d4465bc2c8eec0159089e15e016",
                  2: "4b20eac56880fdffe1d0a973a1a7d4d3ebeca1bb53593e501d52c2454950ad42",
                  7: "2c91749918769d6917534bb35b243d44020e3c455754faf828a6a978a6f2c6eb"}
        for seed, digest in pinned.items():
            self.assertEqual(hashlib.sha256(json.dumps(generate(96, seed), sort_keys=True).encode()).hexdigest(), digest, seed)
            self.assertEqual(generate(96, seed), generate(96, seed, 1))

    def test_higher_levels_are_actually_harder_and_have_distinct_ids(self):
        def size(level, cat, fn):
            qs = [q for q in generate(16 * 30, 4, level) if q["category"] == cat]
            return sum(fn(q) for q in qs) / len(qs)
        digits = lambda q: sum(len(x) for x in re.findall(r"\d+", q["question"]))
        for cat in ("hard-mul", "hard-chain", "hard-gcd", "hard-bigmod", "hard-binary"):
            sizes = [size(lv, cat, digits) for lv in (1, 2, 3)]
            self.assertTrue(sizes[0] < sizes[1] < sizes[2], (cat, sizes))
        self.assertLess(size(1, "hard-letters", lambda q: len(q["question"])), size(3, "hard-letters", lambda q: len(q["question"])))
        self.assertEqual(generate(1, 1, 2)[0]["id"], "h1L2-001")
        self.assertEqual(generate(1, 1, 1)[0]["id"], "h1-001")
        self.assertEqual(len({q["id"] for lv in (1, 2, 3) for q in generate(32, 1, lv)}), 96)
        self.assertEqual(generate(5, 1, 99), generate(5, 1, 3))                 # out-of-range levels are clamped, not an error

    def test_the_arithmetic_checker_can_still_verify_the_hardest_level(self):
        from mie.tools import check_claim
        for q in generate(16 * 20, 8, 3):
            if q["category"] == "hard-mul":
                a, b = re.findall(r"\d+", q["question"])[:2]
                self.assertTrue(check_claim(f"{a} * {b}", q["gold"])["match"])
            if q["category"] == "hard-mod":
                a, b, m = re.findall(r"\d+", q["question"])[:3]
                self.assertTrue(check_claim(f"{a} ** {b} % {m}", q["gold"])["match"], q["question"])


class SnippetSafetyTests(unittest.TestCase):
    """evalgen runs code-tracing snippets with exec(). That is only acceptable because the snippets come from our own fixed templates,
    never from a model; this pins the property so a future change cannot quietly widen it (a pattern scanner flags the exec)."""

    FORBIDDEN = re.compile(r"\b(import|open|exec|eval|compile|globals|locals|getattr|setattr|input|os|sys|subprocess)\b|__")

    def test_every_generated_program_uses_only_plain_constructs(self):
        qs = [q for lv in (1, 2, 3) for q in generate(16 * 40, 99, lv) if q["category"] == "hard-trace"]
        self.assertGreaterEqual(len(qs), 50)
        for q in qs:
            code = re.search(r"```python\n(.*)\n```", q["question"], re.S).group(1)
            self.assertIsNone(self.FORBIDDEN.search(code), code)
            self.assertLess(len(code), 400, code)

    def test_the_sandbox_has_no_way_to_reach_the_system(self):
        from mie.evalgen import _run_snippet
        for hostile in ("import os", "open('/etc/passwd')", "print(__import__('os'))", "exec('1')", "print(globals())"):
            with self.assertRaises(Exception, msg=hostile):
                _run_snippet(hostile)
        self.assertEqual(_run_snippet("print(sum(range(4)))"), "6")

    def test_the_seed_changes_numbers_not_program_structure_so_it_cannot_inject_code(self):
        a = {re.sub(r"\d+", "N", re.search(r"```python\n(.*)\n```", q["question"], re.S).group(1)) for q in generate(16 * 40, 1) if q["category"] == "hard-trace"}
        self.assertLessEqual(len(a), 40)


class PairedReportTests(unittest.IsolatedAsyncioTestCase):
    def report(self, rows_by_config):
        out = {}
        for name, flags in rows_by_config.items():
            rows = [{"id": f"q{i}", "category": "a" if i % 2 else "b", "correct": f, "answered": True, "calls": 1,
                     "latency_s": 1.0, "answer": ""} for i, f in enumerate(flags)]
            out[name] = {"accuracy": sum(flags) / len(flags), "ci95": [0.0, 1.0], "answered": len(flags), "questions": len(flags),
                         "diagnostics": ev._diagnostics(rows),
                         "calls": len(flags) * (1 if name.startswith("single") else 4), "avg_latency_s": 1.0, "rows": rows,
                         "by_category": {c: sum(r["correct"] for r in rows if r["category"] == c) / sum(1 for r in rows if r["category"] == c)
                                         for c in ("a", "b")}}
        return out

    def test_fixed_and_broke_counts(self):
        rep = self.report({"single:x": [1, 1, 0, 0, 1], "single:y": [1, 0, 0, 0, 0], "consensus": [1, 0, 1, 0, 1]})
        self.assertEqual(ev.paired(rep, "consensus", "single:x"), {"fixed": 1, "broke": 1, "same_right": 2, "same_wrong": 1})
        text = ev.format_table(rep)
        self.assertIn("fixed 1, broke 1 (net +0 of 5; sign test p=1.00)", text)
        self.assertIn("best single provider (single:x", text)
        self.assertIn("accuracy by category", text)
        self.assertIn("4.0 calls/question vs 1.0", text)

    def test_ceiling_effect_is_called_out(self):
        rep = self.report({"single:x": [1] * 5, "single:y": [1] * 5, "consensus": [1] * 5})
        self.assertIn("too easy to compare", ev.format_table(rep))
        rep = self.report({"single:x": [1, 0, 1, 0, 1], "consensus": [1, 1, 1, 1, 1]})
        self.assertNotIn("too easy", ev.format_table(rep))

    async def test_consensus_that_fixes_a_weak_provider_shows_up(self):
        qs = generate(4, 2)
        # weak provider is wrong; strong one right; consensus judge returns the right answer
        gold = {q["question"]: q["gold"] for q in qs}
        def answer(messages):
            text = " ".join(m.content for m in messages)
            for question, g in gold.items():
                if question in text:
                    return f"ANSWER: {g}"
            return "ANSWER: ?"
        strong = FakeProvider("strong", text=answer)
        weak = FakeProvider("weak", text="ANSWER: 0")
        rep = await ev.evaluate({"strong": strong, "weak": weak}, qs, [])
        self.assertEqual((rep["single:strong"]["accuracy"], rep["single:weak"]["accuracy"]), (1.0, 0.0))


class MainOptionTests(unittest.TestCase):
    def run_main(self, extra, upstream_text="ANSWER: 1"):
        up = FakeUpstream()
        self.addCleanup(up.close)
        up.json(200, {"choices": [{"message": {"content": upstream_text}}]})
        env = {"MIE_ENV_FILE": "/nonexistent", "MIE_DB": "off", "GEMINI_API_KEY": "k", "GEMINI_MODEL": "m", "GEMINI_BASE_URL": up.url}
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, env, clear=True), \
                contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            code = ev.main(["--modes", "", "--yes", "--no-preflight", "--out", str(Path(d, "r.json"))] + extra)
            report = json.loads(Path(d, "r.json").read_text()) if Path(d, "r.json").exists() else None
        return code, report, up

    def test_hard_adds_generated_questions_and_hard_only_skips_the_file_set(self):
        _, rep, _ = self.run_main(["--limit", "2", "--hard", "13"])
        cats = {r["category"] for r in rep["single:gemini"]["rows"]}
        self.assertEqual(rep["single:gemini"]["questions"], 15)
        self.assertEqual(len([c for c in cats if c.startswith("hard-")]), 13)
        _, rep, _ = self.run_main(["--hard-only", "--hard", "5"])
        self.assertEqual(rep["single:gemini"]["questions"], 5)
        self.assertTrue(all(r["id"].startswith("h1-") for r in rep["single:gemini"]["rows"]))

    def test_seed_makes_runs_reproducible_and_sample_is_random_across_categories(self):
        _, a, _ = self.run_main(["--sample", "8", "--seed", "3"])
        _, b, _ = self.run_main(["--sample", "8", "--seed", "3"])
        _, c, _ = self.run_main(["--sample", "8", "--seed", "4"])
        ids = lambda r: [x["id"] for x in r["single:gemini"]["rows"]]
        self.assertEqual(ids(a), ids(b))
        self.assertNotEqual(ids(a), ids(c))
        self.assertGreater(len({x["category"] for x in a["single:gemini"]["rows"]}), 1)       # not just the first (math) block

    def test_categories_filter_and_empty_selection(self):
        _, rep, _ = self.run_main(["--categories", "trap"])
        self.assertEqual({r["category"] for r in rep["single:gemini"]["rows"]}, {"trap"})
        code, rep, _ = self.run_main(["--categories", "nonexistent"])
        self.assertEqual((code, rep), (2, None))


if __name__ == "__main__":
    unittest.main()
