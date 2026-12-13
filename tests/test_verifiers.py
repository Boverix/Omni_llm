"""Independent checks on answers, and the assurance block that keeps agreement and correctness apart."""
import time
import unittest

from mie.assurance import build
from mie.learning import outcomes_of
from mie.orchestrator import run_chat
from mie.schemas import ChatRequest, ChatResponse, ProviderResult, ValidationError
from mie.verifiers import (CONFIRMED, INCONCLUSIVE, REFUTED, Check, Context, Verifier, run_checks, schema_problem, validate)
from tests.helpers import FakeProvider
from tests.test_orchestrator_consensus import judge_reply


def statuses(text, schema=None, name=None):
    return [(c.verifier, c.status) for c in run_checks(text, Context(json_schema=schema)) if name in (None, c.verifier)]


class ArithmeticTests(unittest.TestCase):
    def test_right_and_wrong_sums(self):
        self.assertEqual(statuses("So 17 * 23 = 391."), [("arithmetic", CONFIRMED)])
        c = run_checks("So 17 * 23 = 392.")[0]
        self.assertEqual((c.status, c.detail), (REFUTED, "computes to 391"))

    def test_several_lines_and_rounding(self):
        t = "1) 2 + 2 = 4\n2) 10 / 3 = 3.33\n3) 7 * 8 = 54"
        self.assertEqual([c.status for c in run_checks(t)], [CONFIRMED, CONFIRMED, REFUTED])

    def test_ambiguity_is_skipped_never_guessed(self):
        for text in ("x = 5", "5 km - 3 km = 2 km", "a == b", "total - 3 * 4 = 12", "2 + 2 = 4 + 0", "2 + 2 = 4 * 5",
                     "(2 + 2 = 4", "= 5", "2024-03-15 = Friday", "e = mc^2", "- 3 * 4 = -12"):
            self.assertEqual(statuses(text, name="arithmetic"), [], text)

    def test_hostile_text_is_fast(self):
        start = time.perf_counter()
        for text in ("=" * 20_000, "1+" * 10_000 + "=" * 5, "1 " * 10_000 + "= 1", "(" * 10_000 + "=1", ("1+1=" + "9" * 50 + "\n") * 400):
            run_checks(text)
        self.assertLess(time.perf_counter() - start, 3.0)


class DateTests(unittest.TestCase):
    def test_weekday_claims(self):
        self.assertEqual(statuses("2024-03-15 is a Friday.", name="date"), [("date", CONFIRMED)])
        c = [c for c in run_checks("2024-03-15 was a Monday") if c.verifier == "date"][0]
        self.assertEqual((c.status, c.detail), (REFUTED, "it is a Friday"))

    def test_day_counts_both_phrasings(self):
        self.assertEqual(statuses("There are 60 days between 2024-01-01 and 2024-03-01.", name="date"), [("date", CONFIRMED)])
        self.assertEqual(statuses("There are 59 days between 2024-01-01 and 2024-03-01.", name="date"), [("date", REFUTED)])
        self.assertEqual(statuses("Between 2024-01-01 and 2024-03-01 there are 60 days", name="date"), [("date", CONFIRMED)])

    def test_impossible_dates_are_skipped(self):
        self.assertEqual(statuses("2024-02-31 is a Monday", name="date"), [])

    def test_hostile_text_is_fast(self):
        start = time.perf_counter()
        for text in ("2024-01-01 is " * 5000, "9999 days between " * 3000, "1" * 20_000, "2024-01-01 " + " " * 20_000):
            run_checks(text)
        self.assertLess(time.perf_counter() - start, 3.0)


SCHEMA = {"type": "object", "required": ["name", "age"], "properties": {"name": {"type": "string", "minLength": 1},
          "age": {"type": "integer", "minimum": 0}, "tags": {"type": "array", "items": {"type": "string"}}},
          "additionalProperties": False}


class JsonTests(unittest.TestCase):
    def test_a_fenced_block_must_parse(self):
        self.assertEqual(statuses('```json\n{"a": 1}\n```', name="json"), [("json", CONFIRMED)])
        self.assertEqual(statuses('```json\n{"a": 1,}\n```', name="json"), [("json", REFUTED)])

    def test_bare_json_is_only_a_claim_when_it_was_asked_for(self):
        self.assertEqual(statuses("{not json}", name="json"), [])
        self.assertEqual(statuses("{not json}", SCHEMA, "json"), [("json", REFUTED)])
        self.assertEqual(statuses('{"name": "x", "age": 3}', name="json"), [("json", CONFIRMED)])

    def test_schema_confirmed_and_refuted(self):
        good = run_checks('{"name": "Ada", "age": 36, "tags": ["a"]}', Context(json_schema=SCHEMA))
        self.assertEqual([(c.claim, c.status) for c in good], [("valid JSON", CONFIRMED), ("matches the schema", CONFIRMED)])
        bad = run_checks('{"name": "", "age": -1, "extra": 1}', Context(json_schema=SCHEMA))
        detail = [c for c in bad if c.claim == "matches the schema"][0]
        self.assertEqual(detail.status, REFUTED)
        for fragment in ("$.name: too short", "$.age: below 0", "unexpected 'extra'"):
            self.assertIn(fragment, detail.detail)

    def test_unsupported_keywords_are_inconclusive_not_satisfied(self):
        c = run_checks('{"a": 1}', Context(json_schema={"oneOf": [{"type": "string"}]}))[-1]
        self.assertEqual(c.status, INCONCLUSIVE)
        self.assertIn("oneOf", c.detail)

    def test_types_are_strict(self):
        self.assertEqual(validate(True, {"type": "integer"})[0] != [], True)         # a boolean is not an integer
        self.assertEqual(validate(1.5, {"type": "integer"})[0] != [], True)
        self.assertEqual(validate(2, {"type": "number"})[0], [])
        self.assertEqual(validate(None, {"type": ["string", "null"]})[0], [])

    def test_hostile_json_never_raises(self):
        start = time.perf_counter()
        for text in ("```json\n" + "[" * 50_000 + "\n```", "```json\n" + "9" * 10_000 + "\n```", "```json\n" * 5000, "{" * 10_000):
            run_checks(text, Context(json_schema=SCHEMA))
        self.assertLess(time.perf_counter() - start, 3.0)

    def test_schema_limits(self):
        self.assertIsNone(schema_problem(SCHEMA))
        deep = node = {}
        for _ in range(40):
            node["properties"] = {"x": {}}
            node = node["properties"]["x"]
        self.assertIsNotNone(schema_problem(deep))
        self.assertIsNotNone(schema_problem({"x": "y" * 30_000}))
        self.assertIsNotNone(schema_problem([]))


class PythonSyntaxTests(unittest.TestCase):
    def test_parse_only_and_weak(self):
        ok = run_checks("```python\nprint(1)\n```")[0]
        self.assertEqual((ok.status, ok.weak), (CONFIRMED, True))
        bad = run_checks("```python\ndef f(:\n```")[0]
        self.assertEqual((bad.status, bad.detail), (REFUTED, "syntax error on line 1"))

    def test_code_is_never_executed(self):
        marker = []
        run_checks("```python\nimport os\nos.environ['MIE_TEST_RAN'] = '1'\n__import__('sys').modules[__name__].x = 1\n```")
        import os
        self.assertNotIn("MIE_TEST_RAN", os.environ)
        self.assertEqual(marker, [])

    def test_hostile_blocks(self):
        start = time.perf_counter()
        for text in ("```python\n" * 5000, "```python\n" + "(" * 30_000 + "\n```", "```python\n\x00\n```"):
            run_checks(text)
        self.assertLess(time.perf_counter() - start, 3.0)


class InterfaceTests(unittest.TestCase):
    def test_a_failing_verifier_is_inconclusive_and_the_others_still_run(self):
        class Broken(Verifier):
            name = "broken"

            def check(self, text, ctx):
                raise ValueError("boom")

        class Fixed(Verifier):
            name = "fixed"

            def check(self, text, ctx):
                return [Check("fixed", "claim", CONFIRMED)]
        out = run_checks("x", verifiers=[Broken(), Fixed()])
        self.assertEqual([(c.verifier, c.status) for c in out], [("broken", INCONCLUSIVE), ("fixed", CONFIRMED)])

    def test_nothing_to_check(self):
        self.assertEqual(run_checks(None), [])
        self.assertEqual(run_checks("A plain sentence."), [])


class AssuranceTests(unittest.IsolatedAsyncioTestCase):
    async def test_agreement_alone_never_becomes_verified(self):
        ps = {n: FakeProvider(n, text="Paris is the capital of France.") for n in "ab"}
        ps["j"] = FakeProvider("j", text=judge_reply())
        r = await run_chat(ChatRequest(prompt="capital of France?", mode="consensus", max_providers=2, providers=["a", "b", "j"]), ps)
        a = r.assurance
        self.assertEqual(a["correctness"]["status"], "unverified")
        self.assertIn("agreement between models is not a check", a["correctness"]["note"])
        self.assertIn("not evidence that they are right", a["agreement"]["note"])
        self.assertNotIn("verified", {a["correctness"]["status"]} - {"unverified"})

    async def test_a_wrong_sum_is_flagged_even_when_every_model_agrees(self):
        ps = {n: FakeProvider(n, text="17 * 23 = 392") for n in "ab"}
        ps["j"] = FakeProvider("j", text=judge_reply(final="17 * 23 = 392"))
        r = await run_chat(ChatRequest(prompt="What is 17*23?", mode="consensus", max_providers=2, providers=["a", "b", "j"]), ps)
        self.assertEqual(r.assurance["correctness"]["status"], "refuted")
        self.assertEqual(r.assurance["per_answer"], {"a": {"confirmed": 0, "refuted": 1}, "b": {"confirmed": 0, "refuted": 1}})

    async def test_a_checked_claim_is_partly_verified_only(self):
        r = await run_chat(ChatRequest(prompt="q"), {"a": FakeProvider("a", text="17 * 23 = 391. Also Paris.")})
        self.assertEqual(r.assurance["correctness"]["status"], "partly verified")
        self.assertIn("rest of the answer is unverified", r.assurance["correctness"]["note"])

    async def test_the_request_schema_is_used(self):
        req = ChatRequest(prompt="q", json_schema=SCHEMA)
        r = await run_chat(req, {"a": FakeProvider("a", text='{"name": "x"}')})
        self.assertEqual(r.assurance["correctness"]["status"], "refuted")
        self.assertIn("missing 'age'", r.assurance["correctness"]["checks"][-1]["detail"])

    async def test_separate_measurements_come_from_the_judge(self):
        ps = {n: FakeProvider(n, text="one") for n in "ab"}
        ps["j"] = FakeProvider("j", text=judge_reply())
        r = await run_chat(ChatRequest(prompt="q", mode="consensus", max_providers=2, providers=["a", "b", "j"]), ps)
        self.assertIn("lexical_overlap", r.assurance["agreement"])
        self.assertIn("unsupported_claims", r.assurance["evidence"])
        self.assertIn("contradictions", r.assurance["consistency"])

    async def test_workflow_replies_are_not_checked_as_competing_answers(self):
        r = await run_chat(ChatRequest(prompt="q", mode="verify"), {n: FakeProvider(n, text="2 + 2 = 5") for n in "abc"})
        self.assertNotIn("per_answer", r.assurance)

    async def test_failure_to_build_it_cannot_break_an_answer(self):
        from unittest import mock
        with mock.patch("mie.orchestrator.build_assurance", side_effect=RuntimeError("x")), self.assertLogs("mie.orchestrator", "ERROR"):
            r = await run_chat(ChatRequest(prompt="q"), {"a": FakeProvider("a")})
        self.assertEqual((r.answer, r.assurance), ("ok", None))


class LedgerTests(unittest.TestCase):
    def test_independent_checks_of_each_answer_teach_the_ledger(self):
        resp = ChatResponse("consensus", "x", [ProviderResult("a", "m", True, text="x"), ProviderResult("b", "m", True, text="y")], [],
                            routing={"profile": {"kinds": ["reasoning"]}},
                            assurance={"correctness": {}, "per_answer": {"a": {"confirmed": 1, "refuted": 0}, "b": {"confirmed": 0, "refuted": 2}}})
        tool = sorted(o for o in outcomes_of(resp) if o[2] == "tool")
        self.assertEqual(tool, [("a", "reasoning", "tool", 1), ("b", "reasoning", "tool", 0)])


class RequestFieldTests(unittest.TestCase):
    def test_json_schema_is_validated(self):
        self.assertEqual(ChatRequest.from_json({"prompt": "x", "json_schema": SCHEMA}).json_schema, SCHEMA)
        self.assertIsNone(ChatRequest.from_json({"prompt": "x"}).json_schema)
        for bad in ([], "x", {"x": "y" * 30_000}, 5):
            with self.assertRaises(ValidationError):
                ChatRequest.from_json({"prompt": "x", "json_schema": bad})

    def test_the_cache_distinguishes_schemas(self):
        from mie.cache import ResponseCache
        a = ResponseCache.key(ChatRequest(prompt="q", temperature=0))
        b = ResponseCache.key(ChatRequest(prompt="q", temperature=0, json_schema=SCHEMA))
        self.assertNotEqual(a, b)


class CalibrationTests(unittest.TestCase):
    def test_accuracy_is_reported_by_how_much_the_models_agreed(self):
        from mie import evaluate as ev
        rows = [{"correct": c, "agreement": a, "answered": True, "calls": 1, "latency_s": 1, "category": "x"}
                for c, a in ((True, 0.9), (True, 0.8), (False, 0.7), (False, 0.1), (True, 0.4), (True, None))]
        cal = ev._diagnostics(rows)["calibration"]
        self.assertEqual(cal, {"high (>=0.6)": {"n": 3, "correct": 2}, "middle (0.3-0.6)": {"n": 1, "correct": 1},
                               "low (<0.3)": {"n": 1, "correct": 0}})
        line = " ".join(ev._diagnostic_lines({"consensus": ev._summarize(rows)}))
        self.assertIn("high (>=0.6) 2/3", line)
        self.assertIn("agreement tells you nothing", line)

    def test_old_reports_without_agreement_still_summarize(self):
        from mie import evaluate as ev
        self.assertEqual(ev._diagnostics([{"correct": True, "answered": True, "calls": 1, "latency_s": 1, "category": "x"}])["calibration"], {})


if __name__ == "__main__":
    unittest.main()
