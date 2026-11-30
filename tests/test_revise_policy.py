import json
import unittest

from mie.orchestrator import run_chat
from mie.schemas import ChatRequest, ValidationError
from mie.workflows import _revision_allowed
from tests.helpers import FakeProvider
from tests.test_workflows import providers, role, team

Q = "What is 17*23?"


class PolicyRuleTests(unittest.TestCase):
    def test_truth_table(self):
        table = {
            ("any", frozenset()): False,
            ("any", frozenset({"critic"})): True,
            ("any", frozenset({"verification"})): True,
            ("agreement", frozenset()): False,
            ("agreement", frozenset({"critic"})): False,                  # one model's opinion is not enough
            ("agreement", frozenset({"verification"})): False,
            ("agreement", frozenset({"critic", "verification"})): True,   # two independent reviewers agree
            ("agreement", frozenset({"tool"})): True,                     # ground truth always counts
            ("tool", frozenset({"critic", "verification", "security"})): False,
            ("tool", frozenset({"tool"})): True,
            ("tool", frozenset({"tool", "critic"})): True,
        }
        for (policy, sources), expected in table.items():
            self.assertEqual(_revision_allowed(policy, set(sources)), expected, (policy, sorted(sources)))

    def test_request_validation(self):
        self.assertEqual(ChatRequest.from_json({"prompt": "x"}).revise_when, "any")
        for good in ("any", "agreement", "tool"):
            self.assertEqual(ChatRequest.from_json({"prompt": "x", "revise_when": good}).revise_when, good)
        for bad in ("always", "", 3, None, True):
            with self.assertRaises(ValidationError):
                ChatRequest.from_json({"prompt": "x", "revise_when": bad})


class PolicyBehaviourTests(unittest.IsolatedAsyncioTestCase):
    async def run_verify(self, policy, **team_kw):
        ps = providers(**team_kw)
        r = await run_chat(ChatRequest(prompt=Q, mode="verify", revise_when=policy), ps)
        return r, ps

    async def test_a_lone_opinion_overrules_the_draft_only_under_the_original_policy(self):
        r, _ = await self.run_verify("any", crit="major", final="REWRITTEN")
        self.assertEqual((r.answer, r.workflow["revised"], r.workflow["revision_sources"]), ("REWRITTEN", True, ["critic"]))
        for policy in ("agreement", "tool"):
            r, _ = await self.run_verify(policy, crit="major", final="REWRITTEN")
            w = r.workflow
            self.assertEqual(r.answer, "17*23 = 391", policy)                    # the draft stands
            self.assertEqual((w["revised"], w["revision_blocked"], w["revise_policy"]), (False, True, policy))
            self.assertEqual(w["open_issues"], w["revision_reasons"])             # the concerns are still reported
            self.assertEqual([s["agent"] for s in w["stages"]], ["reasoning", "verification", "critic"])
            self.assertEqual(r.calls, 3)                                          # no synthesis call was spent

    async def test_two_independent_reviewers_agreeing_is_enough_for_agreement_but_not_for_tool(self):
        r, _ = await self.run_verify("agreement", crit="major", verdict="fail", final="REWRITTEN")
        self.assertEqual((r.answer, sorted(r.workflow["revision_sources"])), ("REWRITTEN", ["critic", "verification"]))
        r, _ = await self.run_verify("tool", crit="major", verdict="fail", final="REWRITTEN")
        self.assertEqual((r.answer, r.workflow["revision_blocked"]), ("17*23 = 391", True))

    async def test_calculator_evidence_overrules_under_every_policy(self):
        for policy in ("any", "agreement", "tool"):
            r, _ = await self.run_verify(policy, draft="17*23 = 392", checks=[("17*23", "392")], final="17*23 = 391")
            self.assertEqual((r.answer, r.workflow["revised"]), ("17*23 = 391", True), policy)
            self.assertIn("tool", r.workflow["revision_sources"])

    async def test_nothing_to_revise_reports_empty_sources(self):
        r, _ = await self.run_verify("tool")
        w = r.workflow
        self.assertEqual((w["revision_sources"], w["revision_blocked"], w["revised"]), ([], False, False))

    async def test_security_findings_count_as_their_own_source(self):
        sec = [{"title": "SQL injection", "severity": "critical", "detail": "d", "fix": "f"}]
        ps = providers(draft="def f(q): return db.execute('..'+q)", sec=sec, final="parameterized", crit="major")
        r = await run_chat(ChatRequest(prompt="Write a python function using sql", mode="agents", revise_when="agreement"), ps)
        self.assertEqual((r.answer, sorted(r.workflow["revision_sources"])), ("parameterized", ["critic", "security"]))


if __name__ == "__main__":
    unittest.main()
