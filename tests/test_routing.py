import unittest

from mie.providers.base import ProviderError
from mie.routing import classify, rank
from mie.schemas import ChatRequest
from tests.helpers import FakeProvider


def req(prompt="hello", **kw):
    return ChatRequest(prompt=prompt, **kw)


class ClassifyTests(unittest.TestCase):
    def test_kinds_and_complexity(self):
        self.assertEqual(classify(req("hi there")).kinds, ["general"])
        self.assertEqual(classify(req("hi there")).complexity, "low")
        p = classify(req("Fix this python bug and explain why it fails"))
        self.assertIn("code", p.kinds)
        self.assertEqual(p.complexity, "high")  # two kinds
        self.assertEqual(classify(req("x" * 900)).complexity, "high")
        self.assertIn("reasoning", classify(req("what is 17*23")).kinds)


class RankTests(unittest.TestCase):
    def test_tags_drive_ranking(self):
        ps = {"a": FakeProvider("a"), "b": FakeProvider("b", tags=["code"])}
        r = req("debug this python function")
        out = rank(classify(r), ps, r)
        self.assertEqual([p.name for p in out.ranked], ["b", "a"])

    def test_explicit_providers_keep_order(self):
        ps = {"a": FakeProvider("a"), "b": FakeProvider("b", tags=["code"])}
        r = req("debug this python function", providers=["a", "b"])
        self.assertEqual([p.name for p in rank(classify(r), ps, r).ranked], ["a", "b"])

    def test_privacy_filter(self):
        ps = {"a": FakeProvider("a", privacy="may-train"), "b": FakeProvider("b", privacy="no-training"),
              "c": FakeProvider("c")}
        r = req(privacy="no-training")
        out = rank(classify(r), ps, r)
        self.assertEqual([p.name for p in out.ranked], ["b"])
        self.assertIn("privacy", out.excluded["a"])
        self.assertIn("privacy", out.excluded["c"])  # unknown is not trusted

    def test_context_filter(self):
        ps = {"small": FakeProvider("small", context_tokens=500), "big": FakeProvider("big", context_tokens=100_000)}
        r = req("x" * 3000, max_tokens=1000)
        out = rank(classify(r), ps, r)
        self.assertEqual([p.name for p in out.ranked], ["big"])
        self.assertIn("context", out.excluded["small"])

    def test_unavailable_and_unknown_excluded(self):
        a = FakeProvider("a")
        a.health.record_failure(ProviderError("auth", "x"))
        r = req(providers=["a", "zzz", "b"])
        out = rank(classify(r), {"a": a, "b": FakeProvider("b")}, r)
        self.assertEqual([p.name for p in out.ranked], ["b"])
        self.assertEqual(set(out.excluded), {"a", "zzz"})

    def test_fast_tag_preferred_for_simple_tasks_strong_for_complex(self):
        ps = {"fast": FakeProvider("fast", tags=["fast"]), "strong": FakeProvider("strong", tags=["strong"])}
        r = req("hello")
        self.assertEqual(rank(classify(r), ps, r).ranked[0].name, "fast")
        r = req("Design a comprehensive architecture")
        self.assertEqual(rank(classify(r), ps, r).ranked[0].name, "strong")

    def test_to_dict_serializable(self):
        import json
        r = req()
        json.dumps(rank(classify(r), {"a": FakeProvider("a")}, r).to_dict())


if __name__ == "__main__":
    unittest.main()
