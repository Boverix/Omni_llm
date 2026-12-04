"""Several models behind one provider account: `<NAME>_MODEL_<TIER>` adds an instance `<name>:<tier>`."""
import unittest

from mie.calls import _call
from mie.providers.registry import build_providers
from mie.routing import classify, rank
from mie.schemas import ChatRequest
from mie import smoke
from tests.helpers import FakeProvider

BASE = {"GROQ_API_KEY": "k", "GROQ_MODEL": "small-model"}


class BuildTests(unittest.TestCase):
    def test_a_tier_is_its_own_instance_with_its_own_counters(self):
        ps = build_providers({**BASE, "GROQ_MODEL_STRONG": "big-model", "GROQ_MODEL_FAST": "tiny-model"})
        self.assertEqual(sorted(ps), ["groq", "groq:fast", "groq:strong"])
        self.assertEqual((ps["groq"].model, ps["groq:strong"].model), ("small-model", "big-model"))
        self.assertIsNot(ps["groq"].health, ps["groq:strong"].health)
        self.assertEqual(ps["groq:strong"].base_url, ps["groq"].base_url)
        self.assertEqual(ps["groq:strong"]._api_key, "k")

    def test_the_tier_name_becomes_a_routing_tag(self):
        ps = build_providers({**BASE, "GROQ_MODEL_STRONG": "big"})
        self.assertIn("strong", ps["groq:strong"].tags)
        self.assertNotIn("strong", ps["groq"].tags)

    def test_the_provider_does_not_need_a_plain_model(self):
        ps = build_providers({"GROQ_API_KEY": "k", "GROQ_MODEL_STRONG": "big"})
        self.assertEqual(list(ps), ["groq:strong"])

    def test_without_a_key_no_instance_exists(self):
        self.assertEqual(build_providers({"GROQ_MODEL_STRONG": "big", "GROQ_MODEL": "m"}), {})

    def test_limits_are_inherited_and_can_be_overridden_per_tier(self):
        ps = build_providers({**BASE, "GROQ_MODEL_STRONG": "big", "GROQ_RPM": "30", "GROQ_RPD": "1000",
                              "GROQ_STRONG_RPM": "5", "GROQ_STRONG_TAGS": "code, reasoning", "GROQ_CONTEXT": "8000"})
        self.assertEqual((ps["groq"].health.rpm_limit, ps["groq:strong"].health.rpm_limit), (30, 5))
        self.assertEqual(ps["groq:strong"].health.rpd_limit, 1000)          # inherited
        self.assertEqual(ps["groq:strong"].context_tokens, 8000)
        self.assertTrue({"strong", "code", "reasoning"} <= ps["groq:strong"].tags)
        self.assertNotIn("code", ps["groq"].tags)

    def test_empty_and_malformed_tier_settings_are_ignored(self):
        ps = build_providers({**BASE, "GROQ_MODEL_": "x", "GROQ_MODEL_EMPTY": "  ", "GROQ_MODEL_A-B": "x", "GROQ_MODEL_OK": "m"})
        self.assertEqual(sorted(ps), ["groq", "groq:ok"])

    def test_prefer_can_name_an_instance(self):
        ps = build_providers({**BASE, "GROQ_MODEL_STRONG": "big", "MIE_PREFER": "groq:strong,groq"})
        self.assertEqual((ps["groq:strong"].priority, ps["groq"].priority), (0, 1))
        r = ChatRequest(prompt="hello")
        self.assertEqual([p.name for p in rank(classify(r), ps, r).ranked], ["groq:strong", "groq"])

    def test_a_local_provider_tier_keeps_the_privacy_rules(self):
        ps = build_providers({"OLLAMA_MODEL": "a", "OLLAMA_MODEL_BIG": "b"})
        self.assertEqual({p.privacy for p in ps.values()}, {"no-training"})
        self.assertTrue(all("local" in p.tags for p in ps.values()))
        far = build_providers({"OLLAMA_MODEL": "a", "OLLAMA_MODEL_BIG": "b", "OLLAMA_BASE_URL": "http://10.0.0.5:11434/v1"})
        self.assertEqual({p.privacy for p in far.values()}, {"unknown"})


class BehaviourTests(unittest.IsolatedAsyncioTestCase):
    async def test_a_cooldown_on_one_tier_leaves_the_other_usable(self):
        from mie.providers.base import ProviderError
        ps = build_providers({**BASE, "GROQ_MODEL_STRONG": "big"})
        ps["groq:strong"].health.record_failure(ProviderError("rate_limit", "x", 30))
        r = ChatRequest(prompt="hello")
        routing = rank(classify(r), ps, r)
        self.assertEqual([p.name for p in routing.ranked], ["groq"])
        self.assertIn("groq:strong", routing.excluded)


class SmokeMessageTests(unittest.TestCase):
    def test_messages_name_the_setting_that_holds_the_tier_model(self):
        ps = build_providers({**BASE, "GROQ_MODEL_STRONG": "http://x"})
        warn = smoke._name_warnings(ps["groq:strong"])
        self.assertTrue(any("GROQ_MODEL_STRONG" in w and "GROQ_BASE_URL" in w for w in warn), warn)
        out = {"suggested_model": None}
        smoke._explain_failure(ps["groq:strong"], type("R", (), {"error_kind": "bad_request", "error": "x"})(), out)
        self.assertIn("GROQ_MODEL_STRONG", out["hint"])
        self.assertNotIn("GROQ:STRONG", out["hint"])


if __name__ == "__main__":
    unittest.main()
