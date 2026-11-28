import tempfile
import unittest
from pathlib import Path

from mie.config import load_env_file
from mie.providers.registry import build_providers


class RegistryTests(unittest.TestCase):
    def test_requires_key_and_model(self):
        self.assertEqual(build_providers({"GROQ_API_KEY": "k"}), {})
        self.assertEqual(build_providers({"GROQ_MODEL": "m"}), {})
        self.assertEqual(set(build_providers({"GROQ_API_KEY": "k", "GROQ_MODEL": "m"})), {"groq"})

    def test_cloudflare_needs_account(self):
        env = {"CLOUDFLARE_API_KEY": "k", "CLOUDFLARE_MODEL": "m"}
        self.assertEqual(build_providers(env), {})
        p = build_providers({**env, "CLOUDFLARE_ACCOUNT_ID": "abc"})["cloudflare"]
        self.assertIn("/accounts/abc/ai/v1", p.base_url)

    def test_rpm_and_base_url_override(self):
        p = build_providers({"GROQ_API_KEY": "k", "GROQ_MODEL": "m", "GROQ_RPM": "20",
                             "GROQ_BASE_URL": "http://x/v1"})["groq"]
        self.assertEqual((p.health.rpm_limit, p.base_url), (20, "http://x/v1"))


class ConfigTests(unittest.TestCase):
    def test_env_file_parsing_and_precedence(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d, ".env")
            f.write_text('# c\nA=1\nB="two words"\nexport C=3\nEMPTY=\nBAD LINE\nKEEP=file\n')
            env = {"KEEP": "real"}
            load_env_file(f, env)
        self.assertEqual(env, {"KEEP": "real", "A": "1", "B": "two words", "C": "3", "EMPTY": ""})

    def test_missing_file_is_fine(self):
        self.assertEqual(load_env_file("/nonexistent/.env", {}), 0)


if __name__ == "__main__":
    unittest.main()
