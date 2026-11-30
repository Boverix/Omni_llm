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

    def test_nvidia_preset(self):
        self.assertEqual(build_providers({"NVIDIA_API_KEY": "k"}), {})
        self.assertEqual(build_providers({"NVIDIA_MODEL": "meta/llama-x"}), {})
        p = build_providers({"NVIDIA_API_KEY": "k", "NVIDIA_MODEL": "meta/llama-x"})["nvidia"]
        self.assertEqual((p.base_url, p.model, p.privacy), ("https://integrate.api.nvidia.com/v1", "meta/llama-x", "unknown"))
        self.assertEqual(build_providers({"NVIDIA_API_KEY": "k", "NVIDIA_MODEL": "m", "NVIDIA_RPD": "100",
                                          "NVIDIA_PRIVACY": "no-training"})["nvidia"].privacy, "no-training")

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

    def parse(self, text):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d, ".env")
            f.write_text(text)
            env = {}
            load_env_file(f, env)
            return env

    def test_inline_comments(self):
        env = self.parse("A=http://192.168.1.150:8080/v1       # llama.cpp: http://localhost:8080/v1\n"
                         "B=value # note\nC=\"quoted # not a comment\"   # but this is\nD='single' # c\n"
                         "E=http://x/page#anchor\nF=abc#def\nG= spaced   \nH=  # only a comment\nI=\"unterminated\n")
        self.assertEqual(env["A"], "http://192.168.1.150:8080/v1")
        self.assertEqual(env["B"], "value")
        self.assertEqual(env["C"], "quoted # not a comment")
        self.assertEqual(env["D"], "single")
        self.assertEqual(env["E"], "http://x/page#anchor")      # no whitespace before '#': part of the value
        self.assertEqual(env["F"], "abc#def")
        self.assertEqual(env["G"], "spaced")
        self.assertEqual(env["H"], "")
        self.assertEqual(self.parse("COLOR=#fff\n")["COLOR"], "#fff")
        self.assertEqual(env["I"], '"unterminated')

    def test_the_real_world_env_file(self):
        env = self.parse("HOST=192.168.1.101\nLLAMACPP_MODEL=qwen3   # llama.cpp\nLLAMACPP_API_KEY= xxxx\n"
                         "GEMINI_API_KEY= xxxx\nGEMINI_MODEL=gemini-3.5-flash-lite\nGROQ_API_KEY=\n")
        self.assertEqual((env["LLAMACPP_MODEL"], env["LLAMACPP_API_KEY"], env["GROQ_API_KEY"]), ("qwen3", "xxxx", ""))
        from mie.providers.registry import build_providers
        self.assertEqual(set(build_providers(env)), {"gemini", "llamacpp"})

    def test_missing_file_is_fine(self):
        self.assertEqual(load_env_file("/nonexistent/.env", {}), 0)


if __name__ == "__main__":
    unittest.main()
