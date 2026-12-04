"""Documentation that cannot silently go stale: every setting the code reads must be documented, and the sample files must
keep the properties the guide depends on."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG = (ROOT / "docs" / "CONFIGURATION.md").read_text()
DEPLOY = (ROOT / "docs" / "DEPLOYMENT.md").read_text()


def env_names_in_code() -> set[str]:
    found = set()
    for f in (ROOT / "mie").rglob("*.py"):
        src = f.read_text()
        found |= set(re.findall(r'(?:env|environ)\.get\(\s*["\']([A-Z][A-Z0-9_]+)["\']', src))
        found |= set(re.findall(r'\b(?:num|_int|_float|_env_float)\((?:env,\s*)?["\']([A-Z][A-Z0-9_]+)["\']', src))
        found |= {"<NAME>_" + m for m in re.findall(r'f"\{name\.upper\(\)\}_([A-Z_]+)"', src)}
        for m in re.findall(r'_get\(env, name, tier, "([A-Z_]+)"\)', src):      # per-provider setting, tier may override it
            found |= {f"<NAME>_{m}", f"<NAME>_<TIER>_{m}"}
    found = {"<NAME>_MODEL_<TIER>" if n == "<NAME>_MODEL_" else n for n in found}   # f"{name.upper()}_MODEL_{tier}"
    return found


class ConfigurationReferenceTests(unittest.TestCase):
    def test_every_setting_the_code_reads_is_documented(self):
        names = env_names_in_code()
        self.assertGreater(len(names), 25)                         # the scan itself must be finding things
        missing = sorted(n for n in names if f"`{n}`" not in CONFIG)
        self.assertEqual(missing, [], "add these to docs/CONFIGURATION.md")

    def test_every_documented_setting_still_exists(self):
        documented = set(re.findall(r"^\| `([A-Z<][A-Z0-9_<>]+)`", CONFIG, re.M))
        stale = sorted(documented - env_names_in_code())
        self.assertEqual(stale, [], "documented but no longer read by the code")

    def test_example_env_file_mentions_the_main_settings(self):
        example = (ROOT / ".env.example").read_text()
        for name in ("APP_TOKEN", "MIE_ALLOWED_HOSTS", "MIE_TRUST_PROXY", "MIE_TRUSTED_PROXIES", "MIE_MAX_CONNECTIONS",
                     "MIE_CACHE_TTL", "MIE_DB", "STORE_CONTENT", "SENSITIVE_FILTER", "JUDGE_PROVIDER", "NVIDIA_MODEL", "MIE_ADAPTIVE", "MIE_AUTO_MIN_HEADROOM", "MIE_AUTO_CONSENSUS_SHARE", "MODEL_<TIER>"):
            self.assertIn(name, example, name)


class DeploymentFilesTests(unittest.TestCase):
    def test_systemd_unit_has_the_sandboxing_and_settings_the_guide_describes(self):
        unit = (ROOT / "deploy" / "mie.service").read_text()
        for needle in ("[Unit]", "[Service]", "[Install]", "ExecStart=/usr/bin/python3 -m mie", "User=mie", "NoNewPrivileges=yes",
                       "ProtectSystem=strict", "ReadWritePaths=/var/lib/mie", "MIE_ENV_FILE=/etc/mie/mie.env", "Restart=on-failure"):
            self.assertIn(needle, unit, needle)
        self.assertNotIn("EnvironmentFile=", unit.replace("# Do NOT use systemd's EnvironmentFile", ""))   # see the comment in the file
        self.assertNotRegex(unit, r"(?im)^\s*(Environment=)?\w*(KEY|TOKEN)\w*=\S{8,}")                       # no secrets in a sample

    def test_nginx_example_has_the_four_details_that_matter(self):
        conf = (ROOT / "deploy" / "nginx.conf.example").read_text()
        code = "\n".join(l for l in conf.splitlines() if not l.strip().startswith("#"))
        self.assertIn("proxy_set_header Host $http_host;", code)                 # original host incl. port, for the Origin check
        self.assertIn("proxy_set_header X-Forwarded-For $remote_addr;", code)    # REPLACE the header
        self.assertNotIn("$proxy_add_x_forwarded_for", code)                     # appending would let clients forge the first hop
        self.assertIn("proxy_buffering off;", code)                              # server-sent events
        self.assertRegex(code, r"proxy_read_timeout\s+\d+s;")
        self.assertIn("client_max_body_size 1m;", code)

    def test_caddy_example_replaces_the_forwarded_address_and_flushes(self):
        conf = (ROOT / "deploy" / "Caddyfile.example").read_text()
        code = "\n".join(l for l in conf.splitlines() if not l.strip().startswith("#"))
        self.assertIn("header_up X-Forwarded-For {remote_host}", code)
        self.assertIn("flush_interval -1", code)

    def test_the_guide_covers_the_deployment_files_and_the_safety_settings(self):
        for needle in ("deploy/mie.service", "deploy/nginx.conf.example", "deploy/Caddyfile.example", "MIE_TRUST_PROXY",
                       "MIE_ALLOWED_HOSTS", "APP_TOKEN", "backup", "systemd-analyze", "could **not** be run", "/api/purge",
                       "Troubleshooting", "Checklist"):
            self.assertIn(needle, DEPLOY, needle)

    def test_every_relative_link_in_the_docs_points_at_a_real_file(self):
        for doc in (ROOT / "docs").glob("*.md"):
            for target in re.findall(r"\]\((?!http|#)([^)#]+)", doc.read_text()):
                self.assertTrue((doc.parent / target).exists(), f"{doc.name} -> {target}")


if __name__ == "__main__":
    unittest.main()
