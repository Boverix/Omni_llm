"""`python -m mie` is the real entry point; it had no automated coverage, so these tests run it as a subprocess."""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

from tests.helpers import FakeUpstream

ROOT = Path(__file__).resolve().parent.parent


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_mie(env_extra, timeout=15):
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": str(ROOT), "MIE_ENV_FILE": "/nonexistent", "MIE_DB": "off", **env_extra}
    return subprocess.run([sys.executable, "-m", "mie"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)


class StartupRefusalTests(unittest.TestCase):
    def test_non_local_host_needs_token_and_allowed_hosts(self):
        r = run_mie({"HOST": "0.0.0.0"})
        self.assertEqual(r.returncode, 2)
        self.assertIn("APP_TOKEN of at least 16", r.stderr)
        self.assertIn("MIE_ALLOWED_HOSTS", r.stderr)
        self.assertNotIn("Traceback", r.stderr)

    def test_bad_port_is_a_message_not_a_traceback(self):
        for bad in ("abc", "0", "70000", "-1", ""):
            r = run_mie({"PORT": bad}) if bad else run_mie({"PORT": " "})
            self.assertEqual(r.returncode, 2, bad)
            self.assertIn("PORT must be", r.stderr)
            self.assertNotIn("Traceback", r.stderr)

    def test_port_already_in_use_is_reported_cleanly(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            s.listen(1)
            r = run_mie({"PORT": str(s.getsockname()[1])})
        self.assertEqual(r.returncode, 2)
        self.assertIn("cannot listen on 127.0.0.1", r.stderr)
        self.assertNotIn("Traceback", r.stderr)

    def test_unwritable_database_path_is_reported_cleanly(self):
        r = run_mie({"MIE_DB": "/proc/definitely/not/writable.db", "PORT": str(free_port())})
        self.assertEqual(r.returncode, 2)
        self.assertIn("cannot open the usage database", r.stderr)
        self.assertNotIn("Traceback", r.stderr)


class RunningServerTests(unittest.TestCase):
    def setUp(self):
        self.up = FakeUpstream()
        self.addCleanup(self.up.close)
        self.up.json(200, {"choices": [{"message": {"content": "pong"}, "finish_reason": "stop"}], "usage": {"total_tokens": 4}})
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def start(self, **extra):
        self.port = free_port()
        envfile = Path(self.tmp.name, ".env")
        envfile.write_text(f"GROQ_API_KEY=k\nGROQ_MODEL=m   # comment is ignored\nGROQ_BASE_URL={self.up.url}\n")
        env = {"PATH": os.environ["PATH"], "PYTHONPATH": str(ROOT), "MIE_ENV_FILE": str(envfile), "PORT": str(self.port),
               "MIE_DB": str(Path(self.tmp.name, "mie.db")), **extra}
        self.proc = subprocess.Popen([sys.executable, "-m", "mie"], cwd=self.tmp.name, env=env, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True)
        self.addCleanup(self.stop)
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/health", timeout=1).read()
                return
            except OSError:
                time.sleep(0.1)
        self.fail("server did not start: " + self.proc.stderr.read(500))

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.proc.stdout.close()
        self.proc.stderr.close()

    def call(self, path, body=None):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=None if body is None else json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.load(r)

    def test_serves_chat_with_the_env_file_parsed_and_records_to_the_database(self):
        self.start()
        self.assertEqual(self.call("/api/health"), {"status": "ok", "providers": 1})
        self.assertEqual(self.call("/api/providers")[0]["model"], "m")                  # inline comment stripped from .env
        r = self.call("/api/chat", {"prompt": "ping"})
        self.assertEqual(r["answer"], "pong")
        self.assertEqual(self.call("/api/metrics")["totals"], {"runs": 1, "calls": 1})
        self.assertTrue(Path(self.tmp.name, "mie.db").exists())                          # created in the working directory, owner-only
        self.assertEqual(oct(Path(self.tmp.name, "mie.db").stat().st_mode & 0o777), "0o600")

    def test_token_is_enforced_when_configured(self):
        self.start(APP_TOKEN="t" * 24)
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.call("/api/providers")
        self.assertEqual(cm.exception.code, 401)


if __name__ == "__main__":
    unittest.main()
