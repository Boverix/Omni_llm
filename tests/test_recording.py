import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mie import evaluate as ev
from mie import smoke
from mie.calls import CallEvent, add_observer, list_models_tracked
from mie.providers.base import ProviderError, ProviderHealth
from mie.providers.openai_compat import OpenAICompatProvider
from mie.recording import attach_cli_recording, db_path, open_telemetry
from mie.store import Store
from mie.telemetry import Telemetry
from tests.helpers import FakeProvider, FakeUpstream


class SharedUsageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = str(Path(self.tmp.name, "usage.db"))

    def tel(self, **kw):
        t = Telemetry(Store(self.path), **kw)
        self.addCleanup(t.store.close)
        return t

    def test_another_process_calls_become_visible_after_the_resync_interval(self):
        server, cli = self.tel(resync_seconds=0), self.tel()
        for _ in range(3):
            cli.on_call(CallEvent("groq", "m", True, 5, usage={"total_tokens": 10}))
        self.assertEqual(server._usage("groq")["calls_today"], 3)           # the server never saw these calls itself
        self.assertEqual(server._usage("groq")["tokens_today"], 30)

    def test_no_resync_inside_the_interval(self):
        server, cli = self.tel(resync_seconds=3600), self.tel()
        cli.on_call(CallEvent("groq", "m", True, 5))
        self.assertEqual(server._usage("groq")["calls_today"], 0)

    def test_a_daily_cap_is_enforced_across_processes(self):
        server, cli = self.tel(resync_seconds=0), self.tel()
        p = FakeProvider("groq")
        p.health = ProviderHealth(rpd_limit=2)
        server.attach({"groq": p})
        self.addCleanup(server.detach)
        self.assertIsNone(p.health.unavailable_reason())
        for _ in range(2):
            cli.on_call(CallEvent("groq", "m", True, 5))
        self.assertIn("daily request cap", p.health.unavailable_reason())

    def test_a_broken_database_never_breaks_the_probe(self):
        t = self.tel(resync_seconds=0)
        t.store.close()
        self.assertEqual(t._usage("x")["calls_today"], 0)


class OpenTelemetryTests(unittest.TestCase):
    def test_paths_and_modes(self):
        self.assertEqual(db_path({}), "mie.db")
        self.assertEqual(db_path({"MIE_DB": "  "}), "mie.db")
        self.assertEqual(db_path({"MIE_DB": "x.db"}), "x.db")
        self.assertIsNone(open_telemetry({"MIE_DB": "off"}, memory_if_off=False))
        t = open_telemetry({"MIE_DB": "off"})
        self.addCleanup(t.store.close)
        self.assertEqual(t.store.path, ":memory:")
        self.assertIsNone(attach_cli_recording({}, {"MIE_DB": "off"}))
        self.assertIsNone(attach_cli_recording({}, {"MIE_DB": "x.db"}, disabled=True))

    def test_retention_from_env(self):
        t = open_telemetry({"MIE_DB": "off", "MIE_RETENTION_DAYS": "30"})
        self.addCleanup(t.store.close)
        self.assertEqual(t.retention_days, 30)


class CliRecordingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = str(Path(self.tmp.name, "usage.db"))
        self.up = FakeUpstream()
        self.addCleanup(self.up.close)
        self.up.json(200, {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}], "usage": {"total_tokens": 9}})
        self.env = {"MIE_ENV_FILE": "/nonexistent", "MIE_DB": self.path, "GROQ_API_KEY": "k", "GROQ_MODEL": "m", "GROQ_BASE_URL": self.up.url}

    def usage(self):
        s = Store(self.path)
        try:
            return s.usage_since(0)
        finally:
            s.close()

    def run_cli(self, fn, argv):
        with mock.patch.dict(os.environ, self.env, clear=True), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return fn(argv)

    def test_smoke_records_its_requests_by_default(self):
        self.assertEqual(self.run_cli(smoke.main, ["--no-models"]), 0)
        self.assertEqual(self.usage(), {"groq": {"calls": 1, "tokens": 9}})

    def test_no_record_flag_leaves_the_database_alone(self):
        self.assertEqual(self.run_cli(smoke.main, ["--no-models", "--no-record"]), 0)
        self.assertEqual(self.usage(), {})

    def test_evaluate_records_every_call_it_makes(self):
        argv = ["--limit", "2", "--modes", "", "--yes", "--no-preflight", "--out", str(Path(self.tmp.name, "r.json"))]
        self.assertEqual(self.run_cli(ev.main, argv), 0)
        self.assertEqual(self.usage()["groq"]["calls"], 2)

    def test_models_listing_counts_as_a_provider_request(self):
        self.up.json(200, {"data": [{"id": "a"}]})
        self.assertEqual(self.run_cli(smoke.main, ["--list", "groq"]), 0)
        self.assertEqual(self.usage()["groq"]["calls"], 1)

    def test_a_used_up_daily_cap_makes_evaluate_skip_the_provider(self):
        env = {**self.env, "GROQ_RPD": "1"}
        with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            smoke.main(["--no-models"])                                                    # uses the single allowed request
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = ev.main(["--limit", "1", "--modes", "", "--yes", "--out", str(Path(self.tmp.name, "r.json"))])
        self.assertEqual(code, 2)
        self.assertIn("daily request cap", out.getvalue())
        self.assertEqual(self.usage()["groq"]["calls"], 1)                                # nothing further was spent


class TrackedModelListTests(unittest.IsolatedAsyncioTestCase):
    async def test_events_for_success_and_failure_and_no_health_penalty(self):
        up = FakeUpstream()
        self.addCleanup(up.close)
        events = []
        off = add_observer(events.append)
        self.addCleanup(off)
        p = OpenAICompatProvider("g", up.url, "k", "m")
        up.json(200, {"data": [{"id": "x"}]})
        self.assertEqual(await list_models_tracked(p), ["x"])
        up.json(401, {"error": {"message": "bad"}})
        with self.assertRaises(ProviderError):
            await list_models_tracked(p)
        self.assertEqual([(e.provider, e.ok, e.error_kind) for e in events], [("g", True, None), ("g", False, "auth")])
        self.assertIsNone(p.health.unavailable_reason())                                  # a failing /models is not a failing provider


if __name__ == "__main__":
    unittest.main()
