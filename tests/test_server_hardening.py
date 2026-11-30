"""Regression tests for the server findings from the audit (idle connections, proxy header spoofing)."""
import contextlib
import io
import json
import socket
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest import mock

from mie.security import Security, from_env
from mie.server import Handler, Server
from tests.helpers import FakeProvider


def start(security=None, token=""):
    srv = Server(("127.0.0.1", 0), {"a": FakeProvider("a", text="hi")}, token, None, security or Security(rate_per_min=100000, chat_per_min=100000))
    threading.Thread(target=lambda: srv.serve_forever(0.02), daemon=True).start()
    return srv


def get(port, path="/api/health", headers=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


class ClientKeyTests(unittest.TestCase):
    """X-Forwarded-For handling: a reverse proxy APPENDS the address it saw, so only the right-hand entries are trustworthy."""

    def test_ignored_unless_proxy_is_trusted(self):
        s = Security()
        self.assertEqual(s.client_key("10.0.0.1", "1.2.3.4"), "10.0.0.1")

    def test_rightmost_entry_is_used_so_a_forged_first_hop_does_not_count(self):
        s = Security(trust_proxy=True)
        self.assertEqual(s.client_key("10.0.0.1", "1.2.3.4, 203.0.113.7"), "203.0.113.7")        # nginx $proxy_add_x_forwarded_for
        self.assertEqual(s.client_key("10.0.0.1", "203.0.113.7"), "203.0.113.7")                  # proxy that replaces the header
        self.assertEqual(s.client_key("10.0.0.1", "9.9.9.9, 8.8.8.8, 203.0.113.7"), "203.0.113.7")

    def test_two_trusted_proxies(self):
        s = Security(trust_proxy=True, trusted_proxies=2)
        self.assertEqual(s.client_key("10.0.0.1", "6.6.6.6, 203.0.113.7, 10.0.0.2"), "203.0.113.7")
        self.assertEqual(s.client_key("10.0.0.1", "10.0.0.2"), "10.0.0.1")        # fewer entries than expected hops: do not trust

    def test_junk_is_rejected_and_ipv6_normalised(self):
        s = Security(trust_proxy=True)
        for junk in ("unknown", "<script>", "203.0.113.7:8080", "", " , ", "999.1.1.1", "a" * 500):
            self.assertEqual(s.client_key("10.0.0.1", junk), "10.0.0.1", junk)
        self.assertEqual(s.client_key("10.0.0.1", "2001:DB8:0:0:0:0:0:1"), "2001:db8::1")

    def test_env_configuration(self):
        s = from_env({"MIE_TRUST_PROXY": "1", "MIE_TRUSTED_PROXIES": "2", "MIE_MAX_CONNECTIONS": "10"})
        self.assertEqual((s.trust_proxy, s.trusted_proxies, s.max_connections), (True, 2, 10))
        s = from_env({})
        self.assertEqual((s.trust_proxy, s.trusted_proxies, s.max_connections), (False, 1, 64))
        self.assertEqual(from_env({"MIE_TRUSTED_PROXIES": "0"}).trusted_proxies, 1)               # nonsense falls back to the safe value

    def test_forged_forwarded_for_no_longer_defeats_the_lockout(self):
        srv = start(Security(trust_proxy=True, auth_max_failures=3, auth_lockout=60), token="t" * 24)
        self.addCleanup(lambda: (srv.shutdown(), srv.server_close()))
        codes = [get(srv.server_port, "/api/providers", {"Authorization": "Bearer wrong", "X-Forwarded-For": f"9.9.9.{i}, 203.0.113.7"})
                 for i in range(6)]
        self.assertEqual(codes[:3], [401, 401, 401])
        self.assertIn(429, codes[3:])                       # same real client behind the forged first hop: locked out


class ConnectionHandlingTests(unittest.TestCase):
    def test_timed_out_idle_connection_is_handled_quietly(self):
        err = io.StringIO()
        with mock.patch.object(Handler, "timeout", 0.3), contextlib.redirect_stderr(err):
            srv = start()
            try:
                idle = socket.create_connection(("127.0.0.1", srv.server_port))
                time.sleep(0.9)                              # longer than the handler timeout
                idle.close()
                self.assertEqual(get(srv.server_port), 200)
            finally:
                srv.shutdown(); srv.server_close()
        self.assertEqual(err.getvalue(), "")                 # previously: AttributeError traceback per idle connection

    def test_connection_cap_refuses_extra_connections_and_recovers(self):
        srv = start(Security(max_connections=3, rate_per_min=100000))
        self.addCleanup(lambda: (srv.shutdown(), srv.server_close()))
        held = [socket.create_connection(("127.0.0.1", srv.server_port)) for _ in range(3)]
        time.sleep(0.3)
        extra = socket.create_connection(("127.0.0.1", srv.server_port))
        extra.settimeout(3)
        self.assertTrue(extra.recv(200).startswith(b"HTTP/1.1 503"))
        extra.close()
        for s in held:
            s.close()
        time.sleep(0.5)
        self.assertEqual(get(srv.server_port), 200)          # slots were released

    def test_many_idle_connections_never_exceed_the_cap_of_threads(self):
        srv = start(Security(max_connections=8, rate_per_min=100000))
        self.addCleanup(lambda: (srv.shutdown(), srv.server_close()))
        before = threading.active_count()
        socks = [socket.create_connection(("127.0.0.1", srv.server_port)) for _ in range(60)]
        time.sleep(0.5)
        self.assertLessEqual(threading.active_count() - before, 8 + 2)
        for s in socks:
            s.close()

    def test_pre_request_timeout_is_short_but_bodies_get_longer(self):
        self.assertLessEqual(Handler.timeout, 10)
        self.assertGreater(Handler.BODY_TIMEOUT, Handler.timeout)

    def test_stdlib_traceback_printing_is_replaced(self):
        srv = start()
        self.addCleanup(lambda: (srv.shutdown(), srv.server_close()))
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertLogs("mie.server", level="WARNING") as cm:
            try:
                raise ValueError("secret-ish detail")
            except ValueError:
                srv.handle_error(None, ("127.0.0.1", 1))
        self.assertEqual(err.getvalue(), "")
        self.assertNotIn("secret-ish", "\n".join(cm.output))
        self.assertIn("ValueError", "\n".join(cm.output))


if __name__ == "__main__":
    unittest.main()
