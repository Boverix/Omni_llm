import json
import sqlite3
import threading
import unittest
import urllib.error
import urllib.request

from mie.conversations import Conversations
from mie.schemas import ChatRequest, ValidationError
from mie.security import Security
from mie.server import Server
from mie.store import Store
from mie.telemetry import Telemetry
from tests.helpers import FakeProvider

SENTINEL = "SENTINEL-CONVERSATION-TEXT-777"


class Clock:
    t = 1000.0
    def __call__(self): return self.t


class ConversationUnitTests(unittest.TestCase):
    def test_isolated_histories_and_turn_count(self):
        c = Conversations()
        self.assertEqual(c.append("a", "q1", "a1"), 1)
        self.assertEqual(c.append("a", "q2", "a2"), 2)
        c.append("b", "other", "reply")
        self.assertEqual([m.content for m in c.history("a")], ["q1", "a1", "q2", "a2"])
        self.assertEqual([m.content for m in c.history("b")], ["other", "reply"])
        self.assertEqual(c.history("missing"), [])

    def test_ttl_expiry_lru_and_caps(self):
        clock = Clock()
        c = Conversations(1, 2, clock=clock)
        c.append("a", "q", "a"); c.append("b", "q", "a"); c.append("c", "q", "a")
        self.assertEqual(c.history("a"), [])                                      # least recently used went
        clock.t += 3601
        self.assertEqual(c.history("b"), [])                                      # expired
        c = Conversations()
        for i in range(300):
            c.append("x", f"q{i}", "a")
        self.assertLessEqual(len(c.history("x")), 200)
        c.append("big", "q" * 300_000, "a" * 300_000)
        self.assertLessEqual(sum(len(m.content) for m in c.history("big")), 400_000)

    def test_disabled_and_busy_and_delete_and_info(self):
        self.assertFalse(Conversations(0).enabled)
        c = Conversations()
        self.assertTrue(c.acquire("a")); self.assertFalse(c.acquire("a")); c.release("a"); self.assertTrue(c.acquire("a"))
        c.append("a", SENTINEL, "x")
        self.assertNotIn(SENTINEL, json.dumps(c.info()))
        self.assertTrue(c.delete("a")); self.assertFalse(c.delete("a"))
        c.append("a", "q", "a")
        self.assertEqual(c.clear(), 1)

    def test_persistent_only_with_store_content(self):
        for flag, expect in ((False, False), (True, True)):
            store = Store(":memory:", store_content=flag)
            c = Conversations(store=store)
            c.append("a", "q", "ans")
            fresh = Conversations(store=store)
            self.assertEqual(bool(fresh.history("a")), expect)
            store.close()


class ConversationSchemaTests(unittest.TestCase):
    def test_validation(self):
        self.assertEqual(ChatRequest.from_json({"prompt": "q", "conversation_id": "new"}).conversation_id, "new")
        for bad in ({"conversation_id": "x"}, {"prompt": "q", "conversation_id": "bad id!"}, {"prompt": "q", "conversation_id": "a" * 65},
                    {"prompt": "q", "conversation_id": 5}, {"messages": [{"role": "user", "content": "q"}], "conversation_id": "x"},
                    {"prompt": "q", "stream_tokens": "yes"}):
            with self.assertRaises(ValidationError, msg=bad):
                ChatRequest.from_json(bad)


class ConversationServerTests(unittest.TestCase):
    def setUp(self):
        self.a = FakeProvider("a", text=lambda msgs: f"saw {len(msgs)}")
        self.srv_conv = Conversations()
        self.tel = Telemetry(Store())
        self.addCleanup(self.tel.store.close)
        self.start()

    def start(self):
        self.srv = Server(("127.0.0.1", 0), {"a": self.a}, "", self.tel, Security(rate_per_min=10**6, chat_per_min=10**6),
                          conversations=self.srv_conv)
        threading.Thread(target=lambda: self.srv.serve_forever(0.02), daemon=True).start()
        self.addCleanup(lambda: (self.srv.shutdown(), self.srv.server_close()))
        self.base = f"http://127.0.0.1:{self.srv.server_port}"

    def req(self, path, body=None):
        r = urllib.request.Request(self.base + path, data=None if body is None else json.dumps(body).encode(),
                                   headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(r, timeout=10) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def test_history_is_applied_and_isolated(self):
        s, first = self.req("/api/chat", {"prompt": "one", "conversation_id": "new"})
        cid = first["conversation"]["id"]
        self.assertEqual((s, first["conversation"]["turns"], first["answer"]), (200, 1, "saw 1"))
        _, second = self.req("/api/chat", {"prompt": "two", "conversation_id": cid})
        self.assertEqual((second["answer"], second["conversation"]["turns"]), ("saw 3", 2))
        _, other = self.req("/api/chat", {"prompt": "x", "conversation_id": "other"})
        self.assertEqual(other["answer"], "saw 1")                                    # nothing leaked from cid
        _, plain = self.req("/api/chat", {"prompt": "x"})
        self.assertNotIn("conversation", plain)                                       # the single-request interface is unchanged

    def test_conversation_requests_are_not_cached(self):
        for _ in range(2):
            self.req("/api/chat", {"prompt": "same", "temperature": 0, "conversation_id": "c"})
        self.assertEqual(self.a.calls, 2)

    def test_failed_turn_is_not_stored(self):
        self.a.error = __import__("mie.providers.base", fromlist=["ProviderError"]).ProviderError("server", "boom")
        self.req("/api/chat", {"prompt": "q", "conversation_id": "c"})
        self.assertEqual(self.srv_conv.history("c"), [])

    def test_busy_conversation_is_409(self):
        self.srv_conv.acquire("c")
        self.assertEqual(self.req("/api/chat", {"prompt": "q", "conversation_id": "c"})[0], 409)
        self.srv_conv.release("c")
        self.assertEqual(self.req("/api/chat", {"prompt": "q", "conversation_id": "c"})[0], 200)

    def test_list_get_delete_and_purge(self):
        self.req("/api/chat", {"prompt": SENTINEL, "conversation_id": "c"})
        s, listing = self.req("/api/conversations")
        self.assertNotIn(SENTINEL, json.dumps(listing))
        self.assertEqual(listing[0]["id"], "c")
        s, one = self.req("/api/conversations/c")
        self.assertEqual([m["role"] for m in one["messages"]], ["user", "assistant"])
        self.assertEqual(self.req("/api/conversations/nope")[0], 404)
        self.assertEqual(self.req("/api/conversations/delete", {"id": "c"})[1], {"deleted": True})
        self.assertEqual(self.req("/api/conversations/c")[0], 404)
        self.req("/api/chat", {"prompt": "q", "conversation_id": "d"})
        self.req("/api/purge", {"all": True})
        self.assertEqual(self.req("/api/conversations")[1], [])

    def test_switched_off(self):
        self.srv.conversations = Conversations(0)
        self.assertEqual(self.req("/api/chat", {"prompt": "q", "conversation_id": "c"})[0], 422)
        self.assertEqual(self.req("/api/chat", {"prompt": "q"})[0], 200)

    def test_memory_only_by_default_nothing_in_the_database(self):
        self.req("/api/chat", {"prompt": SENTINEL, "conversation_id": "c"})
        self.assertNotIn(SENTINEL, "\n".join(self.tel.store._db.iterdump()))


if __name__ == "__main__":
    unittest.main()


class CancelledTurnTests(ConversationServerTests):
    def test_a_cancelled_exchange_is_not_stored(self):
        import socket, time
        self.a.delay = 0.6
        data = json.dumps({"prompt": "q", "conversation_id": "c"}).encode()
        s = socket.create_connection(("127.0.0.1", self.srv.server_port), timeout=5)
        s.sendall(f"POST /api/chat/stream HTTP/1.0\r\nHost: x\r\nContent-Length: {len(data)}\r\n\r\n".encode() + data)
        s.recv(100); s.close()
        time.sleep(1.5)
        self.assertEqual(self.srv_conv.history("c"), [])


class NewRoutesAreGatedTests(unittest.TestCase):
    def test_cancel_and_conversation_routes_need_the_token_and_reject_junk(self):
        a = FakeProvider("a")
        srv = Server(("127.0.0.1", 0), {"a": a}, "t" * 24, None, Security(rate_per_min=10**6, chat_per_min=10**6))
        threading.Thread(target=lambda: srv.serve_forever(0.02), daemon=True).start()
        self.addCleanup(lambda: (srv.shutdown(), srv.server_close()))
        base = f"http://127.0.0.1:{srv.server_port}"

        def call(path, body=None, auth=True):
            h = {"Content-Type": "application/json", **({"Authorization": "Bearer " + "t" * 24} if auth else {})}
            r = urllib.request.Request(base + path, data=body, headers=h)
            try:
                with urllib.request.urlopen(r, timeout=5) as resp:
                    return resp.status
            except urllib.error.HTTPError as e:
                return e.code
        for path, body in (("/api/chat/cancel", b'{"request_id":"x"}'), ("/api/conversations/delete", b'{"id":"x"}'),
                           ("/api/conversations", None), ("/api/conversations/x", None)):
            self.assertEqual(call(path, body, auth=False), 401, path)
        for body in (b"{", b"[]", b'{"request_id": 5}', b'{"request_id": "' + b"a" * 100 + b'"}', b"null"):
            self.assertEqual(call("/api/chat/cancel", body), 422, body)
            self.assertEqual(call("/api/conversations/delete", body.replace(b"request_id", b"id")), 422, body)
        for cid in ("%2e%2e", "a%00b", "x" * 200, "a%20b"):
            self.assertIn(call("/api/conversations/" + cid), (404, 400))
