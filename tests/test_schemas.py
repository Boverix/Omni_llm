import unittest

from mie.schemas import ChatRequest, ValidationError


class SchemaTests(unittest.TestCase):
    def test_valid_defaults(self):
        r = ChatRequest.from_json({"prompt": "hi"})
        self.assertEqual((r.mode, r.temperature, r.max_tokens), ("single", 0.7, 1024))
        self.assertEqual([m.role for m in r.to_messages()], ["user"])

    def test_system_messages_prompt_order(self):
        r = ChatRequest.from_json({"system": "s", "messages": [{"role": "user", "content": "a"}], "prompt": "p"})
        self.assertEqual([m.content for m in r.to_messages()], ["s", "a", "p"])

    def test_invalid(self):
        bad = [[], {}, {"prompt": ""}, {"prompt": 5}, {"prompt": "x", "temperature": 9},
               {"prompt": "x", "temperature": True}, {"prompt": "x", "max_tokens": 0},
               {"prompt": "x", "max_tokens": 1.5}, {"prompt": "x", "mode": "nope"},
               {"prompt": "x", "providers": "a"}, {"prompt": "x" * 100_001},
               {"messages": [{"role": "bot", "content": "x"}]}, {"messages": [{"role": "user", "content": ""}]},
               {"messages": "x"}]
        for body in bad:
            with self.subTest(body=str(body)[:40]):
                with self.assertRaises(ValidationError):
                    ChatRequest.from_json(body)


if __name__ == "__main__":
    unittest.main()
