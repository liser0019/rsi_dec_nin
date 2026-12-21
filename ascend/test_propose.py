"""Offline tests, using the actual upstream utility function but no network."""

import io
import json
import os
import unittest
from unittest.mock import patch

from ascend import propose as p


def _entry(name, index, score=1.0, parent=None, feedback="passed"):
    return dict(id=name, recipe=p.GRID[index], score=score, parent=parent, feedback=feedback)


def _answer(index):
    return json.dumps(dict(recipe=p.GRID[index], hypothesis="重叠反向计算与通信。"))


class Proposals(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, OPENMLE_LLM_BASE_URL="https://example.invalid/v1/"))
        self.history = [_entry("base", 0), _entry("f1", 3, 1.1, "base"),
                        _entry("f2", 6, 0.99, "f1"), _entry("log-path", 8, None, "base", "private log")]

    def test_gateway_configuration(self):
        self.assertEqual(p.BASE_URL, "https://example.invalid/v1")
        with patch.dict(os.environ, OPENMLE_LLM_BASE_URL=""):
            with self.assertRaisesRegex(RuntimeError, "OPENMLE_LLM_BASE_URL"):
                p._base_url()
        for url in ("http://example.invalid", "https://user@example.invalid",
                    "https://example.invalid/?q=1", "https://example.invalid/#fragment"):
            with self.subTest(url=url), patch.dict(os.environ, OPENMLE_LLM_BASE_URL=url):
                with self.assertRaises(ValueError):
                    p._base_url()

    @patch.object(p.urllib.request, "urlopen")
    def test_request_and_selection(self, open_url):
        reply = dict(choices=[dict(message=dict(content=_answer(1)))],
                     usage=dict(total_tokens=20, extra="secret metadata"))
        open_url.return_value = io.BytesIO(json.dumps(reply).encode())
        with patch.dict(os.environ, OPENMLE_LLM_API_KEY="offline-placeholder"):
            result = p.propose(self.history, dict(model="Qwen3", dtype="bf16", layers=8, seq="/path",
                                                  headers="private", baseline_ms=2.5))
        request = open_url.call_args.args[0]
        self.assertEqual(request.full_url, "https://example.invalid/v1/chat/completions")
        self.assertIn("Authorization", request.unredirected_hdrs)
        for denied in (b"private", b"/path", b"log-path", b"offline-placeholder"):
            self.assertNotIn(denied, request.data)
        data = json.loads(request.data)
        self.assertEqual(data["model"], p.MODEL)
        payload = json.loads(data["messages"][1]["content"])
        self.assertEqual(payload["workload"], dict(model="Qwen3", dtype="bf16", layers=8, baseline_ms=2.5))
        self.assertEqual(len(payload["untried"]), 5)
        self.assertEqual(result["usage"], {"total_tokens": 20})
        self.assertEqual(result["recipe"], p.GRID[1])
        self.assertEqual(result["operation"], "Improve")
        utilities = result["selection"]["utilities"]
        self.assertEqual([u["id"] for u in utilities], ["base", "f1", "f2"])
        self.assertAlmostEqual(sum(u["probability"] for u in utilities), 1)
        self.assertEqual(utilities[1]["delta"], 1)
        self.assertEqual(utilities[2]["delta"], 0)
        self.assertAlmostEqual(utilities[1]["novelty"], 2 ** -0.5)
        self.assertEqual(p._select(self.history)[0], result["parent"])

    @patch.object(p, "_chat")
    def test_retries(self, chat):
        for invalid in (_answer(3), _answer(8), "{}",
                        _answer(1).replace('"backward": 1', '"backward": true'),
                        _answer(1).replace('"forward": 0', '"forward": 3'),
                        _answer(1)[:-1] + ', "code":"payload"}'):
            chat.side_effect = [(invalid, {"total_tokens": 1}), (_answer(4), {"total_tokens": 3})]
            result = p.propose(self.history, {})
            self.assertEqual(result["attempts"], 2)
            self.assertEqual(result["usage"], {"total_tokens": 4})
            self.assertEqual(result["recipe"], p.GRID[4])

    @patch.object(p, "_chat", return_value=("sensitive text", {}))
    def test_rejection(self, chat):
        with self.assertRaisesRegex(ValueError, "exhausted"):
            p.propose([_entry(str(i), i) for i in range(9)], {})
        with self.assertRaisesRegex(ValueError, "baseline"):
            p.propose([_entry("base", 0, float("nan"))], {})
        chat.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "^No valid untested proposal after two attempts$"):
            p.propose(self.history, {})
        self.assertEqual(chat.call_count, 2)

    @patch.object(p.urllib.request, "urlopen", side_effect=OSError("sensitive text"))
    def test_transport(self, open_url):
        with patch.dict(os.environ, OPENMLE_LLM_API_KEY="offline-placeholder"):
            with self.assertRaisesRegex(RuntimeError, "^Proposal transport or response error$"):
                p.propose(self.history, {})
        open_url.assert_called_once()


if __name__ == "__main__":
    unittest.main()
