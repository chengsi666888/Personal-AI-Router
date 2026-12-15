import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pair_agents as agents
import requests


def tool_response(*args, **kwargs):
    payload = kwargs["json"]
    assert "model" not in payload
    assert payload["messages"]
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "type": "function",
                "id": "test-call",
                "function": {"name": "terminal", "arguments": "{}"},
            }
        ],
    }
    response = Mock(status_code=200)
    response.json.return_value = {"choices": [{"message": message}]}
    return response


class AgentTest(unittest.TestCase):
    def test_scaffold(self):
        for mode in ["async", "linear"]:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "episode"
                start = agents.episode("data-recovery-service", mode, path)
                self.assertEqual(len(start["initial_wave"]), 3)
                with patch("requests.Session.post", side_effect=tool_response):
                    asyncio.run(agents.run(start, path, "http://127.0.0.1:1234", 2))
                rows = (path / "trace.jsonl").read_text().splitlines()
                calls = [json.loads(row) for row in rows]
                roles = {r["role"] for r in calls if r["event"] == "request"}
                self.assertIn("main", roles)
                self.assertTrue(any(role.startswith("child") for role in roles))
                self.assertTrue(any(r.get("messages", 0) > 3 for r in calls))

    def test_no_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "events"
            gateway = agents.Gateway(path)
            backend = agents.PairBackend(agents.ScaffoldConfig(), gateway)
            with patch("requests.Session.post", side_effect=requests.Timeout):
                with self.assertRaises(requests.Timeout):
                    backend._request({"messages": []}, "main")
            self.assertTrue(gateway.failed)
            self.assertFalse(json.loads(path.read_text())["ok"])

    def test_preflight(self):
        session = Mock()
        session.get.return_value.json.return_value = {
            "qualityReady": True,
            "decodeEnabled": True,
            "hosts": [
                {
                    "host": "a",
                    "advertisedModels": 1,
                    "secondsSinceNodeSnapshot": 0,
                }
            ]
            * 2,
        }
        with self.assertRaises(SystemExit):
            agents.check(session, "proxy", "estimator")

    def test_inventory_age(self):
        session = Mock()
        data = {
            "qualityReady": True,
            "decodeEnabled": True,
            "hosts": [
                {
                    "host": host,
                    "advertisedModels": 1,
                    "secondsSinceNodeSnapshot": 299,
                }
                for host in ("a", "b")
            ],
            "data": [{"id": "test"}],
        }
        session.get.return_value.json.return_value = data
        agents.check(session, "proxy", "estimator")
        data["hosts"][0]["secondsSinceNodeSnapshot"] = 300
        with self.assertRaisesRegex(SystemExit, "1 eligible"):
            agents.check(session, "proxy", "estimator")

    def test_summary_separates_http_and_usable_turns(self):
        rows = [
            dict(time=0, event="start"),
            dict(
                time=1,
                event="request",
                http=200,
                ok=False,
                role="main",
                finish_reason="length",
                elapsed_s=1,
            ),
            dict(
                time=2,
                event="request",
                http=200,
                ok=True,
                role="child:1",
                finish_reason="tool_calls",
                elapsed_s=0.5,
                usage={
                    "prompt_tokens": 25,
                    "completion_tokens": 9,
                    "prompt_tokens_details": {"cached_tokens": 8},
                },
            ),
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "trace.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)))
            summary = agents.summarize(path)
        self.assertEqual(summary["failed_requests"], 1)
        self.assertEqual(summary["http_200"], 2)
        self.assertEqual(summary["length_stops"], 1)
        self.assertEqual(summary["cached_tokens"], 8)
        self.assertEqual(summary["reported_cache_count"], 1)
        self.assertEqual(summary["p50_s"], 0.5)
