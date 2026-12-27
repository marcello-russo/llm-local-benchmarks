from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))

import agent_eval  # noqa: E402


class FakeChatHandler(BaseHTTPRequestHandler):
    requests: list[dict] = []

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        type(self).requests.append(payload)
        if payload.get("tools"):
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "write",
                            "arguments": json.dumps(
                                {"path": "eval_ok.txt", "content": "OK"}
                            ),
                        },
                    }
                ],
            }
            finish_reason = "tool_calls"
        else:
            messages = payload["messages"]
            prompt = messages[-1]["content"]
            if len(messages) == 3:
                content = "LUNA-742"
            elif "ALBA-9317" in prompt:
                content = "ALBA-9317"
            else:
                content = "OK"
            message = {"role": "assistant", "content": content}
            finish_reason = "stop"
        data = {
            "choices": [{"message": message, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": 12000 if "tools" not in payload else 40},
        }
        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        pass


class AgentEvalApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeChatHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def setUp(self) -> None:
        FakeChatHandler.requests = []
        self.args = SimpleNamespace(
            base=self.base,
            model="test-model",
            timeout=5.0,
            long_tokens=1000,
        )

    def test_api_cases_pass(self) -> None:
        for name, expected_case in (
            ("plain", "plain"),
            ("tool", "tool_call"),
            ("multi", "multi_turn"),
            ("long", "long_context"),
        ):
            result = agent_eval.run_api_case(name, self.args)
            self.assertTrue(result["passed"], result)
            self.assertEqual(result["case"], expected_case)

    def test_long_prompt_contains_needle_and_is_long(self) -> None:
        prompt = agent_eval.long_context_prompt(1000)
        self.assertIn("ALBA-9317", prompt)
        self.assertGreater(len(prompt), 2000)
        # ~3 characters/token for the Italian filler plus fixed instruction text.
        self.assertLess(len(prompt), 3800)


class AgentEvalOpenCodeTests(unittest.TestCase):
    def test_opencode_cases_with_fake_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "fake-opencode"
            fake.write_text(
                "#!/bin/sh\n"
                "printf 'OK\\n'\n"
                "printf 'OK' > eval_ok.txt\n"
                "printf 'pagina non recuperabile 404\\n'\n",
                encoding="utf-8",
            )
            fake.chmod(0o755)
            args = SimpleNamespace(
                opencode=str(fake),
                agent="locale-30b",
                model_id="local/qwen3-30b-abl",
                opencode_timeout=5.0,
            )
            for name in ("plain", "file", "failed_fetch"):
                result = agent_eval.OPENCODE_RUNNERS[name](args)
                self.assertTrue(result["passed"], result)


if __name__ == "__main__":
    unittest.main()
