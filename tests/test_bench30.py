from __future__ import annotations

import json
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))

import bench30  # noqa: E402


class FakeLlamaHandler(BaseHTTPRequestHandler):
    requests: list[tuple[str, dict]] = []
    mode = "ok"

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        type(self).requests.append((self.path, payload))
        if payload.get("max_tokens") == 1:
            data = {
                "choices": [{"text": "ok"}],
                "usage": {"prompt_tokens": 1},
                "timings": {},
            }
        elif type(self).mode == "missing_timings":
            data = {
                "choices": [{"text": "partial"}],
                "usage": {"prompt_tokens": 917},
                "timings": {"prompt_n": 917, "predicted_n": 64},
            }
        else:
            if payload.get("max_tokens", 0) != 1:
                time.sleep(0.02)
            data = {
                "choices": [{"text": " Ciao ciao ciao ciao ciao ciao"}],
                "usage": {"prompt_tokens": 917},
                "timings": {
                    "prompt_n": 917,
                    "prompt_per_second": 123.456,
                    "predicted_n": 64,
                    "predicted_per_second": 10.123,
                },
            }
        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        pass


class BenchClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeLlamaHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def setUp(self) -> None:
        FakeLlamaHandler.requests = []
        FakeLlamaHandler.mode = "ok"

    def test_run_benchmark_payload_and_metrics(self) -> None:
        result = bench30.run_benchmark(
            self.base, "test-model", max_tokens=64, timeout=5
        )
        self.assertEqual(result["prompt_n"], 917)
        self.assertEqual(result["gen_n"], 64)
        self.assertEqual(result["pp_tps"], 123.46)
        self.assertEqual(result["tg_tps"], 10.12)
        self.assertGreater(result["wall"], 0)
        self.assertEqual(len(FakeLlamaHandler.requests), 2)
        path, measured = FakeLlamaHandler.requests[1]
        self.assertEqual(path, "/v1/completions")
        self.assertEqual(measured["model"], "test-model")
        self.assertEqual(measured["max_tokens"], 64)
        self.assertEqual(measured["temperature"], 0)
        self.assertIs(measured["ignore_eos"], True)
        self.assertIs(measured["cache_prompt"], False)
        self.assertTrue(measured["prompt"].startswith("Il gatto dorme sul divano."))

    def test_run_benchmark_rejects_missing_timings(self) -> None:
        FakeLlamaHandler.mode = "missing_timings"
        with self.assertRaisesRegex(RuntimeError, "missing timings fields"):
            bench30.run_benchmark(self.base, "test-model", 64, 5)


if __name__ == "__main__":
    unittest.main()
