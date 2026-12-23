#!/usr/bin/env python3
"""Minimal llama-server benchmark client.

Sends a fixed ~917-token prompt and requests 64 tokens (greedy, ignore EOS,
prompt cache disabled). Prints server timings as one JSON line.

Environment (used as defaults for the CLI flags):
  BASE        llama-server base URL (default: http://127.0.0.1:18081)
  MODEL       model name passed to /v1/completions
  MAX_TOKENS  generation length (default: 64)
  TIMEOUT     HTTP timeout in seconds (default: 300)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request

DEFAULT_BASE = "http://127.0.0.1:18081"
DEFAULT_MODEL = (
    "/models/Huihui-Qwen3-30B-A3B-Instruct-2507-abliterated.i1-IQ3_M.gguf"
)
DEFAULT_MAX_TOKENS = 64
DEFAULT_TIMEOUT = 300.0
PROMPT = (
    ("Il gatto dorme sul divano. " * 100)
    + "\nRipeti la parola ciao esattamente 64 volte."
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", default=os.environ.get("BASE", DEFAULT_BASE),
        help="llama-server base URL",
    )
    parser.add_argument(
        "--model", default=os.environ.get("MODEL", DEFAULT_MODEL),
        help="model name passed to /v1/completions",
    )
    parser.add_argument(
        "--max-tokens", type=int,
        default=int(os.environ.get("MAX_TOKENS", str(DEFAULT_MAX_TOKENS))),
        help="number of tokens to generate",
    )
    parser.add_argument(
        "--timeout", type=float,
        default=float(os.environ.get("TIMEOUT", str(DEFAULT_TIMEOUT))),
        help="HTTP timeout in seconds",
    )
    return parser.parse_args(argv)


def build_payload(model: str, max_tokens: int) -> dict:
    return {
        "model": model,
        "prompt": PROMPT,
        "max_tokens": max_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "cache_prompt": False,
    }


def request_json(url: str, payload: dict, timeout: float) -> tuple[dict, float]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.load(response)
    return data, time.time() - t0


def run_benchmark(
    base: str, model: str, max_tokens: int, timeout: float
) -> dict:
    url = base.rstrip("/") + "/v1/completions"
    try:
        request_json(
            url,
            {
                "model": model,
                "prompt": "ciao",
                "max_tokens": 1,
                "temperature": 0,
                "cache_prompt": False,
            },
            timeout,
        )
    except Exception as exc:  # noqa: BLE001 - warmup failure is reported, measured run still attempted
        print(f"warmup err: {exc}", file=sys.stderr)

    data, wall = request_json(url, build_payload(model, max_tokens), timeout)
    timings = data.get("timings") or {}
    required = (
        "prompt_n",
        "prompt_per_second",
        "predicted_n",
        "predicted_per_second",
    )
    missing = [key for key in required if timings.get(key) is None]
    if missing:
        raise RuntimeError(f"missing timings fields: {', '.join(missing)}")
    choice = (data.get("choices") or [{}])[0]
    return {
        "wall": round(wall, 2),
        "prompt_n": timings.get("prompt_n"),
        "pp_tps": round(timings.get("prompt_per_second", 0), 2),
        "gen_n": timings.get("predicted_n"),
        "tg_tps": round(timings.get("predicted_per_second", 0), 2),
        "usage": (data.get("usage") or {}).get("prompt_tokens"),
        "text": (choice.get("text") or "")[:30].replace("\n", " "),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = run_benchmark(args.base, args.model, args.max_tokens, args.timeout)
    except Exception as exc:  # noqa: BLE001 - concise CLI failure for benchmark scripts
        print(f"benchmark error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
