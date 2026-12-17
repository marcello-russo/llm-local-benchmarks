#!/usr/bin/env python3
"""Minimal llama-server benchmark client.

Sends a fixed ~917-token prompt and requests 64 tokens (greedy, ignore EOS,
prompt cache disabled). Prints the server timings as one JSON line.

Environment:
  BASE       llama-server base URL (default: http://127.0.0.1:18081)
  MODEL      model name passed to /v1/completions
  MAX_TOKENS generation length (default: 64)
"""
import json
import os
import time
import urllib.request

MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "64"))
MODEL = os.environ.get(
    "MODEL",
    "/models/Huihui-Qwen3-30B-A3B-Instruct-2507-abliterated.i1-IQ3_M.gguf",
)
BASE = os.environ.get("BASE", "http://127.0.0.1:18081")

body = {
    "model": MODEL,
    "prompt": ("Il gatto dorme sul divano. " * 100)
    + "\nRipeti la parola ciao esattamente 64 volte.",
    "max_tokens": MAX_TOKENS,
    "temperature": 0,
    "ignore_eos": True,
    "cache_prompt": False,
}


def req(payload):
    request = urllib.request.Request(
        BASE + "/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(request, timeout=300) as response:
        data = json.load(response)
    return data, time.time() - t0


# Tiny warmup request: makes sure the model is loaded before the measured run.
try:
    req({"model": MODEL, "prompt": "ciao", "max_tokens": 1, "temperature": 0, "cache_prompt": False})
except Exception as exc:  # noqa: BLE001 - report and let the measured request fail
    print("warmup err", exc)

data, wall = req(body)
timings = data.get("timings", {})
print(
    json.dumps(
        {
            "wall": round(wall, 2),
            "prompt_n": timings.get("prompt_n"),
            "pp_tps": round(timings.get("prompt_per_second", 0), 2),
            "gen_n": timings.get("predicted_n"),
            "tg_tps": round(timings.get("predicted_per_second", 0), 2),
            "usage": data.get("usage", {}).get("prompt_tokens"),
            "text": (data.get("choices", [{}])[0].get("text") or "")[:30].replace("\n", " "),
        },
        ensure_ascii=False,
    )
)
