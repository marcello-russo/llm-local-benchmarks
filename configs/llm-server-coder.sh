#!/usr/bin/env bash
# Production configuration for the single local 30B model:
# llama.cpp CUDA with MoE-aware offload (-ngl 99 -cmoe): attention/KV on the
# 4 GB GPU, MoE experts on CPU. Validated with OpenCode and adopted 2026-12-18.
# Fallback CPU-only (ik_llama.cpp): LLM_ENGINE=cpu.
# (Single local model, bound to localhost, manual start/stop.)
set -euo pipefail

MODELS="${MODELS:-$HOME/ai/models}"
MODEL="${LLM_MODEL:-$MODELS/Huihui-Qwen3-30B-A3B-Instruct-2507-abliterated.i1-IQ3_M.gguf}"
IKDIR="${IKDIR:-$HOME/ai/bin/ik}"
IMG="${LLM_IMAGE:-ghcr.io/ggml-org/llama.cpp:full-cuda@sha256:ddaf345ef68261a997532b344ba4dd06c4705c90d2afd4c19d3946a10a4e4461}"
NAME=ai-coder
PORT="${1:-8081}"
ENGINE="${LLM_ENGINE:-cmoe}"

[ -f "$MODEL" ] || { echo "missing model: $MODEL" >&2; exit 1; }

docker rm -f "$NAME" >/dev/null 2>&1 || true

if [ "$ENGINE" = "cpu" ]; then
  [ -x "$IKDIR/llama-server" ] || { echo "missing $IKDIR/llama-server (ik_llama.cpp)" >&2; exit 1; }
  exec docker run --rm --name "$NAME" \
    -p "127.0.0.1:${PORT}:8080" \
    -v "$MODELS":/models:ro -v "$IKDIR":/ik:ro \
    --entrypoint /bin/bash "$IMG" \
    -c "
      export LD_LIBRARY_PATH=/ik
      exec /ik/llama-server \
        -m '/models/$(basename "$MODEL")' \
        -ngl 0 \
        -c 32768 \
        -ctk q8_0 \
        -ctv q8_0 \
        -t 6 \
        --parallel 1 \
        --jinja \
        -rtr \
        -ub 1024 \
        -cram 2048 \
        --host 0.0.0.0 \
        --port 8080
    "
fi

exec docker run --rm --name "$NAME" \
  --gpus all \
  -p "127.0.0.1:${PORT}:8080" \
  -v "$MODELS":/models:ro \
  --entrypoint /bin/bash "$IMG" \
  -c "
    export LD_LIBRARY_PATH=/app
    exec /app/llama-server \
      -m '/models/$(basename "$MODEL")' \
      -ngl 99 \
      -cmoe \
      -c 32768 \
      -ctk q8_0 \
      -ctv q8_0 \
      -t 6 \
      --parallel 1 \
      --jinja \
      -ub 1024 \
      -cram 2048 \
      --host 0.0.0.0 \
      --port 8080
  "
