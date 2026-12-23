#!/usr/bin/env bash
# Benchmark llama.cpp CUDA build with GPU offload (-ngl N, and optionally
# MoE-aware offload: -ngl 99 -cmoe keeps experts on CPU, attention/KV on GPU).
#
# Usage: bench_cuda_gpu.sh NAME [extra llama-server flags...]
# Example: bench_cuda_gpu.sh cuda-ngl8 -ngl 8
# Example: bench_cuda_gpu.sh cuda-cmoe -ngl 99 -cmoe -ub 1024 -cram 2048
#
# Environment:
#   AI_ROOT        default: $HOME/ai
#   MODEL_FILE     default: $AI_ROOT/models/Huihui-Qwen3-...i1-IQ3_M.gguf
#   LLM_IMAGE      default: pinned llama.cpp full-cuda image digest
#   BENCH_PORT     default: 18081
#   BENCH_LOG_DIR  default: $TMPDIR (or /tmp)
#   BENCH_RUNS     default: 2 (run 1 is cold, run 2 is warm)
#   BENCH_CONTAINER default: unique name ai-bench-$$
#   MODEL_SHA256   expected model digest (override for forks)
#   BENCH_ALLOW_PROD default: 0 (refuse if production container ai-coder runs)
#   BENCH_SKIP_VERIFY=1 / BENCH_SKIP_RESOURCE_CHECK=1 escape hatches
#
# Requires the NVIDIA container runtime (docker run --gpus all), a GPU, at
# least 16 GiB available RAM and ~3 GiB free VRAM by default.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=bench/lib_safety.sh
. "$SCRIPT_DIR/lib_safety.sh"
AI_ROOT="${AI_ROOT:-$HOME/ai}"
MODEL_FILE="${MODEL_FILE:-$AI_ROOT/models/Huihui-Qwen3-30B-A3B-Instruct-2507-abliterated.i1-IQ3_M.gguf}"
LLM_IMAGE="${LLM_IMAGE:-ghcr.io/ggml-org/llama.cpp:full-cuda@sha256:ddaf345ef68261a997532b344ba4dd06c4705c90d2afd4c19d3946a10a4e4461}"
PORT="${BENCH_PORT:-18081}"
LOG_DIR="${BENCH_LOG_DIR:-${TMPDIR:-/tmp}}"
RUNS="${BENCH_RUNS:-2}"
CONTAINER="${BENCH_CONTAINER:-ai-bench-$$}"
NAME="${1:?usage: bench_cuda_gpu.sh NAME [extra llama-server flags...]}"
shift

MODEL_DIR="$(dirname "$MODEL_FILE")"
MODEL_BASENAME="$(basename "$MODEL_FILE")"
mkdir -p "$LOG_DIR"
preflight_benchmark "$MODEL_FILE" gpu "$CONTAINER" "$PORT"

cleanup() {
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
}
trap cleanup EXIT

docker run -d --name "$CONTAINER" --label opencode.benchmark=1 --gpus all -p "127.0.0.1:${PORT}:8080" \
  -v "$MODEL_DIR":/models:ro --entrypoint /bin/bash "$LLM_IMAGE" \
  -c "export LD_LIBRARY_PATH=/app; exec /app/llama-server -m '/models/${MODEL_BASENAME}' -c 32768 -ctk q8_0 -ctv q8_0 -t 6 --parallel 1 --jinja -ub 1024 $* --host 0.0.0.0 --port 8080" \
  >"$LOG_DIR/bench-gpu-docker.log" 2>&1

ok=0
for _ in $(seq 1 300); do
  code="$(curl -s -o /dev/null -w '%{http_code}' -m 2 "http://127.0.0.1:${PORT}/health" || true)"
  if [ "$code" = "200" ]; then
    ok=1
    break
  fi
  if ! docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    echo "$NAME START_FAIL_NO_CONTAINER"
    tail -20 "$LOG_DIR/bench-gpu-docker.log" || true
    exit 1
  fi
  if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    echo "$NAME START_FAIL"
    docker logs "$CONTAINER" >"$LOG_DIR/bench-gpu-log-${NAME}.log" 2>&1 || true
    tail -20 "$LOG_DIR/bench-gpu-log-${NAME}.log" || true
    exit 1
  fi
  sleep 1
done
if [ "$ok" != 1 ]; then
  echo "$NAME HEALTH_FAIL"
  docker logs "$CONTAINER" >"$LOG_DIR/bench-gpu-log-${NAME}.log" 2>&1 || true
  tail -30 "$LOG_DIR/bench-gpu-log-${NAME}.log" || true
  exit 1
fi

sleep 1
echo "=== $NAME ($*)"
docker logs "$CONTAINER" >"$LOG_DIR/bench-gpu-log-${NAME}.log" 2>&1 || true
docker logs "$CONTAINER" 2>&1 | grep -iE 'offloaded|buffer size|using device|n_gpu_layers|VRAM|CUDA' | head -25 || true
mem="$(docker stats --no-stream --format '{{.MemUsage}}' "$CONTAINER" 2>/dev/null | tr -d ' ' || true)"
vram="$(nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader)"
echo "load mem=$mem vram=[$vram]"
for run in $(seq 1 "$RUNS"); do
  printf 'run%s load=%s ' "$run" "$(cut -d' ' -f1 /proc/loadavg)"
  MODEL="/models/${MODEL_BASENAME}" LD_LIBRARY_PATH="" BASE="http://127.0.0.1:${PORT}" \
    python3 "$SCRIPT_DIR/bench30.py" || true
done
echo "after mem=$(docker stats --no-stream --format '{{.MemUsage}}' "$CONTAINER" 2>/dev/null | tr -d ' ') vram=[$(nvidia-smi --query-gpu=memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv,noheader)]"
