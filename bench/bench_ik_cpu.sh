#!/usr/bin/env bash
# Benchmark ik_llama.cpp CPU-only on a temporary port.
#
# Usage: bench_ik_cpu.sh NAME [extra llama-server flags...]
#
# Environment:
#   AI_ROOT          default: $HOME/ai
#   MODEL_FILE       default: $AI_ROOT/models/Huihui-Qwen3-...i1-IQ3_M.gguf
#   IK_DIR           default: $AI_ROOT/bin/ik
#   LLM_IMAGE        default: pinned llama.cpp full-cuda image digest
#   BENCH_PORT       default: 18081
#   BENCH_LOG_DIR    default: $TMPDIR (or /tmp)
#   BENCH_BASE_FLAGS default: legacy sweep baseline (no -ub 1024, no -cram)
#   BENCH_CONTAINER default: unique name ai-bench-$$
#   MODEL_SHA256   expected model digest (override for forks)
#   BENCH_ALLOW_PROD default: 0 (refuse if production container ai-coder runs)
#   BENCH_SKIP_VERIFY=1 / BENCH_SKIP_RESOURCE_CHECK=1 escape hatches
#
# The production configuration adds: -ub 1024 -cram 2048
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=bench/lib_safety.sh
. "$SCRIPT_DIR/lib_safety.sh"
AI_ROOT="${AI_ROOT:-$HOME/ai}"
MODEL_FILE="${MODEL_FILE:-$AI_ROOT/models/Huihui-Qwen3-30B-A3B-Instruct-2507-abliterated.i1-IQ3_M.gguf}"
IK_DIR="${IK_DIR:-$AI_ROOT/bin/ik}"
LLM_IMAGE="${LLM_IMAGE:-ghcr.io/ggml-org/llama.cpp:full-cuda@sha256:ddaf345ef68261a997532b344ba4dd06c4705c90d2afd4c19d3946a10a4e4461}"
PORT="${BENCH_PORT:-18081}"
LOG_DIR="${BENCH_LOG_DIR:-${TMPDIR:-/tmp}}"
RUNS="${BENCH_RUNS:-1}"
CONTAINER="${BENCH_CONTAINER:-ai-bench-$$}"
NAME="${1:?usage: bench_ik_cpu.sh NAME [extra llama-server flags...]}"
shift
BASE_FLAGS=(-ngl 0 -c 32768 -ctk q8_0 -ctv q8_0 -t 6 --parallel 1 --jinja -rtr)
if [ -n "${BENCH_BASE_FLAGS:-}" ]; then
  read -r -a BASE_FLAGS <<<"$BENCH_BASE_FLAGS"
fi

MODEL_DIR="$(dirname "$MODEL_FILE")"
MODEL_BASENAME="$(basename "$MODEL_FILE")"
mkdir -p "$LOG_DIR"
preflight_benchmark "$MODEL_FILE" cpu "$CONTAINER" "$PORT"

cleanup() {
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
}
trap cleanup EXIT

docker run -d --name "$CONTAINER" --label opencode.benchmark=1 -p "127.0.0.1:${PORT}:8080" \
  -v "$MODEL_DIR":/models:ro -v "$IK_DIR":/ik:ro \
  --entrypoint /bin/bash "$LLM_IMAGE" \
  -c "export LD_LIBRARY_PATH=/ik ${BENCH_ENV:-}; exec /ik/llama-server -m '/models/${MODEL_BASENAME}' ${BASE_FLAGS[*]} $* --host 0.0.0.0 --port 8080" \
  >"$LOG_DIR/bench-docker.log" 2>&1

ok=0
for _ in $(seq 1 120); do
  code="$(curl -s -o /dev/null -w '%{http_code}' -m 2 "http://127.0.0.1:${PORT}/health" || true)"
  if [ "$code" = "200" ]; then
    ok=1
    break
  fi
  if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER"; then
    echo "$NAME START_FAIL"
    docker logs "$CONTAINER" 2>&1 | tail -8 || true
    exit 1
  fi
  sleep 1
done
if [ "$ok" != 1 ]; then
  echo "$NAME HEALTH_FAIL"
  docker logs "$CONTAINER" 2>&1 | tail -8 || true
  exit 1
fi

mem="$(docker stats --no-stream --format '{{.MemUsage}}' "$CONTAINER" 2>/dev/null | tr -d ' ' || true)"
for run in $(seq 1 "$RUNS"); do
  printf '%s run%s load=%s mem=%s ' "$NAME" "$run" "$(cut -d' ' -f1 /proc/loadavg)" "$mem"
  MODEL="/models/${MODEL_BASENAME}" LD_LIBRARY_PATH="" BASE="http://127.0.0.1:${PORT}" \
    python3 "$SCRIPT_DIR/bench30.py" || true
done
