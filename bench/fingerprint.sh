#!/usr/bin/env bash
# Collect a reproducible hardware/software fingerprint for the setup.
set -euo pipefail
AI_ROOT="${AI_ROOT:-$HOME/ai}"
MODEL_FILE="${MODEL_FILE:-$AI_ROOT/models/Huihui-Qwen3-30B-A3B-Instruct-2507-abliterated.i1-IQ3_M.gguf}"
IK_DIR="${IK_DIR:-$AI_ROOT/bin/ik}"
LLM_IMAGE="${LLM_IMAGE:-ghcr.io/ggml-org/llama.cpp:full-cuda}"

echo "## date"
date -u +%FT%TZ
echo "## os"
grep -E '^(NAME|VERSION|PRETTY_NAME)=' /etc/os-release || true
uname -srmo
echo "## cpu"
lscpu | grep -E '^(Architecture|Model name|CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket|Socket\(s\)|CPU max MHz|CPU min MHz):' || true
echo "## memory"
free -h
echo "## gpu"
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,driver_version,memory.total,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader 2>/dev/null || true
else
  echo "nvidia-smi not found"
fi
echo "## docker"
docker --version 2>/dev/null || true
docker inspect "$LLM_IMAGE" --format '{{index .RepoDigests 0}}' 2>/dev/null || true
echo "## ik_llama.cpp"
if [ -x "$IK_DIR/llama-server" ]; then
  (export LD_LIBRARY_PATH="$IK_DIR"; "$IK_DIR/llama-server" --version 2>&1 | head -3)
else
  echo "not found: $IK_DIR/llama-server"
fi
echo "## model"
if [ -f "$MODEL_FILE" ]; then
  ls -lh "$MODEL_FILE" | awk '{printf "%s %s %s  %s\n", $5, $6, $7, $8}'
  echo "file: $(basename "$MODEL_FILE")"
else
  echo "not found: $(basename "$MODEL_FILE")"
fi
echo "## model sha256 (optional, may take a few seconds)"
if [ -f "$MODEL_FILE" ]; then
  sha256sum "$MODEL_FILE" | awk -v n="$(basename "$MODEL_FILE")" '{print $1"  "n}'
fi
