#!/usr/bin/env bash
# Shared preflight checks for the benchmark launchers.
# Sourced by bench_cuda_gpu.sh and bench_ik_cpu.sh; not meant to be run directly.

die() {
  echo "preflight: $*" >&2
  exit 1
}

verify_model_file() {
  local model_file="$1"
  local expected_sha="${MODEL_SHA256:-490dd4f563fd052179025c5aad16229831263b2f2c0fbbe815361905403b4f7a}"
  [ -r "$model_file" ] || die "missing model file: $model_file"
  if [ "${BENCH_SKIP_VERIFY:-0}" = "1" ]; then
    echo "preflight: WARNING: model SHA256 verification skipped (BENCH_SKIP_VERIFY=1)" >&2
    return 0
  fi
  command -v sha256sum >/dev/null 2>&1 || die "sha256sum is required to verify the model"
  local actual
  actual="$(sha256sum "$model_file" | awk '{print $1}')"
  if [ "$actual" != "$expected_sha" ]; then
    die "model SHA256 mismatch for $model_file (expected $expected_sha, got $actual)"
  fi
}

check_production_stopped() {
  local prod_container="${PROD_CONTAINER:-ai-coder}"
  if [ "${BENCH_ALLOW_PROD:-0}" = "1" ]; then
    echo "preflight: WARNING: production container check disabled (BENCH_ALLOW_PROD=1)" >&2
    return 0
  fi
  if docker ps --format '{{.Names}}' 2>/dev/null | grep -qx "$prod_container"; then
    die "production container '$prod_container' is running; stop the local model before benchmarking"
  fi
}

check_container_name_free() {
  local container="$1"
  if docker ps -a --format '{{.Names}}' 2>/dev/null | grep -qx "$container"; then
    die "docker container '$container' already exists; set BENCH_CONTAINER to a unique name"
  fi
}

check_port_free() {
  local port="$1"
  if python3 - "$port" <<'PY'
import socket
import sys

sock = socket.socket()
sock.settimeout(0.3)
try:
    sock.connect(("127.0.0.1", int(sys.argv[1])))
except OSError:
    sys.exit(1)
else:
    sys.exit(0)
finally:
    sock.close()
PY
  then
    die "port $port is already in use; set BENCH_PORT to a free port"
  fi
}

check_available_resources() {
  local need_gpu="$1"
  local min_avail_gb="${BENCH_MIN_AVAIL_GB:-16}"
  local min_vram_mib="${BENCH_MIN_VRAM_MIB:-3000}"

  if [ "${BENCH_SKIP_RESOURCE_CHECK:-0}" = "1" ]; then
    echo "preflight: WARNING: resource checks skipped (BENCH_SKIP_RESOURCE_CHECK=1)" >&2
    return 0
  fi

  if [ -r /proc/meminfo ]; then
    local avail_kb avail_gb
    avail_kb="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
    avail_gb=$((avail_kb / 1024 / 1024))
    if [ "$avail_gb" -lt "$min_avail_gb" ]; then
      die "only ${avail_gb} GiB RAM available (need at least ${min_avail_gb} GiB; override with BENCH_MIN_AVAIL_GB)"
    fi
  fi

  if [ "$need_gpu" = "gpu" ]; then
    command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi is required for GPU benchmarks"
    local free_mib
    free_mib="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ')"
    if [ -z "$free_mib" ]; then
      die "could not read free GPU memory via nvidia-smi"
    fi
    if [ "$free_mib" -lt "$min_vram_mib" ]; then
      die "only ${free_mib} MiB free VRAM (need at least ${min_vram_mib} MiB; override with BENCH_MIN_VRAM_MIB)"
    fi
  fi
}

preflight_benchmark() {
  local model_file="$1"
  local need_gpu="$2"
  local container="$3"
  local port="$4"

  local command_name
  for command_name in docker curl python3; do
    command -v "$command_name" >/dev/null 2>&1 || die "missing required command: $command_name"
  done
  verify_model_file "$model_file"
  check_production_stopped
  check_container_name_free "$container"
  check_port_free "$port"
  check_available_resources "$need_gpu"
}
