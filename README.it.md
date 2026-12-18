English | [Italiano](README.it.md)

# Local 30B LLM on CPU: reproducible benchmarks and configuration

This repository collects the benchmarks, raw logs and scripts used to size and
tune a local 30B LLM (MoE) on a laptop with 30 GiB RAM and a 4 GB GPU, without
cloud APIs.

**Main result:** the model runs well and is faster in **CPU-only** mode with
`ik_llama.cpp`; partial offload on the 4 GB GPU brings no benefit, and more
than 10 layers do not fit in VRAM.

## Setup at a glance

| Item | Value |
|---|---|
| Model | `Huihui-Qwen3-30B-A3B-Instruct-2507-abliterated.i1-IQ3_M.gguf` (Qwen3-30B-A3B, ~3B active MoE, IQ3_M imatrix) |
| Weight size | 12.6 GB (`sha256 490dd4f563fd052179025c5aad16229831263b2f2c0fbbe815361905403b4f7a`) |
| Context | 32,768 tokens, KV cache `q8_0` (~1.7 GB) |
| Machine | Dell Precision 5540, Intel i7-9850H (6 cores / 12 threads), 30 GiB visible RAM, Pop!_OS 24.04 |
| GPU | NVIDIA Quadro T2000 Mobile / Max-Q, 4 GB VRAM |
| Production runtime | `ik_llama.cpp` build `3fb19c5`, CPU-only, Docker container |
| Typical throughput | prefill ~50–65 tokens/s, decode ~6–10 tokens/s (stable window ~8–10) |
| Container RAM | ~14.3 GiB (peak 14.29 GiB in logs) |
| API cost | 0 |

## What this repo contains

- `docs/en/` and `docs/it/` — hardware, methodology, detailed results,
  limitations, OpenCode agent integration (English and Italian).
- `results/benchmarks.csv` — parsed data (73 rows) with load, RAM, VRAM,
  prefill, decode and notes.
- `results/raw/` — original logs from 2026-12-17, including CUDA server logs.
- `results/gpu-offload.csv` and `results/gpu-offload.svg` — GPU-focused data
  and chart.
- `bench/` — benchmark client, CPU/GPU launchers, fingerprint and summary
  scripts; original sweep scripts under `bench/legacy/`.
- `configs/` — production server flags and OpenCode agent prompt.
- License: MIT for code, CC-BY-4.0 for documentation and data.

## Key results

| Decision | Evidence |
|---|---|
| **CPU-only (`-ngl 0`)** | With the GPU: `-ngl 10` uses 3.3 GiB VRAM and reaches ~5.4–6.0 t/s (warm runs) vs 6.28 t/s for the CPU-only `ik` server in the same period; `-ngl 12` goes OOM (`cudaMalloc failed`). |
| **6 physical threads (`-t 6`)** | 8/10/12 threads bring no gain and 12 threads increase temperature/contention; `-t 6` remains the stable choice. |
| **`-ub 1024`** | Faster prefill (~57 → ~64 t/s combining sweeps) with the same RAM; decode essentially unchanged. |
| **`-cram 2048`** | Avoids saturating swap with the prompt cache (swap dropped from ~16 to ~6–7 GiB in the operational test). |
| **`-rtr`** | `ik_llama.cpp` CPU tensor repack; correct only in CPU-only setups. |

Details, exceptions and outliers in [`docs/en/results.md`](docs/en/results.md)
([versione italiana](docs/it/results.md)).

## Reproduce the tests

Requirements: Docker, Python 3, the `ik` server binary (CPU tests) or
`nvidia-container-toolkit` (GPU tests). The model is not in the repo.

```sh
# 1) Save the machine fingerprint
bench/fingerprint.sh > results/fingerprint.txt

# 2) CPU baseline with ik (temporary port 18081)
BENCH_LOG_DIR="$PWD/results/raw" bench/bench_ik_cpu.sh ik-cpu \
  -ub 1024 -cram 2048 | tee results/raw/ik-cpu.log

# 3) CUDA build with partial GPU offload
BENCH_LOG_DIR="$PWD/results/raw" bench/bench_cuda_gpu.sh cuda-ngl0 -ngl 0 \
  | tee results/raw/cuda-ngl0.log
BENCH_LOG_DIR="$PWD/results/raw" bench/bench_cuda_gpu.sh cuda-ngl8 -ngl 8 \
  | tee results/raw/cuda-ngl8.log

# 4) Summarize CSV data
python3 bench/summarize.py
```

Launchers and fingerprint accept: `AI_ROOT`, `MODEL_FILE`, `IK_DIR`,
`LLM_IMAGE`, `BENCH_PORT`, `BENCH_LOG_DIR`, `BENCH_RUNS`,
`BENCH_BASE_FLAGS`. Logs and CSVs in this repo were measured on 2026-12-17.

## Context and caveats

- Numbers come from a **laptop shared with other processes** (load average
  often 6–16 during tests): absolute values are lower than on a quiet machine
  and should be read as configuration comparisons within the same window, not
  as absolute records.
- The CPU was capped at 70% (`intel_pstate/max_perf_pct = 70`, ~3.3 GHz) to
  avoid thermal throttling (~90–95 °C at 100%).
- Model weights are not included (12.6 GB): use the same file and verify the
  SHA256. The model is an *abliterated* variant; for a public portfolio it can
  be named Qwen3-30B-A3B-Instruct-2507 IQ3_M.
- Some historical tests quoted in the notes (Q2_K/Q3_K_M, old GPU test 7.3 vs
  7.7 t/s) have no raw logs in this repo: they are marked as
  qualitative/historical in [`docs/en/limitations.md`](docs/en/limitations.md)
  ([versione italiana](docs/it/limitations.md)).

## Sources

- `ik_llama.cpp`: <https://github.com/ikawrakow/ik_llama.cpp>
- `llama.cpp`: <https://github.com/ggml-org/llama.cpp>
- Model: `Huihui-Qwen3-30B-A3B-Instruct-2507-abliterated` (GGUF IQ3_M imatrix)

## License

Code and scripts: MIT ([`LICENSE`](LICENSE)). Documentation, logs and data:
CC-BY-4.0 ([`LICENSE-DATA`](LICENSE-DATA)).
