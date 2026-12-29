English | [Italiano](README.it.md)

[![CI](https://github.com/marcello-russo/llm-local-benchmarks/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/marcello-russo/llm-local-benchmarks/actions/workflows/ci.yml)

# Local 30B LLM on CPU+GPU: reproducible benchmarks and configuration

This repository collects benchmarks, raw logs and scripts used to size and
tune a local 30B MoE LLM on a laptop with 30 GiB RAM and a 4 GB GPU, without
cloud APIs.

**Main result:** **MoE-aware offload** (`-ngl 99 -cmoe`: experts on CPU,
attention/KV on GPU) is the production configuration: ~2.7 GiB VRAM, warm
prefill ~128–135 vs ~60–74 t/s and decode ~9–11.5 vs ~8.4–10.1 t/s for
CPU-only `ik_llama.cpp`. A clean counterbalanced A/B on 2026-12-29 measured
131.98/11.53 vs 74.35/10.14 t/s (prefill/decode medians, five warm runs each).
Validated with real OpenCode sessions (Italian, tools, web) and adopted on
2026-12-18; `ik` remains the CPU fallback (`LLM_ENGINE=cpu`). Standard layer
offload, `-ser` and speculative decoding gave no reliable gain; partial expert
offload (`-ncmoe`) was slower or ran out of memory. Full numbers and caveats:
[`docs/en/results.md`](docs/en/results.md).

## Setup at a glance

| Item | Value |
|---|---|
| Model | `Huihui-Qwen3-30B-A3B-Instruct-2507-abliterated.i1-IQ3_M.gguf` (Qwen3-30B-A3B, ~3B active MoE, IQ3_M imatrix) |
| Weight size | 12.6 GB (`sha256 490dd4f563fd052179025c5aad16229831263b2f2c0fbbe815361905403b4f7a`) |
| Context | 32,768 tokens, KV cache `q8_0` (~1.7 GB) |
| Machine | Dell Precision 5540, Intel i7-9850H (6 cores / 12 threads), 30 GiB visible RAM, Pop!_OS 24.04 |
| GPU | NVIDIA Quadro T2000 Mobile / Max-Q, 4 GB VRAM |
| Production runtime | `llama.cpp` CUDA build, `-ngl 99 -cmoe` (MoE-aware), Docker container; `ik_llama.cpp` `3fb19c5` CPU-only as fallback (`LLM_ENGINE=cpu`) |
| Container RAM | ~1.2–7 GiB at steady state (`-cmoe`); ~14.3 GiB in CPU-only fallback |

## Key results

| Decision | Evidence |
|---|---|
| **MoE-aware offload (`-ngl 99 -cmoe`)** | Production since 18/12/2026. ~2.7 GiB VRAM; warm decode ~9.0–11.6 t/s, prefill ~130–133 t/s; container RAM ~1.2–7 GiB; 20/12 clean baseline 10.84–11.45 t/s warm. |
| **Clean A/B validation (2026-12-29)** | 5 alternating cycles, 5 warm runs per configuration: CUDA `-cmoe` 131.98/11.53 t/s vs `ik` CPU-only 74.35/10.14 t/s (prefill/decode medians); paired decode delta median +1.39 t/s (1.14×). Raw logs and summary: `results/raw/ab-clean-20261229/`. |
| **CPU fallback (`ik` CPU-only)** | Same-window 18/12 median 8.45 t/s (5 runs, 7.22–9.12); ~14.3 GiB container RAM; `LLM_ENGINE=cpu`. |
| **Chosen flags** | `-c 32768 -ctk q8_0 -ctv q8_0 -t 6 --parallel 1 --jinja -ub 1024 -cram 2048`; `-t 6` avoids thermal contention, `-ub 1024` improves prefill, `-cram 2048` contains swap. |
| **Rejected alternatives** | Standard layer offload (`-ngl 4/8/10/12`), partial expert offload (`-ncmoe 43/44/46`), `-ser` and CPU speculative decoding: no reliable gain, slower or OOM. Details: [`docs/en/results.md`](docs/en/results.md). |

## What this repo contains

- `docs/en/`, `docs/it/` — hardware, methodology, detailed results,
  limitations, data dictionary and OpenCode agent integration.
- `results/` — `benchmarks.csv` (120 rows), `gpu-offload.csv`, raw logs under
  `raw/` (17–20/12/2026 plus the 2026-12-29 A/B under `raw/ab-clean-20261229/`),
  provenance exceptions, generated summary and deterministic SVG charts.
- `bench/` — benchmark client, safety-preflight launchers, provenance
  verifier, counterbalanced A/B harness, functional agent evaluation,
  chart/summary generators, repository validator and legacy sweep scripts.
- `configs/` — production server flags and OpenCode agent prompt.
- `tests/`, `Makefile`, `.github/` — automated checks, CI and Dependabot.
- Code: MIT ([`LICENSE`](LICENSE)); documentation, logs and data: CC-BY-4.0
  ([`LICENSE-DATA`](LICENSE-DATA)).

## Reproduce the tests

Requirements: Docker, Python 3, the `ik` server binary (CPU tests) or
`nvidia-container-toolkit` (GPU tests). The model is not in the repo.

```sh
# 1) Machine fingerprint and benchmark launchers (temporary port 18081)
bench/fingerprint.sh > results/fingerprint.txt
BENCH_LOG_DIR="$PWD/results/raw" bench/bench_ik_cpu.sh ik-cpu -ub 1024 -cram 2048 \
  | tee results/raw/ik-cpu.log
BENCH_LOG_DIR="$PWD/results/raw" bench/bench_cuda_gpu.sh cuda-cmoe -ngl 99 -cmoe -ub 1024 -cram 2048 \
  | tee results/raw/cuda-cmoe.log

# 2) Regenerate summary and charts; plan A/B or run functional checks
python3 bench/summarize.py --format markdown --output results/summary.md
python3 bench/plot_gpu_svg.py
python3 bench/plot_experiments_svg.py
python3 bench/bench_ab.py --dry-run
python3 bench/bench_ab.py --cycles 5 --runs 2 --log-dir /tmp/ab-clean --prefix ab-clean
python3 bench/agent_eval.py --suite api --base http://127.0.0.1:8081
python3 bench/agent_eval.py --suite opencode --cases plain,file
```

Launchers verify model SHA256, refuse to run while production `ai-coder` is
active, require a unique container/port and check available RAM/VRAM;
environment overrides and diagnostic escape hatches are documented in
[`docs/en/methodology.md`](docs/en/methodology.md). Historical CSV data are
from 2026-12-17/18/20; the clean 2026-12-29 A/B is archived separately under
`results/raw/ab-clean-20261229/` without modifying `results/benchmarks.csv`.
Agent-eval live outputs are not archived in this revision.

## Validation and quality checks

```sh
make check
```

`make check` runs the same checks as GitHub Actions:

- `bench/validate_repo.py` validates CSV schemas and numeric fields, EN/IT
  documentation parity, local Markdown links and scans versioned text for
  personal paths or credentials; it verifies row-level CSV provenance with
  `bench/raw_logs.py` against 57 raw logs (117 measurements + 3 startup
  failures, explicit exceptions only) and recomputes the archived A/B summary
  from its raw logs.
- The unit test suite, `ruff`, `shellcheck`, deterministic SVG/summary checks
  and `compileall` verify the scripts and generated artifacts.

Python lint tooling is pinned in [`requirements-dev.txt`](requirements-dev.txt). CI pins action commit
SHAs, uses read-only permissions, cancels superseded runs and enforces a
timeout; Dependabot proposes weekly Actions and pip updates.
Dataset fields and raw-log conventions are in
[`docs/en/data-dictionary.md`](docs/en/data-dictionary.md).

## Caveats

- The **laptop is shared with other processes**: treat numbers as relative
  comparisons within the same window, not dedicated-machine records. The
  2026-12-29 A/B started at load 0.76 with no model container, but desktop and
  OpenCode processes remained active; warm-run load medians were 1.53 (`cmoe`)
  and 3.93 (CPU-only, including the `ik` server's own CPU use).
- Production validation covered four basic OpenCode sessions and a 3617-token
  API prompt, not long multi-turn sessions near the 28k limit. Startup takes
  ~90–160 s and the first request adds ~60–82 s of cold page-in.
- The CPU was capped at 70% (`intel_pstate/max_perf_pct = 70`, ~3.3 GHz) to
  avoid thermal throttling (~90–95 °C at 100%).
- Model weights are not included (12.6 GB): use the same file and verify the
  SHA256. The model is an *abliterated* variant of
  Qwen3-30B-A3B-Instruct-2507; check upstream model and quantization terms
  before redistribution. Historical/qualitative numbers without raw logs are
  listed in [`docs/en/limitations.md`](docs/en/limitations.md).

## Sources

- `ik_llama.cpp`: <https://github.com/ikawrakow/ik_llama.cpp>
- `llama.cpp`: <https://github.com/ggml-org/llama.cpp>
- Model: `Huihui-Qwen3-30B-A3B-Instruct-2507-abliterated` (GGUF IQ3_M imatrix)

## License

Code and scripts: MIT ([`LICENSE`](LICENSE)). Documentation, logs and data:
CC-BY-4.0 ([`LICENSE-DATA`](LICENSE-DATA)).
