English | [Italiano](README.it.md)

[![CI](https://github.com/marcello-russo/llm-local-benchmarks/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/marcello-russo/llm-local-benchmarks/actions/workflows/ci.yml)

# Local 30B LLM on CPU+GPU: reproducible benchmarks and configuration

This repository collects the benchmarks, raw logs and scripts used to size and
tune a local 30B LLM (MoE) on a laptop with 30 GiB RAM and a 4 GB GPU, without
cloud APIs.

**Main result:** the production model runs with **MoE-aware offload**
(`-ngl 99 -cmoe`, experts kept on CPU, attention/KV on GPU) on the standard
CUDA build: ~2.7 GiB VRAM, prefill ~128–135 vs ~60–74 t/s and warm decode
~9–11.5 vs ~8.4–10.1 t/s for CPU-only `ik_llama.cpp` on the shared laptop; a
clean counterbalanced A/B on 2026-12-29 measured 131.98/11.53 vs 74.35/10.14
t/s (prefill/decode medians, five warm runs each). After validation with real
OpenCode sessions (Italian answer, read/write tool
call, websearch, webfetch, no loops) it was **adopted in production on
2026-12-18**; the CPU-only `ik` configuration remains the fallback
(`LLM_ENGINE=cpu`). Standard layer offload (`-ngl 4/8/10/12`) brings no
benefit / goes OOM; `-ser` and CPU speculative decoding showed no reliable
gain; partial expert offload (`-ncmoe 44/43`) goes OOM and `-ncmoe 46` is
slower.

## Setup at a glance

| Item | Value |
|---|---|
| Model | `Huihui-Qwen3-30B-A3B-Instruct-2507-abliterated.i1-IQ3_M.gguf` (Qwen3-30B-A3B, ~3B active MoE, IQ3_M imatrix) |
| Weight size | 12.6 GB (`sha256 490dd4f563fd052179025c5aad16229831263b2f2c0fbbe815361905403b4f7a`) |
| Context | 32,768 tokens, KV cache `q8_0` (~1.7 GB) |
| Machine | Dell Precision 5540, Intel i7-9850H (6 cores / 12 threads), 30 GiB visible RAM, Pop!_OS 24.04 |
| GPU | NVIDIA Quadro T2000 Mobile / Max-Q, 4 GB VRAM |
| Production runtime | `llama.cpp` CUDA build, `-ngl 99 -cmoe` (MoE-aware), Docker container; `ik_llama.cpp` `3fb19c5` CPU-only as fallback (`LLM_ENGINE=cpu`) |
| Typical throughput | prefill ~128–135 tokens/s, warm decode ~9–11 tokens/s; first request after startup slower (weights paged in) |
| Container RAM | ~1.2–7 GiB at steady state (`-cmoe`); ~14.3 GiB in CPU-only fallback |
| API cost | 0 |

## What this repo contains

- `docs/en/` and `docs/it/` — hardware, methodology, detailed results,
  limitations, data dictionary and OpenCode agent integration (English and
  Italian).
- `results/benchmarks.csv` — parsed data (120 rows) with load, RAM, VRAM,
  prefill, decode and notes.
- `results/raw/` — original logs from 2026-12-17, 2026-12-18 and 2026-12-20,
  including CUDA server logs and production validation runs, plus the
  `ab-clean-20261229/` clean counterbalanced A/B logs and summary.
- `results/gpu-offload.csv`, `results/gpu-offload.svg` (English chart) and
  `results/gpu-offload.it.svg` (Italian chart) — GPU-focused dataset and
  generated charts.
- `results/summary.md`, `results/experiments.svg` and
  `results/experiments.it.svg` — generated per-group dispersion summary and
  bilingual overview charts.
- `results/raw/provenance-exceptions.json` — explicit reasons for historical
  context fields that were recorded outside the raw log.
- `bench/` — benchmark client, CPU/GPU launchers with safety preflight, raw-log
  provenance verifier, counterbalanced A/B harness, functional agent
  evaluation, fingerprint, summary/chart generators and repository validator;
  original sweep scripts under `bench/legacy/`.
- `configs/` — production server flags and OpenCode agent prompt.
- `tests/`, `Makefile`, `.github/workflows/ci.yml`, `.github/dependabot.yml` —
  automated data/docs/script checks, CI and dependency updates.
- License: MIT for code, CC-BY-4.0 for documentation and data.

## Key results

| Decision | Evidence |
|---|---|
| **CPU-only (`-ngl 0`)** | 18/12 same-window baseline with `ik`: median 8.45 t/s (5 runs, 7.22–9.12) and 6.28 t/s on 17/12. Now the CPU fallback (`LLM_ENGINE=cpu`), production uses `-cmoe`. |
| **Standard layer offload (`-ngl 4/8/10/12`)** | With the GPU: `-ngl 10` uses 3.3 GiB VRAM and reaches ~5.4–6.0 t/s (17/12 warm runs) vs CUDA `-ngl 0` ~4.3–5.3/5.77; `-ngl 12` goes OOM (`cudaMalloc failed`). |
| **MoE-aware offload (`-ngl 99 -cmoe`)** | **Adopted in production 18/12/2026** after OpenCode validation. ~2,731–2,789 MiB VRAM; warm decode 9.03–11.46 t/s, prefill ~130–133 t/s; 20/12 clean baseline warm runs 10.84–11.45 t/s, 3617-token prompt 131.98 t/s (10.05 t/s decode), first main request cold 66.67 s; container RAM ~1.2–7 GiB. `-ncmoe 46` slower (8.28/7.90); `-ncmoe 44/43` OOM; `--load-mode none` ~13.1 GiB RAM with no clear gain. |
| **Clean A/B validation (2026-12-29)** | 5 alternating cycles, 5 warm runs per configuration: CUDA `-cmoe` 131.98/11.53 t/s vs `ik` CPU-only 74.35/10.14 t/s (prefill/decode medians); paired decode delta median +1.39 t/s (1.14×). Raw logs and summary: `results/raw/ab-clean-20261229/`. |
| **`-ser` expert reduction** | 18/12 `ik` CPU-only: settings `6,0.5` / `6,0.8` / `6,1` / `4,1` / `8,1` / `2,1` gave medians 7.68–9.68 t/s vs baseline 8.45, non-monotonic and overlapping → no reliable gain; quality not assessed. |
| **Speculative decoding** | Qwen3-0.6B-Q8 draft (`--spec-type draft:n_max=4`): 100% acceptance (49/49) on the repetitive benchmark still gave 7.13 t/s vs ~8.4–9.0 same-window baseline; draft CPU cost 5.5 s. Runs under load spike 17–24 not comparable; not adopted. |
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

# 3b) Production MoE-aware offload (experts on CPU, attention/KV on GPU)
BENCH_LOG_DIR="$PWD/results/raw" BENCH_RUNS=3 \
  bench/bench_cuda_gpu.sh cuda-cmoe -ngl 99 -cmoe -ub 1024 -cram 2048 \
  | tee results/raw/cuda-cmoe.log

# 4) Summarize CSV data and regenerate deterministic artifacts
python3 bench/summarize.py
python3 bench/summarize.py --format markdown --output results/summary.md
python3 bench/plot_gpu_svg.py
python3 bench/plot_experiments_svg.py

# 5) Plan or run a counterbalanced A/B (production must be stopped)
python3 bench/bench_ab.py --dry-run
python3 bench/bench_ab.py --cycles 5 --runs 2 --log-dir /tmp/ab-clean --prefix ab-clean

# 6) Functional checks against a running local server / OpenCode
python3 bench/agent_eval.py --suite api --base http://127.0.0.1:8081
python3 bench/agent_eval.py --suite opencode --cases plain,file
```

Launchers and fingerprint accept: `AI_ROOT`, `MODEL_FILE`, `IK_DIR`,
`LLM_IMAGE`, `BENCH_PORT`, `BENCH_LOG_DIR`, `BENCH_RUNS`,
`BENCH_BASE_FLAGS`, `BENCH_CONTAINER`, `BENCH_ENV`, `PROD_CONTAINER`.
Before starting a container, `bench/lib_safety.sh` verifies the model SHA256
(`MODEL_SHA256` overrides the expected digest), refuses to run while the
production `ai-coder` container is active (`BENCH_ALLOW_PROD=1` overrides with a
warning), requires a free unique container name and port, and checks available
RAM (`BENCH_MIN_AVAIL_GB`, default 16 GiB) and free VRAM (`BENCH_MIN_VRAM_MIB`,
default 3000 MiB) for GPU runs. `BENCH_SKIP_VERIFY=1` and
`BENCH_SKIP_RESOURCE_CHECK=1`, as well as `BENCH_ALLOW_PROD=1`, print a warning
and are intended only for controlled diagnostics. Logs and CSVs in this repo
were measured on 2026-12-17, 2026-12-18 and 2026-12-20; the clean A/B
validation from 2026-12-29 is archived separately under
`results/raw/ab-clean-20261229/` (10 raw launcher logs and generated summary,
without changing `results/benchmarks.csv`). The agent evaluation harness is
included and unit-tested; its live outputs are not archived in this revision
(see [`docs/en/limitations.md`](docs/en/limitations.md)).

## Validation and quality checks

```sh
make check
```

`make check` runs the same checks as GitHub Actions:

- `bench/validate_repo.py` validates CSV schemas and numeric fields, local
  Markdown links, EN/IT documentation parity and scans every versioned text
  file (docs, scripts, configs, data and SVG) for personal paths or credential
  patterns; it runs the row-by-row provenance check in `bench/raw_logs.py`
  (117 measurements and 3 startup failures against referenced raw logs, with
  declared context supplements only in `results/raw/provenance-exceptions.json`)
  and recomputes the archived A/B summary from its raw logs, verifying the
  committed JSON/Markdown match;
- `python3 -m unittest discover -s tests -v` tests the benchmark client,
  provenance parser, A/B ordering/summaries, agent evaluation (fake HTTP server
  and fake OpenCode CLI), validators and deterministic charts/summary;
- `shellcheck -x` lints all shell scripts;
- `python3 bench/plot_gpu_svg.py --check` and
  `python3 bench/plot_experiments_svg.py --check` verify all committed SVG
  charts;
- `python3 bench/summarize.py --format markdown --check` verifies
  `results/summary.md`, and `python3 -m compileall -q bench tests` checks Python
  syntax.

GitHub Actions runs the same `make check` with pinned action commit SHAs,
read-only permissions, concurrency cancellation and a timeout; Dependabot
proposes weekly GitHub Actions updates.

Dataset fields, raw-log conventions and known gaps are in
[`docs/en/data-dictionary.md`](docs/en/data-dictionary.md)
([versione italiana](docs/it/data-dictionary.md)); provenance limits remain in
[`docs/en/limitations.md`](docs/en/limitations.md).

## Context and caveats

- Numbers come from a **laptop shared with other processes** (load average
  often 6–16 during tests; 18/12 GPU/SER windows mostly ~3–8, speculative
  explicit runs hit 17–24): absolute values are lower than on a quiet machine
  and should be read as configuration comparisons within the same window, not
  as absolute records.
- The 2026-12-29 clean A/B started with no model container, GPU idle and
  pre-run load 0.76, but desktop/OpenCode processes remained active; warm-run
  load had median 1.53 for `-cmoe` and 3.93 for CPU-only (the `ik` server
  itself uses CPU threads). It is a cleaner shared-host validation, not a
  dedicated-machine record.
- The production switch to `-cmoe` was validated with four basic OpenCode
  sessions (Italian answer, read/write, websearch, webfetch) and a 3617-token
  API prompt, on a shared machine load ~2–5; it has not been stress-tested on
  long multi-turn sessions near the 28k input limit. Startup takes ~90–160 s
  and the first request after startup is slower (~60–80 s cold page-in), then
  stays cached in the container. `-ser` and speculative decoding were tested
  and not adopted. The Qwen3-0.6B draft is not included in the repo (Hugging
  Face URL and SHA256 in [`docs/en/results.md`](docs/en/results.md)).
- The CPU was capped at 70% (`intel_pstate/max_perf_pct = 70`, ~3.3 GHz) to
  avoid thermal throttling (~90–95 °C at 100%).
- Model weights are not included (12.6 GB): use the same file and verify the
  SHA256. Results apply to this exact file and quantization; the model is an
  *abliterated* variant of Qwen3-30B-A3B-Instruct-2507, and upstream model and
  quantization terms should be checked before redistribution.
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
