English | [Italiano](../it/data-dictionary.md)

# Data dictionary and validation

This document defines the datasets, raw-log conventions and generated artifacts
in this repository. The schema and provenance links below are checked by
`make check`.

## `results/benchmarks.csv`

Long-format benchmark table (UTF-8 CSV, currently 120 data rows). Each row is
one measured request from `bench/bench30.py` or one server start failure
recorded in the sweep logs.

| Column | Type | Meaning |
|---|---|---|
| `date` | ISO date | Benchmark date (`YYYY-MM-DD`, local time) |
| `experiment` | string | Sweep or comparison group (for example `threads`, `flags1`, `gpu-offload`, `gpu-moe-offload`, `ser`, `speculative`) |
| `config` | string | Configuration identifier within the experiment (for example `t6`, `cuda-cmoe-ngl99`) |
| `run` | string | Run label/number as written in the raw log (`1`–`5`, `r1`–`r2`, `c1`–`c3`) |
| `load_avg_1m` | float | System 1-minute load average at measurement time |
| `mem_gib` | float | Container memory usage from `docker stats`, in GiB |
| `mem_total_gib` | float | Total memory reported alongside `mem_gib` by `docker stats`, in GiB |
| `vram_mib` | int | GPU memory used from `nvidia-smi`, in MiB |
| `temp_c` | float | GPU temperature in °C |
| `freq_mhz` | int | CPU frequency in MHz |
| `prompt_n` | int | Prompt tokens reported by llama-server |
| `gen_n` | int | Generated tokens reported by llama-server |
| `wall_s` | float | Client-side request wall time in seconds |
| `pp_tps` | float | Prefill/prompt-processing throughput, tokens/s |
| `tg_tps` | float | Generation/decode throughput, tokens/s |
| `notes` | string | Free-form annotation (`warm run`, cold start, `START_FAIL`, outlier) |
| `raw_log` | path | Raw log path relative to the repository root |

Missing values are **blank**, not zero: early sweeps did not record every
system metric. Rows for server start failures (`START_FAIL` in `notes`) have
blank timing fields and keep the available load/VRAM fields. Timing fields
(`wall_s`, `pp_tps`, `tg_tps`) must be either all present or all blank.

## `results/gpu-offload.csv`

Curated 37-row subset of `benchmarks.csv` with the same schema, used to render
the GPU-offload chart. The validator requires every row to match an exact row
in `results/benchmarks.csv`; it is not a separate measurement set.

## Raw logs

`results/raw/` contains 47 UTF-8 `.log` files from 2026-12-17, 2026-12-18 and
2026-12-20:

- benchmark logs written by the launchers contain `=== <config>` headers,
  load/memory/VRAM observations and one JSON line per measured request;
- `*-server-*.log` and `results/raw/gpu-server/*.log` are server stdout/stderr
  captures (model load, offload, OOM and startup diagnostics);
- each CSV `raw_log` reference points to the main log for that row; auxiliary
  server logs support diagnosis and are not all referenced row-by-row in the
  CSV.

`results/fingerprint.txt` is the machine/software snapshot collected on
2026-12-17 by `bench/fingerprint.sh`; see [`hardware.md`](hardware.md).

## Generated artifacts

- `results/gpu-offload.svg` (English) and `results/gpu-offload.it.svg`
  (Italian) are generated deterministically from `results/gpu-offload.csv` by
  `bench/plot_gpu_svg.py`.
- `bench/summarize.py` prints per-experiment/config medians, min/max and row
  counts from `results/benchmarks.csv`.
- `make check` validates CSV schema and numeric fields, raw-log references,
  local Markdown links, EN/IT documentation parity, shell scripts, unit tests
  and deterministic chart regeneration. GitHub Actions runs the same checks.

## Provenance and limits

Historical/qualitative results without an archived raw log are deliberately
kept out of the CSV and are listed in [`limitations.md`](limitations.md).
Methodology, hardware and full discussion are in [`methodology.md`](methodology.md),
[`hardware.md`](hardware.md) and [`results.md`](results.md). Documentation,
logs and data are licensed CC-BY-4.0; code is MIT.
