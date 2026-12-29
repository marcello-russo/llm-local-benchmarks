English | [Italiano](../it/results.md)

# Results

All values are in tokens/s. `pp` = prefill/prompt processing, `tg` =
generation/decode. Full data is in `results/benchmarks.csv`; raw logs in
`results/raw/`.

## 1. Chosen configuration

Production (`llm-coder`, adopted 2026-12-18 after OpenCode validation) uses
the standard CUDA build with **MoE-aware offload**:

```text
CUDA llama.cpp, MoE-aware offload:
-ngl 99 -cmoe -c 32768 -ctk q8_0 -ctv q8_0 -t 6 --parallel 1 --jinja
-ub 1024 -cram 2048
```

- Prefill ~130–133 t/s warm; decode ~10.8–11.5 t/s warm (2026-12-18
  production 11.25–11.33; 2026-12-20 clean baseline 10.84–11.45); first main
  request after startup cold 66.67 s (16.69/5.38 t/s)
- ~2.7 GiB VRAM (2,731–2,789 MiB); container RAM ~1.2–7 GiB (1.8–2.5 GiB in
  the clean baseline; weights page in lazily)
- Startup ~94–160 s (128 s measured on 2026-12-20); first request after
  startup ~60–82 s, then cached and fast
- Context 32,768 tokens, API cost 0

Fallback: CPU-only `ik_llama.cpp` (`LLM_ENGINE=cpu`):

```text
ik_llama.cpp, CPU-only:
-ngl 0 -c 32768 -ctk q8_0 -ctv q8_0 -t 6 --parallel 1 --jinja
-rtr -ub 1024 -cram 2048
```

- Prefill ~50–65 t/s (depends on external load)
- Decode ~6–10 t/s, stable window ~8–10 t/s on a quiet machine
- Container RAM ~14.3 GiB; zram swap dropped from ~16 to ~6–7 GiB with `-cram 2048`

## 2. CPU threads (`results/raw/2026-12-17-threads.log`)

Two rounds with `-t 6/8/10/12`.

| Config | Round 1 pp/tg | Round 2 pp/tg | Note |
|---|---|---|---|
| `-t 6` | 59.96 / 6.38 | 50.94 / 5.94 | chosen: 6 physical cores |
| `-t 8` | 55.28 / 5.77 | 55.02 / 5.87 | no gain |
| `-t 10` | 56.66 / 5.69 | 55.75 / 5.99 | no gain |
| `-t 12` | 53.18 / 5.65 | 37.13 / 0.43 | round 2 with load 39.6 and throttling; outlier |

## 3. CPU flags and options

Medians per configuration (`results/benchmarks.csv`); each sweep has 2–3
counterbalanced cycles unless noted.

| Sweep | Config | n | pp median | tg median | Outcome |
|---|---|---:|---:|---:|---|
| flags1 | base | 2 | 55.16 | 7.01 | — |
| flags1 | `-muge` | 2 | 51.86 | 6.79 | rejected |
| flags1 | base | 2 | 64.38 | 8.89 | — |
| flags1 | `-thp` | 2 | 56.12 | 8.38 | rejected |
| flags1 | base | 2 | 69.00 | 9.08 | — |
| flags1 | `OMP_WAIT_POLICY=ACTIVE` | 2 | 72.62 | 10.01 | faster during inference but ~500% CPU idle: rejected |
| flags1 | `-fa off` | 0 | — | — | incompatible with KV `q8_0`: START_FAIL |
| flags2 | base | 2 | 56.62 | 8.77 | — |
| flags2 | `-ub 1024` | 2 | 68.75 | 8.59 | higher prefill, stable decode |
| flags2 | `-cr 0-5` (pin) | 2 | 58.02 | 9.03 | not adopted |
| flags2 | `GOMP_SPINCOUNT=1000000` | 2 | 69.47 | 9.84 | not confirmed in the next sweep |
| flags2 | `GOMP_SPINCOUNT=10000000` | 2 | 60.43 | 8.97 | not adopted |
| flags2 | `OMP_WAIT_POLICY=ACTIVE GOMP_SPINCOUNT=0` | 2 | 62.97 | 7.52 | idle CPU load, rejected |
| flags3 | base | 3 | 56.90 | 8.00 | — |
| flags3 | `GOMP_SPINCOUNT=1000000` | 3 | 56.05 | 8.05 | no gain |
| flags3 | `-ub 1024` | 3 | 60.17 | 8.52 | adopted |
| flags3 | `spin1m + ub1024` | 3 | 60.81 | 7.93 | no extra benefit |

Summary for `-ub 1024`: combining flags2 and flags3, mean prefill goes from
about 57 to 64–65 t/s (+12–14%), decode is substantially unchanged
(~8.5 vs ~8.0–8.8 t/s), RAM is unchanged. The dedicated A/B test with `-tb 12`
(`ab-tb12ub1024`: base 8.00 vs 6.53 t/s) confirmed that increasing the batch
beyond `-ub 1024` hurts; the `t8` sweep under high load (`load 14–19`) is
inconclusive and did not lead to using 8 threads.

## 4. GPU offload (`results/raw/2026-12-17-gpu-*.log`)

Same time window, same model/context/KV, standard CUDA build. Table shows both
runs (run 1 cold, run 2 warm), VRAM at load and external system load (load
average 7–16 during the window).

| Config | VRAM | Run 1 pp/tg | Run 2 pp/tg | Outcome |
|---|---:|---|---|---|
| CUDA `-ngl 0` | 417 MiB | 11.09 / 2.55 | 97.21 / 4.29 | CUDA build baseline |
| CUDA `-ngl 0` repeated | 417 MiB | 8.37 / 3.29 | 122.77 / 5.26 | CUDA build baseline |
| CUDA `-ngl 4` | 1,535 MiB | 11.38 / 2.72 | 83.47 / 2.05 | worse |
| CUDA `-ngl 8` | 2,699 MiB | 9.45 / 1.47 | 86.48 / 2.11 | worse |
| CUDA `-ngl 10` | 3,283 MiB | 10.42 / 1.00 | 90.79 / 6.00 | max usable VRAM; no better |
| CUDA `-ngl 10` repeated | 3,283 MiB | 11.90 / 3.14 | 89.87 / 5.38 | no better |
| CUDA `-ngl 12` | 4,096 MiB | — | — | **OOM**: `cudaMalloc failed`, 344,392,448-byte buffer |
| `ik` CPU-only production (`-ub 1024 -cram 2048`) | 0 | — | 51.35 / **6.28** | production baseline, same period |

Observations:

- The standard CUDA build's prefill (`-ngl 0`) is higher than `ik` in these
  runs, but decode is lower; comparing different builds on a noisy machine is
  not clean.
- **Within the same CUDA build**, maximum offload (`-ngl 10`) does not beat
  `-ngl 0`: ~5.4–6.0 vs ~4.3–5.3 t/s (overlapping) and below `ik` CPU-only
  (6.28 t/s in this period; 7–10 t/s under quieter conditions).
- More than 10 layers do not fit: `-ngl 12` fails at allocation.
- Historical note: an earlier test (no raw log) reported 7.3 t/s with offload
  vs 7.7 t/s CPU-only; the 2026-12-17 test confirms the conclusion.

## 4b. MoE-aware GPU offload (2026-12-18, `results/raw/2026-12-18-gpu-*.log`)

Same model/context/KV/threads, standard CUDA build. MoE-aware offload keeps the
experts on CPU and puts attention/KV (and optionally a few expert layers) on
the 4 GB GPU. Session windows were shared (load roughly 3–5 for `-ngl 0` and
`-cmoe`, 4.8–6.2 for `-ncmoe 46`).

| Config | Container RAM | VRAM | Cold pp/tg | Warm pp/tg |
|---|---:|---:|---|---|
| CUDA `-ngl 0` | 3.122 GiB | 417 MiB | 14.92 / 3.91 | 127.29 / 5.77 · 126.23 / 5.77 |
| CUDA `-ngl 99 -cmoe` | 5.231 GiB | 2,731 → 2,779 MiB | 13.33 / 4.08 | 129.10 / 9.03 · 130.03 / 7.62 |
| CUDA `-ngl 99 -cmoe` repeat | 1.192 GiB | 2,731 → 2,773 MiB | 16.43 / 5.09 | 128.99 / 9.84 · 128.31 / 10.50 |
| CUDA `-ngl 99 -cmoe --load-mode none` | 13.1 → 13.11 GiB | 2,755 → 2,809 MiB | 16.59 / 5.02 | 135.27 / 10.72 · 135.57 / 10.19 |
| CUDA `-ngl 99 -ncmoe 46` (2 expert layers on GPU) | 4.054 → 4.566 GiB | 3,225 → 3,273 MiB | 13.05 / 4.41 | 127.26 / 8.28 · 126.32 / 7.90 |
| CUDA `-ngl 99 -ncmoe 44` | — | 4,096 MiB | — | **START_FAIL**: OOM in `ggml_cuda_graph_launch_chunk` / `cudaGraphInstantiate` |
| CUDA `-ngl 99 -ncmoe 43` | — | 4,096 MiB | — | **START_FAIL**: `cudaMalloc failed` allocating 292.02 MiB compute pp buffers |
| `ik` CPU-only production (`-ub 1024 -cram 2048`) | 14.29 GiB | 0 | — | warm pp/tg 65.09 / 8.68, 65.22 / 8.44, 60.27 / 7.22, 61.91 / 8.45, 66.90 / 9.12 (5 runs) |

Observations:

- **Within the same CUDA build**, MoE-aware offload (`-ngl 99 -cmoe`) uses
  ~2.7 GiB VRAM and roughly doubles decode vs `-ngl 0` on the GPU
  (warm 7.62–10.50 vs 5.77 t/s). Prefill is similar to CUDA `-ngl 0`
  (~126–130 t/s).
- Compared with the same-window `ik` CPU-only baseline (median pp 65.09,
  tg 8.45 t/s; range 7.22–9.12 over 5 interleaved runs), `-cmoe` is faster on
  prefill (~128–135 vs ~60–67 t/s) and on warm decode (~9.4–10.5 vs
  8.45 t/s); distribution still overlaps the baseline (7.62 in one warm run).
  After further production validation (section 4d), `-cmoe` was **adopted in
  production on 2026-12-18**.
- `-ncmoe 46` (2 expert layers on GPU) is slower than `-cmoe` (warm
  8.28/7.90 t/s) and uses more VRAM; `-ncmoe 44` and `-ncmoe 43` fail to
  start (CUDA OOM).
- `--load-mode none` holds ~13.1 GiB of container RAM (vs 5.2 GiB at
  load / 2.3 GiB steady for default `-cmoe`, and 1.2 GiB in the repeat) and
  reaches the highest prefill/decode (~135 t/s, 10.2–10.7 t/s), but the extra
  memory is not reclaimable and the gain is not large enough to justify it;
  not adopted.

## 4c. `-ser` and speculative decoding (2026-12-18)

CPU-only `ik_llama.cpp`, production flags plus each option; 2 runs per setting
(`-ser` requires an argument, e.g. `-ser 6,0.5`; `-ser` alone consumed
`--host` and failed).

| Config | n | pp median | tg median | Outcome |
|---|---:|---:|---:|---|
| `ik` baseline (same window) | 5 | 65.09 | 8.45 | reference |
| `-ser 6,0.5` | 2 | 55.86 | 7.68 | slower |
| `-ser 6,0.8` | 2 | 63.34 | 8.53 | overlapping |
| `-ser 6,1` | 2 | 69.16 | 9.67 | faster in this sample |
| `-ser 4,1` | 2 | 69.71 | 9.68 | faster in this sample |
| `-ser 8,1` | 2 | 66.30 | 9.00 | overlapping |
| `-ser 2,1` | 2 | 65.77 | 8.62 | overlapping |

The `-ser` results are non-monotonic and overlap the baseline range
(7.22–9.12 t/s) with only 2 runs each; no reliable gain is established and
output quality was not assessed. Not adopted.

Speculative decoding with `Qwen/Qwen3-0.6B-GGUF` (`Qwen3-0.6B-Q8_0.gguf`,
610 MiB, SHA256 `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`,
draft model not included in this repo):

- `-md` alone did **not** activate speculative decoding in ik build `3fb19c5`;
  it requires `--spec-type draft:n_max=4`.
- Direct-server diagnostic: wall 27.54 s, pp 49.43 t/s, tg **7.13 t/s**,
  acceptance **49/49 (100%)** on this repetitive benchmark, draft duration
  5,513 ms (5.5 s) on CPU. Slower than the same-window baseline (~8.4–9.0 t/s)
  despite 100% acceptance because generating the draft on CPU costs more than
  it saves.
- Explicit runs with the draft hit a load spike (load 16.67 / 18.85, system
  17–24): wall 46.18 / 55.12 s, pp 34.91 / 27.92 t/s, tg 3.22 / 2.87 t/s,
  container RAM 16.8 GiB; not comparable to the baseline. Not adopted; the
  draft file was removed afterwards.

## 4d. Production adoption and validation (2026-12-18)

On 2026-12-18 the production `llm-coder` service was switched to
`-ngl 99 -cmoe -ub 1024 -cram 2048` (standard CUDA build, pinned image digest)
and validated against real OpenCode agent sessions on the shared laptop
(load ~2–5 during the checks):

| Check | Result |
|---|---|
| Simple Italian answer | proportional Italian answer; 39.85 s warm, 81.76 s for the first query after startup (cold page-in) |
| Read + write tool call | 14.69 s, output file correct |
| Websearch | 105.39 s, one search, cited URL |
| Webfetch `https://example.com` | 31.24 s, one fetch, no loop |

Production benchmark runs on the systemd container (warm, `BENCH_RUNS=3`,
`results/raw/2026-12-18-production-cmoe-warm.log`): load 2.15/3.43/3.45,
prefill 132.76/130.96/131.19 t/s, decode 11.33/11.29/11.25 t/s, wall
12.47/12.60/12.60 s; container RAM 1.205 GiB, VRAM 2,787 MiB.

Longer prompt (`results/raw/2026-12-18-production-cmoe-long870.log`): 3617
tokens (4× benchmark prompt), 32 generated; at load 2.33 wall 30.33 s, prefill
133.60 t/s, decode 9.57 t/s; container RAM 1.78 GiB, VRAM 2,789 MiB.

Clean baseline (2026-12-20, `results/raw/2026-12-20-production-cmoe-clean.log`):
production stopped and the same flags run in a temporary container on a quiet
window (pre-run load 0.44, no model VRAM in use; other desktop apps and
containers still running). Startup took 128 s. Run 1 (first main request,
cold mmap page-in) took 66.67 s: prefill 16.69 t/s, decode 5.38 t/s, load 1.35,
container RAM 1.799 GiB, VRAM 2,731 MiB, 58 °C. Runs 2–5 (warm): wall
12.83/12.48/12.55/12.56 s, prefill 131.02/131.82/130.86/130.83 t/s, decode
10.84/11.45/11.40/11.39 t/s; load 1.74/2.49/2.93/3.03, container RAM
2.49 GiB, VRAM 2,761–2,775 MiB, 64–70 °C. The 3617-token prompt gave wall
30.50 s, prefill 131.98 t/s, decode 10.05 t/s, load 2.92, RAM 2.489 GiB,
VRAM 2,785 MiB, 71 °C. The load rose during container start and benchmark
from the 0.44 pre-run value; production was restarted afterwards (`/health`
HTTP 200).

Operational notes: startup takes ~94–160 s because mainline `-cmoe` mmaps the
weights and pages them in lazily, and the first request after startup adds
~60–82 s; afterwards it stays cached. The CPU-only `ik_llama.cpp` setup is
kept as an explicit fallback (`LLM_ENGINE=cpu`). The validation covers four
basic OpenCode sessions and the 3617-token prompt; long multi-turn sessions
near the 28k context limit were not stress-tested.

## 4e. Clean counterbalanced A/B validation (2026-12-29)

Production was stopped and `bench/bench_ab.py` ran five alternating cycles
(`cmoe,cpu` / `cpu,cmoe`) on the shared laptop. Pre-run conditions were load
0.76, no model container active, GPU idle (1 MiB) and swap ~0; desktop and
OpenCode processes remained active. Each invocation performed one cold run and
one warm run; run 1 is excluded from all medians below. All 10 launcher
invocations completed with empty stderr and no container remained. After the
CPU-only invocations zram swap had risen to ~2.5 GiB while the model was
inactive.

| Config | Warm runs | Prefill median (t/s) | Decode median (t/s) | Decode min–max (t/s) | Load median |
|---|---:|---:|---:|---:|---:|
| CUDA `-ngl 99 -cmoe` | 5 | 131.98 | 11.53 | 10.58–11.61 | 1.53 |
| `ik` CPU-only | 5 | 74.35 | 10.14 | 10.10–10.16 | 3.93 |

Paired decode deltas (`cmoe − cpu`, median of warm runs per cycle):
+1.34 / +1.39 / +1.45 / +0.43 / +1.45 t/s (ratios 1.133× / 1.137× / 1.143× /
1.042× / 1.143×), median **+1.39 t/s** (range +0.43 to +1.45). Prefill deltas
were +57.06 to +62.30 t/s. Cycle 4's `-cmoe` warm decode (10.58 t/s) is the
only clear outlier; CPU-only warm-run load was higher in part because the `ik`
server itself uses CPU threads (warm load up to 7.33 in cycle 5).

Raw launcher logs and the generated summary are in
`results/raw/ab-clean-20261229/`:
[`ab-clean-20261229-summary.md`](../../results/raw/ab-clean-20261229/ab-clean-20261229-summary.md)
and `ab-clean-20261229-summary.json`. These A/B results are a separate
validation and are not added to `results/benchmarks.csv`.

## 5. Quality and quantization choices

Functional/qualitative tests (not logged as JSON benchmarks; reported from the
original project, to be repeated with a dedicated harness for a public
measurement):

| Test | IQ3_M |
|---|---|
| A/B/C boxes (36 balls) | ✓ |
| IBAN regex | ✓ |
| LRU cache O(1) | ✓ |
| time 14:35 + 2h47 | 17:22 ✓ |
| direct tool call | ✓ |
| OpenCode read + write | ✓ |
| OpenCode websearch | ✓ (~45 s) |

Quantization comparisons:

- **Q2_K**: ~15.6 t/s but failed the O(1) LRU cache task (O(n) list instead of
  a doubly linked list): rejected for quality loss.
- **Q3_K_M**: same generation speed (~9.0 t/s), worse prefill (~32.5 s vs
  ~23.2 s for 1.4k tokens): rejected.
- **IQ3_M**: chosen trade-off (12.6 GB, ~9 t/s in early tests).
- **Q4**: ~15 GB, does not fit comfortably in 30 GiB with other workloads.
- **Qwen4-35B-A3B**: weights too large, PLE read from SSD, slower decode:
  rejected.

## 6. Charts and generated summary

![Decode and VRAM per GPU configuration](../../results/gpu-offload.svg)

The SVG is generated deterministically from `results/gpu-offload.csv` by
`bench/plot_gpu_svg.py`; bars are medians, whiskers are min–max and labels
include warm-run counts. The Italian version is `results/gpu-offload.it.svg`.
Note: the chart includes the 2026-12-18 warm test runs (`cuda-cmoe-ngl99` and
its repeat) and the production `-cmoe` series (`cuda-cmoe-prod`, 3 warm runs),
alongside the 2026-12-17 standard offload results; `-ncmoe` and
`--load-mode none` rows are visible in `results/gpu-offload.csv`.

`results/summary.md` is a generated table of per-group medians, min–max,
decode Q1–Q3 and run counts for every group in `results/benchmarks.csv`
(`bench/summarize.py`). `results/experiments.svg` and
`results/experiments.it.svg` (generated by `bench/plot_experiments_svg.py`)
show prefill and decode medians with min–max whiskers and sample counts for the
main comparison configurations. All generated artifacts are checked by
`make check`.
