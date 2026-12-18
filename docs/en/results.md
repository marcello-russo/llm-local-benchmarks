English | [Italiano](../it/results.md)

# Results

All values are in tokens/s. `pp` = prefill/prompt processing, `tg` =
generation/decode. Full data is in `results/benchmarks.csv`; raw logs in
`results/raw/`.

## 1. Chosen configuration

```text
ik_llama.cpp, CPU-only:
-ngl 0 -c 32768 -ctk q8_0 -ctv q8_0 -t 6 --parallel 1 --jinja
-rtr -ub 1024 -cram 2048
```

- Prefill ~50–65 t/s (depends on external load)
- Decode ~6–10 t/s, stable window ~8–10 t/s on a quiet machine
- Container RAM ~14.3 GiB; zram swap dropped from ~16 to ~6–7 GiB with `-cram 2048`
- Context 32,768 tokens, API cost 0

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

## 6. Chart

![Decode and VRAM per GPU configuration](../../results/gpu-offload.svg)
