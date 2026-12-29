English | [Italiano](../it/limitations.md)

# Limitations and data provenance

## Experimental noise

- The machine was shared with other processes (builds, containers, browsers,
  tests): load average typically 6–16, occasionally much higher. Absolute
  numbers are therefore lower than on a dedicated machine, and some individual
  runs are outliers (e.g. `-t 12` round 2: 0.43 t/s at load 39.6).
- Comparisons should be read as **relative within the same window**; where
  possible, sweeps were counterbalanced by reversing order between cycles.
- The standard CUDA build (`/app/llama-server` from the image) and
  `ik_llama.cpp` have different CPU kernels: GPU comparisons are made within
  the same build (`-ngl 0` vs `-ngl N`) and against `ik` as the CPU-only
  reference/fallback.
- GPU tests on 2026-12-17 have one session per configuration (two runs, cold/
  warm); `-ngl 0` and `-ngl 10` were each repeated twice.
- 2026-12-18 GPU/SER windows ran at load mostly ~3–8, but the speculative
  decoding explicit runs hit load spikes 17–24 and the draft diagnostic did
  not record load; SER had only 2 runs per setting and its output quality was
  not evaluated.
- `-cmoe` was adopted in production on 2026-12-18 after validation with four
  basic OpenCode sessions (Italian answer, read+write, websearch, webfetch)
  and a 3617-token API prompt, measured under shared load ~2–5. It has not
  been stress-tested on long multi-turn sessions near the 28k context limit;
  its startup is slow (~90–160 s) and the first request after startup pays
  ~60–82 s of cold page-in. The CPU-only `ik` server remains available as
  fallback (`LLM_ENGINE=cpu`).
- Clean baseline (2026-12-20): production was stopped and the same flags run
  in a temporary container on a quiet window (pre-run load 0.44, no model
  container active); desktop apps and other containers were still running and
  load rose to 1.35–3.03 during startup/benchmark. It contributes one cold
  first main request, four warm runs and one 3617-token prompt (not
  counterbalanced cycles), documenting the cold first-request cost (66.67 s)
  rather than a fully dedicated-machine record.
- Clean A/B validation (2026-12-29): pre-run load 0.76, no model container,
  GPU idle and swap ~0; desktop/OpenCode processes remained active. Five
  alternating cycles with two runs each (cold run excluded) produced warm-run
  load medians 1.53 for `-cmoe` and 3.93 for CPU-only; during warm CPU runs
  load was 3.21–7.33, partly because the `ik` server itself uses CPU threads.
  Cycle 4's `-cmoe` warm decode (10.58 t/s) is the only clear outlier (paired
  delta +0.43 t/s vs +1.34–+1.45 t/s in the other four cycles). Raw logs and
  summary are archived under `results/raw/ab-clean-20261229/`.

## Data without raw logs

These numbers are quoted from the original project but have no JSON log
archived in this repo; they should be considered **historical/qualitative**
until repeated with the harness:

- earlier GPU offload comparison 7.3 vs 7.7 t/s;
- speeds for Q2_K (~15.6 t/s), Q3_K_M (~9.0 t/s, prefill 32.5 vs 23.2 s for
  1.4k tokens), early IQ3_M ~9 t/s;
- functional quality tests (boxes, IBAN, LRU, time, tool calling);
- swap measurement (16 → 6–7 GiB) and startup time (~10 s): operational
  measurements, not repeated benchmarks.

## Provenance bookkeeping

Every CSV row is matched mechanically to exactly one archived raw-log
measurement (or a `START_FAIL` marker) by `bench/raw_logs.py`, including the
logged context fields. Three historical logs (production warm check,
3617-token production check and the speculative diagnostic excerpt) recorded
memory/VRAM totals outside the log; those fields are declared with explicit
reasons in `results/raw/provenance-exceptions.json`, and `vram_mib=0` is
accepted for CPU-only rows. Declared supplements are kept visible rather than
silently merged. The historical/qualitative numbers listed above remain outside
the CSV because they have no raw log. The archived 2026-12-29 A/B summary is
also verified against its 10 raw launcher logs by `validate_repo.py`; it stays
outside the CSV provenance mapping because it is a separate paired-cycle
artifact, not a row-level benchmark table.

## Hardware limits

- 30 GiB visible RAM on 32 GB: a ~15 GB model plus KV cache and other
  workloads do not fit comfortably.
- 4 GB GPU: the CUDA context alone takes ~417 MiB; the maximum usable offload
  is ~10 layers, 12 go OOM.
- CPU capped at 70% (~3.3 GHz) to contain temperatures (~90–95 °C at 100% with
  throttling); `max_perf_pct` is configurable and must be recorded in every
  reproduction.
- Swap is zram (compressed RAM), not disk: swap numbers are not comparable
  with SSD swap.

## Reproducibility

- The model is not redistributed: use the same GGUF and SHA256.
- The Qwen3-0.6B draft model used in the speculative test is not included
  either; it was `Qwen3-0.6B-Q8_0.gguf` from
  <https://huggingface.co/Qwen/Qwen3-0.6B-GGUF> (610 MiB, SHA256
  `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`) and was
  removed after the test.
- Pin the Docker image digest and `ik_llama.cpp` build `3fb19c5`; different
  versions may change CPU kernels.
- `bench/bench30.py` uses `cache_prompt: false` and a 64-token request; do not
  use streaming or different prompts if comparing against these CSVs.
- Launchers verify the model SHA256, refuse to run while the production
  `ai-coder` container is active (`BENCH_ALLOW_PROD=1` overrides with a
  warning), require a unique container name and free port, check available RAM
  and GPU VRAM, and remove their labeled container on exit; see
  [`methodology.md`](methodology.md).
- `bench/bench_ab.py` (counterbalanced AB/BA cycles, cold run excluded) now has
  an archived live validation in `results/raw/ab-clean-20261229/` (5 cycles ×
  2 runs; summary recomputed from raw logs by `make check`).
  `bench/agent_eval.py` (API and OpenCode functional smoke tests) is covered by
  unit tests and separate live smoke validation; its live outputs are not
  archived in this revision. The CSV published numbers remain the earlier
  2026-12-17/18/20 windows.
- For a definitive publication, rerun the main sweeps on a quiet machine with
  at least 3–5 repetitions per configuration, use the A/B harness for the
  production comparison, and report median + spread; treat the 2026-12-29 run
  as a cleaner shared-host validation, not a dedicated-machine record.
