English | [Italiano](../it/methodology.md)

# Methodology

## Goal

Compare inference configurations for a single 30B model on laptop hardware
(30 GiB RAM, 4 GB GPU), measuring prefill and decode through the
OpenAI-compatible `llama-server` API and choosing the most stable configuration
within memory and temperature constraints.

## Client (`bench/bench30.py`)

- Endpoint: `POST /v1/completions`.
- Prompt: `("Il gatto dorme sul divano. " * 100) + "\nRipeti la parola ciao esattamente 64 volte."`
  → **917 prompt tokens**.
- Generation: **64 tokens**, `temperature: 0`, `ignore_eos: true`,
  `cache_prompt: false`.
- Warmup: small `prompt: "ciao"`, `max_tokens: 1` request before the measured
  run; GPU tests record both runs (cold and warm) separately.
- Metrics from server `usage`/`timings`: `prompt_n`, `pp_tps`
  (`prompt_per_second`), `predicted_n`, `tg_tps` (`predicted_per_second`), plus
  client `wall` time.
- Output: one JSON line.

## Test protocol

1. **One server at a time**: production `llm-coder` was stopped before GPU
   tests; temporary container `ai-bench` on `127.0.0.1:18081`, removed after
   each test.
2. **Same base flags** across compared configurations:
   `-c 32768 -ctk q8_0 -ctv q8_0 -t 6 --parallel 1 --jinja`.
3. **CPU sweeps (`ik_llama.cpp`)**:
   - legacy baseline without `-ub 1024`/`-cram 2048` in the first runs;
   - `-ub 1024` and `-cram 2048` adopted in the final configuration;
   - counterbalanced A/B comparisons (order reversed between cycles) for
     threads, flags and spin settings.
4. **GPU tests**: standard CUDA build, `--gpus all`, same context/KV/thread/
   ubatch parameters, varying only `-ngl 0/4/8/10/12`. The first run after
   loading is "cold" (model pagination from disk); the second is "warm". The
   main comparison uses warm runs.
5. **Collection**: `loadavg`, container RAM (`docker stats`), VRAM/utilisation/
   temperature (`nvidia-smi`), server errors.

## Why absolute numbers vary

The machine was not dedicated: other processes ran during test windows (load
average typically 6–16, in one case up to 88). Logs record the load; values
should be read mainly as **relative comparisons** between configurations
measured in the same window. For a clean reproduction: stop external load, let
the model stay in page cache, run several counterbalanced cycles, and report
median and spread.

## Not covered by these benchmarks

- Answer quality: separate functional tests (see `docs/en/results.md`), not an
  accuracy benchmark on a dataset.
- OpenCode agent end-to-end latency (includes system prompt, tool calls and
  network for `websearch`).
- Tests with a different model or a GPU with ≥16 GB VRAM.
