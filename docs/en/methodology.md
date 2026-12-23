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
   ubatch parameters.
   - 2026-12-17: varying only `-ngl 0/4/8/10/12`. The first run after loading
     is "cold" (model pagination from disk); the second is "warm". The main
     comparison uses warm runs.
   - 2026-12-18: **MoE-aware offload** with `-ngl 99 -cmoe` (experts on CPU,
     attention/KV on GPU), `-ncmoe 46/44/43` (expert layers on GPU),
     `--load-mode none`, and CUDA `-ngl 0` as same-build reference. Cold and
     warm runs recorded separately (`BENCH_RUNS=3`).
5. **CPU experiments (2026-12-18, `ik_llama.cpp`)**:
   - production flags as baseline, 5 runs interleaved;
   - `-ser` sweep with argument pairs `6,0.5`, `6,0.8`, `6,1`, `4,1`, `8,1`,
     `2,1` (2 runs each; `-ser` alone consumed `--host` and failed);
   - speculative decoding with draft `Qwen3-0.6B-Q8_0.gguf` from
     `https://huggingface.co/Qwen/Qwen3-0.6B-GGUF` (610 MiB, SHA256
     `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`):
     `-md` alone did not activate in ik build `3fb19c5`; required
     `--spec-type draft:n_max=4`; one direct-server diagnostic plus two
     explicit runs under a load spike.
6. **Production validation (2026-12-18)**: after the sweeps, `llm-coder` was
   switched to CUDA `-ngl 99 -cmoe -ub 1024 -cram 2048` (pinned image digest)
   and exercised through OpenCode (Italian answer, read+write tool call,
   websearch, webfetch) plus a 3617-token completion prompt; warm benchmark
   runs (`BENCH_RUNS=3`) and container RAM/VRAM from the systemd container.
   CPU-only `ik` retained as explicit fallback (`LLM_ENGINE=cpu`).
7. **Clean production baseline (2026-12-20)**: `llm-coder` was stopped and the
   same production flags were launched in a temporary container on
   `127.0.0.1:18081` during a quiet window (pre-run load 0.44, no model
   container active; desktop apps and other containers remained). One cold
   main request, four warm repetitions of `bench30.py` and a 3617-token
   completion prompt were recorded with load, container RAM, VRAM and
   temperature; production was restarted afterwards (`/health` HTTP 200).
8. **Collection**: `loadavg` (now printed per run by the launchers), container
   RAM (`docker stats`), VRAM/utilisation/temperature (`nvidia-smi`), server
   errors, and request timings from the server response.

## Why absolute numbers vary

The machine was not dedicated: other processes ran during test windows (load
average typically 6–16, in one case up to 88; 2026-12-18 windows mostly ~3–8,
with 17–24 during the speculative explicit runs; the 2026-12-20 clean window
started at load 0.44 and rose to 1.35–3.03 during container startup and the
benchmark). Logs record the load; values
should be read mainly as **relative comparisons** between configurations
measured in the same window. For a clean reproduction: stop external load, let
the model stay in page cache, run several counterbalanced cycles, and report
median and spread.

## Not covered by these benchmarks

- Answer quality: separate functional tests (see `docs/en/results.md`), not an
  accuracy benchmark on a dataset.
- Systematic OpenCode agent end-to-end latency (includes system prompt, tool
  calls and network for `websearch`); the 2026-12-18 validation recorded only
  single-session times for four basic interactions.
- Tests with a different model or a GPU with ≥16 GB VRAM.

## Automated validation

The repository is checked by `make check` (and by GitHub Actions on every push
and pull request):

- `bench/validate_repo.py` verifies the CSV schema, numeric ranges, complete or
  blank timing groups, raw-log references, local Markdown links, EN/IT
  documentation parity and scans public docs/configs for private paths or
  credentials.
- `python3 -m unittest discover -s tests -v` runs unit tests for the benchmark
  client, the validator and deterministic SVG generation.
- `shellcheck -x` lints all shell scripts.
- `python3 bench/plot_gpu_svg.py --check` verifies that both committed SVG
  charts match `results/gpu-offload.csv`.

The raw sweeps and legacy scripts are kept unchanged under `bench/legacy/` and
`results/raw/`; validation failures are fixed in the curated data, docs or
scripts rather than by silently rewriting the historical measurements.
