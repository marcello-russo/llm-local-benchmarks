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

1. **One server at a time and launcher preflight**: production `llm-coder` is
   stopped before GPU tests; the temporary container listens on
   `127.0.0.1:18081` and is removed after each test. Before starting,
   `bench/lib_safety.sh` verifies the model SHA256 against the expected digest
   (`MODEL_SHA256` override), refuses to run while production `ai-coder` is
   active (`BENCH_ALLOW_PROD=1` overrides with a warning), requires a free
   unique container name (`BENCH_CONTAINER`, default `ai-bench-$$`) and port,
   and checks at least 16 GiB available RAM (`BENCH_MIN_AVAIL_GB`) and, for
   GPU runs, 3000 MiB free VRAM (`BENCH_MIN_VRAM_MIB`). `BENCH_SKIP_VERIFY=1`
   and `BENCH_SKIP_RESOURCE_CHECK=1` are explicit diagnostic escape hatches;
   containers are labeled `opencode.benchmark=1` and removed by an `EXIT`
   trap.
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

## Counterbalanced A/B harness (`bench/bench_ab.py`)

`bench/bench_ab.py` runs the production CUDA `-ngl 99 -cmoe` configuration
against the CPU-only `ik` fallback with alternating order between cycles
(`cmoe,cpu` on odd cycles, `cpu,cmoe` on even cycles). It requires at least two
cycles and at least two runs per launcher invocation; run 1 is the cold run and
is excluded from warm statistics, while runs 2+ are pooled per configuration.
For each cycle it reports the paired warm median deltas (`cmoe − cpu`) for
decode and prefill plus the decode ratio. Each invocation starts one temporary
container, is stopped before the next starts, and goes through the shared
preflight checks above. Raw launcher output, stderr logs and self-contained
`*-summary.json` / `*-summary.md` artifacts are written under `--log-dir`
(default `results/raw`); `raw_logs` paths inside the summary JSON are relative
to that log directory. `--dry-run` prints the schedule without starting
anything. A live clean validation run from 2026-12-29 is archived under
`results/raw/ab-clean-20261229/` (5 cycles × 2 runs: 10 raw launcher logs plus
JSON/Markdown summary; see [`results.md`](results.md)). `validate_repo.py`
recomputes the summary from those raw logs and checks both committed summary
files. A/B results are not part of the current CSV (see
[`limitations.md`](limitations.md)).

## Automated functional evaluation (`bench/agent_eval.py`)

`bench/agent_eval.py` provides repeatable smoke tests against a running local
server and OpenCode installation. The default `api` suite calls
`/v1/chat/completions` with:

- `plain`: Italian answer to “Rispondi esattamente con la parola OK.”;
- `tool`: native function calling must return `finish_reason: tool_calls` with
  a valid `write` call requesting `eval_ok.txt` containing `OK`;
- `multi`: two-turn recall of the code `LUNA-742`;
- `long`: a needle-in-a-haystack prompt targeting 24,000 tokens by default
  (filler text with the code `ALBA-9317` near the middle); the answer must
  contain the code and the response `usage.prompt_tokens` must be at least
  half the target.

The optional `opencode` suite uses headless `opencode run --format json` in an
isolated temporary directory: `plain` checks the OK answer, `file` checks that
`eval_ok.txt` is written with `OK`, and the optional `failed_fetch` case
(network-dependent) checks that a 404 fetch ends in a clear final answer with
no retry loop. Every case records elapsed seconds and diagnostic details, the
process exits non-zero if any case fails, and `--output` writes the same JSON
report. The harness never edits repository files and is intentionally excluded
from `make check` because it requires a live model server or OpenCode binary.

## Why absolute numbers vary

The machine was not dedicated: other processes ran during test windows (load
average typically 6–16, in one case up to 88; 2026-12-18 windows mostly ~3–8,
with 17–24 during the speculative explicit runs; the 2026-12-20 clean window
started at load 0.44 and rose to 1.35–3.03 during container startup and the
benchmark). The 2026-12-29 A/B started at pre-run load 0.76 with no model
container, though desktop/OpenCode processes remained active; warm-run load
was 1.50–1.66 for `-cmoe` and 3.21–7.33 for CPU-only (partly the `ik` server's
own threads). Logs record the load; values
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
- Systematic answer accuracy or archived live outputs of
  `bench/agent_eval.py`: the counterbalanced A/B harness now has an archived
  live validation (2026-12-29), while agent-evaluation logic is covered by
  unit tests and separate smoke checks; the CSV measurements in this revision
  remain the earlier 2026-12-17/18/20 windows.

## Automated validation

The repository is checked by `make check` (and by GitHub Actions on every push
and pull request):

- `bench/validate_repo.py` verifies the CSV schema, numeric ranges, complete or
  blank timing groups, raw-log references, local Markdown links, EN/IT
  documentation parity and scans every versioned text file (docs, scripts,
  configs, data and SVG) for personal paths or credential patterns. It also
  calls `bench/raw_logs.py` to match every CSV row to exactly one logged
  measurement or `START_FAIL` marker, checking logged context fields and
  requiring explicit documented reasons in
  `results/raw/provenance-exceptions.json` for historical supplements. It
  also recomputes the archived 2026-12-29 A/B summary from its raw logs and
  checks the committed JSON/Markdown match.
- `python3 -m unittest discover -s tests -v` runs unit tests for the benchmark
  client, provenance parser, A/B scheduling/summaries, agent evaluation (fake
  HTTP server and fake OpenCode CLI), validators and deterministic SVG/summary
  generation.
- `ruff check bench tests` lints the Python code and `shellcheck -x` lints all
  shell scripts.
- `python3 bench/plot_gpu_svg.py --check` and
  `python3 bench/plot_experiments_svg.py --check` verify all committed SVG
  charts; `python3 bench/summarize.py --format markdown --check` verifies
  `results/summary.md`; `python3 -m compileall -q bench tests` checks syntax.

CI pins action versions to commit SHAs, uses read-only permissions, cancels
superseded runs and enforces a timeout; Dependabot tracks weekly GitHub Actions
and pip updates.

The raw sweeps and legacy scripts are kept unchanged under `bench/legacy/` and
`results/raw/`; validation failures are fixed in the curated data, docs or
scripts rather than by silently rewriting the historical measurements.
