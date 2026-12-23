English | [Italiano](../it/agent-integration.md)

# Agent integration (OpenCode)

The local model is used as an OpenCode agent through the local provider
`local/qwen3-30b-abl` and agent `locale-30b` (see `configs/locale-30b.md`).

## Relevant configuration

- Permissions: `read`, `edit`, `shell`, `webfetch`, `websearch`; no MCP
  servers (avoids a system prompt inflated by remote tools).
- Context limits: `context 32768`, `input 28672`, `output 2048`.
- Web: keyless search with free providers and failover on error/quota.
- Compaction and titles handled by the same local model.

## Observed issue: tool-calling loops

On 2026-12-17 two sessions entered `webfetch`/tool-call loops:

- 26+ repeated fetches of a page logo;
- 57+ empty `webfetch` calls after a 27 KB `websearch`.

Contributing causes: oversized tool output, sampling unsuitable for the model,
no step limit, overly generic web instructions.

## Mitigations applied

| Area | Change |
|---|---|
| Qwen sampling | `temperature 0.7`, `top_p 0.8`, `top_k 20`, `min_p 0`, `presence_penalty 1.0` |
| Step limit | `steps: 6` in the agent |
| Agent prompt | max 2 tool calls per response, max 1 web call per turn, no sitemap/binary fetching, no retry on empty/failed fetches, final answer after max 3 tool steps |
| Output | `limit.output` 2048 tokens |
| Tool output | `tool_output` max 20,000 bytes / 400 lines |
| Server | `-cram 2048` to cap prompt cache at 2 GiB |

## Verification

- End-to-end test in a clean session: prompt “Rispondi esattamente con la
  parola OK” → `OK` in ~45 s, 0 tool calls.
- `/slots` confirmed the applied sampling parameters.
- Functional tests: read+write, shell, websearch (~45 s) and direct tool call
  worked; for long web analyses a cloud model or splitting the task into
  smaller steps is still recommended.
- Revalidation on 2026-12-18 after the production switch to `-ngl 99 -cmoe`:
  Italian answer, read+write (14.69 s), websearch (105.39 s), webfetch
  (31.24 s), no loops; see [`results.md`](results.md) section 4d.

### Revalidation on 2026-12-22

Targeted local OpenCode sessions plus a direct `/v1/chat/completions`
tool-call request were run against the production `-ngl 99 -cmoe` server. A
first shell prompt (`date +%Y`) was answered directly without invoking the
tool, so the shell path was verified again with a file read via `cat`.

| Check | Result |
|---|---|
| Read + write file | output file correct; one `edit` error on the new file (empty `oldString`) self-corrected to `write`; 65 s total, 3 tool calls |
| Shell (read a test file via `cat`) | exact value returned in 26 s, 1 tool call |
| Web search | current answer with cited source in 118 s, 1 call |
| Web fetch (`example.com`) | page title returned in 25 s, 1 call |
| Failed fetch (404 URL) | one failed `webfetch`, then a clear final answer in 26 s; no retry or loop |
| Plain Italian answer | correct in 22 s, 0 tool calls |
| Direct API tool call | valid `tool_calls` JSON (`finish_reason: tool_calls`) and correct plain answer; 55 s first request, 10 s second request |

The shared laptop was under heavy load from unrelated workloads during these
checks, so the timings are indicative only, not benchmarks. The read+write
session also showed two minor prompt-following issues: the model first tried
`edit` on a new file, and its final sentence added details not present in the
file. The agent prompt was then updated to require `write` for new files,
`edit` only on existing files with a non-empty `oldString`, and faithful
reporting of tool contents. After that update, a new-file write check (`write`
to `new.txt` with `OK`) succeeded directly in 28 s with 1 tool call.

## Automated functional evaluation

`bench/agent_eval.py` turns the basic checks above into a repeatable local
smoke suite:

```sh
# API suite against a local llama-server (default cases: plain, tool, multi, long)
python3 bench/agent_eval.py --suite api --base http://127.0.0.1:8081

# Headless OpenCode suite in an isolated temporary directory
python3 bench/agent_eval.py --suite opencode --cases plain,file
# Optional network-dependent no-retry check on a failing fetch
python3 bench/agent_eval.py --suite opencode --cases failed_fetch
```

The API suite checks the Italian `OK` reply, native `tool_calls` JSON for a
`write` request (`eval_ok.txt` = `OK`), two-turn recall (`LUNA-742`), and a
24k-token needle-in-a-haystack completion (`ALBA-9317`, with returned
`prompt_tokens` checked). The OpenCode suite runs `opencode run --format json`
in a temporary working directory and checks the plain answer, file creation via
the `write` tool, and optionally that a 404 fetch ends with a clear final answer
without retries. `--output` saves JSON results; the exit code is non-zero if any
case fails. The script never modifies repository files and stays out of
`make check` because it needs a running model or OpenCode installation.

These manual and automated checks are qualitative smoke tests, not repeated
benchmarks; session logs are not included to avoid exposing work content.
