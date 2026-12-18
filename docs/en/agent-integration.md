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

These are qualitative tests, not repeated benchmarks; session logs are not
included to avoid exposing work content.
