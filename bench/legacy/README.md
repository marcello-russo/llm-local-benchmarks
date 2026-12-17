# Archived sweep scripts

These are the original scripts used on 2026-12-17 for the CPU sweeps
(threads, ubatch, flags, spin settings, A/B tests). They are kept for exact
provenance of the raw logs. They expect the temporary working directory
`/tmp/opencode` and a helper `./benchrun.sh`; in this repository that helper is
replaced by [`../bench_ik_cpu.sh`](../bench_ik_cpu.sh) (same default flags).

For new runs, prefer `bench_ik_cpu.sh` and record the output under
`results/raw/`.
