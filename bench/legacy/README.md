# Archived sweep scripts / Script degli sweep archiviati

**EN** — These are the original scripts used on 2026-12-17 for the CPU sweeps
(threads, ubatch, flags, spin settings, A/B tests). They are kept for exact
provenance of the raw logs. They expect the temporary working directory
`/tmp/opencode` and a helper `./benchrun.sh`; in this repository that helper is
replaced by [`../bench_ik_cpu.sh`](../bench_ik_cpu.sh) (same default flags).
For new runs, prefer `bench_ik_cpu.sh` and record output under `results/raw/`.

**IT** — Questi sono gli script originali usati il 17/12/2026 per gli sweep CPU
(thread, ubatch, flag, spin, test A/B). Sono conservati per la provenienza
esatta dei log grezzi. Si aspettano la directory temporanea `/tmp/opencode` e
l'helper `./benchrun.sh`; in questo repo l'helper è sostituito da
[`../bench_ik_cpu.sh`](../bench_ik_cpu.sh) (stessi flag di default). Per nuovi
test usare `bench_ik_cpu.sh` e salvare l'output in `results/raw/`.
