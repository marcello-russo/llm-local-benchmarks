[English](README.md) | Italiano

[![CI](https://github.com/marcello-russo/llm-local-benchmarks/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/marcello-russo/llm-local-benchmarks/actions/workflows/ci.yml)

# LLM locale 30B su CPU+GPU: benchmark e configurazione riproducibile

Questo repository raccoglie benchmark, log grezzi e script usati per
dimensionare e ottimizzare un modello LLM locale da 30B (MoE) su un laptop con
30 GiB di RAM e una GPU da 4 GB, senza API cloud.

**Risultato principale:** l'**offload MoE-aware** (`-ngl 99 -cmoe`: esperti in
CPU, attenzione/KV su GPU) è la configurazione di produzione: ~2,7 GiB di VRAM,
prefill a caldo ~128–135 vs ~60–74 t/s e decode ~9–11,5 vs ~8,4–10,1 t/s
rispetto a `ik_llama.cpp` CPU-only. Un A/B pulito controbilanciato del
29/12/2026 ha misurato 131,98/11,53 vs 74,35/10,14 t/s (mediane prefill/decode,
cinque run calde ciascuno). Validato con sessioni OpenCode reali (italiano,
tool, web) e adottato il 18/12/2026; `ik` resta il fallback CPU
(`LLM_ENGINE=cpu`). Offload standard a layer, `-ser` e speculative decoding non
hanno dato guadagni affidabili; l'offload parziale degli esperti (`-ncmoe`) è
stato più lento o è andato in OOM. Numeri completi e caveat:
[`docs/it/results.md`](docs/it/results.md).

## Setup in breve

| Voce | Valore |
|---|---|
| Modello | `Huihui-Qwen3-30B-A3B-Instruct-2507-abliterated.i1-IQ3_M.gguf` (Qwen3-30B-A3B, MoE ~3B attivi, IQ3_M imatrix) |
| Dimensione pesi | 12,6 GB (`sha256 490dd4f563fd052179025c5aad16229831263b2f2c0fbbe815361905403b4f7a`) |
| Contesto | 32 768 token, KV cache `q8_0` (~1,7 GB) |
| Macchina | Dell Precision 5540, Intel i7-9850H (6 core / 12 thread), 30 GiB RAM visibili, Pop!_OS 24.04 |
| GPU | NVIDIA Quadro T2000 Mobile / Max-Q, 4 GB VRAM |
| Runtime produzione | build CUDA di `llama.cpp`, `-ngl 99 -cmoe` (MoE-aware), container Docker; `ik_llama.cpp` `3fb19c5` CPU-only come fallback (`LLM_ENGINE=cpu`) |
| RAM container | ~1,2–7 GiB a regime (`-cmoe`); ~14,3 GiB nel fallback CPU-only |

## Risultati chiave

| Decisione | Evidenza |
|---|---|
| **Offload MoE-aware (`-ngl 99 -cmoe`)** | Produzione dal 18/12/2026. ~2,7 GiB VRAM; decode a caldo ~9,0–11,6 t/s, prefill ~130–133 t/s; RAM container ~1,2–7 GiB; baseline pulita del 20/12 10,84–11,45 t/s a caldo. |
| **Validazione A/B pulita (29/12/2026)** | 5 cicli alternati, 5 run calde per configurazione: CUDA `-cmoe` 131,98/11,53 t/s vs `ik` CPU-only 74,35/10,14 t/s (mediane prefill/decode); delta decode appaiato mediano +1,39 t/s (1,14×). Log raw e riassunto: `results/raw/ab-clean-20261229/`. |
| **Fallback CPU (`ik` CPU-only)** | Mediana 8,45 t/s nella stessa finestra del 18/12 (5 run, 7,22–9,12); RAM container ~14,3 GiB; `LLM_ENGINE=cpu`. |
| **Flag scelti** | `-c 32768 -ctk q8_0 -ctv q8_0 -t 6 --parallel 1 --jinja -ub 1024 -cram 2048`; `-t 6` evita contesa termica, `-ub 1024` migliora il prefill, `-cram 2048` contiene la swap. |
| **Alternative scartate** | Offload standard a layer (`-ngl 4/8/10/12`), offload parziale degli esperti (`-ncmoe 43/44/46`), `-ser` e speculative decoding su CPU: nessun guadagno affidabile, più lenti o OOM. Dettagli: [`docs/it/results.md`](docs/it/results.md). |

## Cosa contiene il repo

- `docs/it/`, `docs/en/` — hardware, metodologia, risultati dettagliati,
  limiti, dizionario dati e integrazione agente OpenCode.
- `results/` — `benchmarks.csv` (120 righe), `gpu-offload.csv`, log grezzi in
  `raw/` (17–20/12/2026 più l'A/B del 29/12/2026 in `raw/ab-clean-20261229/`),
  eccezioni di provenienza, riassunto generato e grafici SVG deterministici.
- `bench/` — client benchmark, lanciatori con preflight di sicurezza,
  verificatore di provenienza, harness A/B controbilanciato, valutazione
  funzionale agente, generatori di grafici/riassunto, validatore del repository
  e script legacy degli sweep.
- `configs/` — flag del server di produzione e prompt agente OpenCode.
- `tests/`, `Makefile`, `.github/` — controlli automatici, CI e Dependabot.
- Codice: MIT ([`LICENSE`](LICENSE)); documentazione, log e dati: CC-BY-4.0
  ([`LICENSE-DATA`](LICENSE-DATA)).

## Riprodurre i test

Requisiti: Docker, Python 3, il binario server `ik` (test CPU) oppure
`nvidia-container-toolkit` (test GPU). Il modello non è nel repo.

```sh
# 1) Fingerprint macchina e lanciatori benchmark (porta temporanea 18081)
bench/fingerprint.sh > results/fingerprint.txt
BENCH_LOG_DIR="$PWD/results/raw" bench/bench_ik_cpu.sh ik-cpu -ub 1024 -cram 2048 \
  | tee results/raw/ik-cpu.log
BENCH_LOG_DIR="$PWD/results/raw" bench/bench_cuda_gpu.sh cuda-cmoe -ngl 99 -cmoe -ub 1024 -cram 2048 \
  | tee results/raw/cuda-cmoe.log

# 2) Rigenera riassunto e grafici; pianifica A/B o esegui controlli funzionali
python3 bench/summarize.py --format markdown --output results/summary.md
python3 bench/plot_gpu_svg.py
python3 bench/plot_experiments_svg.py
python3 bench/bench_ab.py --dry-run
python3 bench/bench_ab.py --cycles 5 --runs 2 --log-dir /tmp/ab-clean --prefix ab-clean
python3 bench/agent_eval.py --suite api --base http://127.0.0.1:8081
python3 bench/agent_eval.py --suite opencode --cases plain,file
```

I lanciatori verificano lo SHA256 del modello, rifiutano di partire se la
produzione `ai-coder` è attiva, richiedono container/porta univoci e
controllano RAM/VRAM disponibili; override di ambiente e scorciatoie
diagnostiche sono documentati in
[`docs/it/methodology.md`](docs/it/methodology.md). I dati CSV storici sono del
17–20/12/2026; l'A/B pulito del 29/12/2026 è archiviato separatamente in
`results/raw/ab-clean-20261229/` senza modificare `results/benchmarks.csv`.
Gli output live di agent-eval non sono archiviati in questa revisione.

## Validazione e controlli di qualità

```sh
make check
```

`make check` esegue gli stessi controlli di GitHub Actions:

- `bench/validate_repo.py` valida schemi CSV e campi numerici, parità
  documentazione EN/IT, link Markdown locali e cerca percorsi personali o
  credenziali nei file versionati; verifica la provenienza riga per riga del
  CSV con `bench/raw_logs.py` su 57 log grezzi (117 misure + 3 avvii falliti,
  solo eccezioni esplicite) e ricalcola il riassunto A/B archiviato dai log
  grezzi.
- La suite di unit test, `ruff`, `shellcheck`, i controlli deterministici di
  SVG/riassunto e `compileall` verificano script e artefatti generati.

Il tooling Python di lint è fissato in [`requirements-dev.txt`](requirements-dev.txt). La CI fissa gli
SHA delle action, usa permessi in sola lettura, annulla le run superate e
applica un timeout; Dependabot propone aggiornamenti settimanali di Actions e
pip. Campi dei dataset e convenzioni dei log grezzi sono in
[`docs/it/data-dictionary.md`](docs/it/data-dictionary.md).

## Caveat

- Il **laptop è condiviso con altri processi**: i numeri vanno letti come
  confronti relativi nella stessa finestra, non come record su macchina
  dedicata. L'A/B del 29/12/2026 è partito con load 0,76 e nessun container del
  modello, ma con desktop e OpenCode attivi; il load mediano delle run calde è
  stato 1,53 (`cmoe`) e 3,93 (CPU-only, incluso l'uso CPU del server `ik`).
- La validazione in produzione ha coperto quattro sessioni OpenCode di base e
  un prompt API da 3617 token, non sessioni multi-turno lunghe vicino a 28k.
  L'avvio richiede ~90–160 s e la prima richiesta aggiunge ~60–82 s di
  paginazione a freddo.
- La CPU era limitata al 70% (`intel_pstate/max_perf_pct = 70`, ~3,3 GHz) per
  evitare throttling termico (~90–95 °C al 100%).
- I pesi del modello non sono inclusi (12,6 GB): usare lo stesso file e
  verificare lo SHA256. Il modello è una variante *abliterated* di
  Qwen3-30B-A3B-Instruct-2507; verificare i termini del modello originale e
  della quantizzazione prima di ridistribuirli. I numeri storici/qualitativi
  senza log grezzi sono elencati in
  [`docs/it/limitations.md`](docs/it/limitations.md).

## Fonti

- `ik_llama.cpp`: <https://github.com/ikawrakow/ik_llama.cpp>
- `llama.cpp`: <https://github.com/ggml-org/llama.cpp>
- Modello: `Huihui-Qwen3-30B-A3B-Instruct-2507-abliterated` (GGUF IQ3_M imatrix)

## Licenza

Codice e script: MIT ([`LICENSE`](LICENSE)). Documentazione, log e dati:
CC-BY-4.0 ([`LICENSE-DATA`](LICENSE-DATA)).
