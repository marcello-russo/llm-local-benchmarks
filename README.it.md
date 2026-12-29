[English](README.md) | Italiano

[![CI](https://github.com/marcello-russo/llm-local-benchmarks/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/marcello-russo/llm-local-benchmarks/actions/workflows/ci.yml)

# LLM locale 30B su CPU+GPU: benchmark e configurazione riproducibile

Questo repository raccoglie i benchmark, i log grezzi e gli script usati per
dimensionare e ottimizzare un modello LLM locale da 30B (MoE) su un laptop con
30 GiB di RAM e una GPU da 4 GB, senza API cloud.

**Risultato principale:** il modello di produzione gira con **offload
MoE-aware** (`-ngl 99 -cmoe`: esperti in CPU, attenzione/KV su GPU) sulla
build CUDA standard: ~2,7 GiB di VRAM, prefill ~128–135 vs ~60–74 t/s e decode
a caldo ~9–11,5 vs ~8,4–10,1 t/s rispetto a `ik_llama.cpp` CPU-only sul
laptop condiviso; un A/B pulito controbilanciato del 29/12/2026 ha misurato
131,98/11,53 vs 74,35/10,14 t/s (mediane prefill/decode, cinque run calde
ciascuno). Dopo la validazione con sessioni OpenCode reali (risposta in
italiano, tool read/write, websearch, webfetch, nessun loop) è stato
**adottato in produzione il 18/12/2026**; la configurazione CPU-only `ik`
resta il fallback (`LLM_ENGINE=cpu`). L'offload standard a layer
(`-ngl 4/8/10/12`) non porta benefici / va in OOM; `-ser` e lo speculative
decoding su CPU non hanno dato guadagni affidabili; l'offload parziale degli
esperti (`-ncmoe 44/43`) va in OOM e `-ncmoe 46` è più lento.

## Setup in breve

| Voce | Valore |
|---|---|
| Modello | `Huihui-Qwen3-30B-A3B-Instruct-2507-abliterated.i1-IQ3_M.gguf` (Qwen3-30B-A3B, MoE ~3B attivi, IQ3_M imatrix) |
| Dimensione pesi | 12,6 GB (`sha256 490dd4f563fd052179025c5aad16229831263b2f2c0fbbe815361905403b4f7a`) |
| Contesto | 32 768 token, KV cache `q8_0` (~1,7 GB) |
| Macchina | Dell Precision 5540, Intel i7-9850H (6 core / 12 thread), 30 GiB RAM visibili, Pop!_OS 24.04 |
| GPU | NVIDIA Quadro T2000 Mobile / Max-Q, 4 GB VRAM |
| Runtime produzione | build CUDA di `llama.cpp`, `-ngl 99 -cmoe` (MoE-aware), container Docker; `ik_llama.cpp` `3fb19c5` CPU-only come fallback (`LLM_ENGINE=cpu`) |
| Throughput tipico | prefill ~128–135 token/s, decode a caldo ~9–11 token/s; prima richiesta dopo l'avvio più lenta (paginazione pesi) |
| RAM container | ~1,2–7 GiB a regime (`-cmoe`); ~14,3 GiB nel fallback CPU-only |
| Costo API | 0 |

## Cosa contiene il repo

- `docs/it/` e `docs/en/` — hardware, metodologia, risultati dettagliati,
  limiti, dizionario dati e integrazione agente OpenCode (italiano e inglese).
- `results/benchmarks.csv` — dati parsati (120 righe) con carico, RAM, VRAM,
  prefill, decode e note.
- `results/raw/` — log originali del 17/12/2026, 18/12/2026 e 20/12/2026,
  inclusi i log del server CUDA e le run di validazione in produzione, più i
  log e il riassunto dell'A/B pulito `ab-clean-20261229/`.
- `results/gpu-offload.csv`, `results/gpu-offload.svg` (grafico inglese) e
  `results/gpu-offload.it.svg` (grafico italiano) — dataset e grafici generati
  sul confronto GPU.
- `results/summary.md`, `results/experiments.svg` e
  `results/experiments.it.svg` — riassunto generato della dispersione per
  gruppo e grafici di panoramica bilingui.
- `results/raw/provenance-exceptions.json` — motivazioni esplicite per i campi
  storici di contesto registrati fuori dal log grezzo.
- `bench/` — client, lanciatori CPU/GPU con preflight di sicurezza, verificatore
  di provenienza dei log grezzi, harness A/B controbilanciato, valutazione
  funzionale dell'agente, fingerprint, generatori di riassunto/grafici e
  validatore del repository; script originali degli sweep in `bench/legacy/`.
- `configs/` — flag del server di produzione e prompt agente OpenCode.
- `tests/`, `Makefile`, `.github/workflows/ci.yml`, `.github/dependabot.yml` —
  controlli automatici di dati/documentazione/script, CI e aggiornamenti
  dipendenze.
- Licenza: MIT per il codice, CC-BY-4.0 per documentazione e dati.

## Risultati chiave

| Decisione | Evidenza |
|---|---|
| **CPU-only (`-ngl 0`)** | Baseline 18/12 nella stessa finestra con `ik`: mediana 8,45 t/s (5 run, 7,22–9,12) e 6,28 t/s il 17/12. Ora fallback CPU (`LLM_ENGINE=cpu`); la produzione usa `-cmoe`. |
| **Offload standard a layer (`-ngl 4/8/10/12`)** | Con la GPU: `-ngl 10` usa 3,3 GiB di VRAM e fa ~5,4–6,0 t/s (run calde 17/12) contro CUDA `-ngl 0` ~4,3–5,3/5,77; `-ngl 12` va in OOM (`cudaMalloc failed`). |
| **Offload MoE-aware (`-ngl 99 -cmoe`)** | **Adottato in produzione il 18/12/2026** dopo validazione OpenCode. ~2.731–2.789 MiB VRAM; decode a caldo 9,03–11,46 t/s, prefill ~130–133 t/s; run calde della baseline pulita del 20/12 10,84–11,45 t/s, prompt 3617 token 131,98 t/s (10,05 t/s decode), prima richiesta principale fredda 66,67 s; RAM container ~1,2–7 GiB. `-ncmoe 46` più lento (8,28/7,90); `-ncmoe 44/43` OOM; `--load-mode none` ~13,1 GiB di RAM senza guadagno chiaro. |
| **Validazione A/B pulita (29/12/2026)** | 5 cicli alternati, 5 run calde per configurazione: CUDA `-cmoe` 131,98/11,53 t/s vs `ik` CPU-only 74,35/10,14 t/s (mediane prefill/decode); delta decode appaiato mediano +1,39 t/s (1,14×). Log raw e riassunto: `results/raw/ab-clean-20261229/`. |
| **`-ser` riduzione esperti** | 18/12 `ik` CPU-only: configurazioni `6,0.5` / `6,0.8` / `6,1` / `4,1` / `8,1` / `2,1` con mediane 7,68–9,68 t/s contro baseline 8,45, non monotone e sovrapposte → nessun guadagno affidabile; qualità non valutata. |
| **Speculative decoding** | Draft Qwen3-0.6B-Q8 (`--spec-type draft:n_max=4`): accettazione 100% (49/49) sul benchmark ripetitivo e comunque 7,13 t/s contro baseline ~8,4–9,0 nella stessa finestra; costo draft in CPU 5,5 s. Run esplicite sotto picco di load 17–24 non confrontabili; non adottato. |
| **6 thread fisici (`-t 6`)** | Thread 8/10/12 non migliorano e a 12 thread aumentano temperatura/contesa; `-t 6` resta la scelta stabile. |
| **`-ub 1024`** | Prefill più veloce (~57 → ~64 t/s combinando gli sweep) a parità di RAM; decode sostanzialmente invariato. |
| **`-cram 2048`** | Evita di saturare la swap con la cache prompt (swap scesa da ~16 a ~6–7 GiB nel test operativo). |
| **`-rtr`** | Repack CPU dei tensori di `ik_llama.cpp`; corretto solo in CPU-only. |

Dettagli, eccezioni e outlier in [`docs/it/results.md`](docs/it/results.md)
([English version](docs/en/results.md)).

## Riprodurre i test

Requisiti: Docker, Python 3, il binario server `ik` (per i test CPU) oppure
`nvidia-container-toolkit` (per i test GPU). Il modello non è nel repo.

```sh
# 1) Salva il fingerprint della macchina
bench/fingerprint.sh > results/fingerprint.txt

# 2) Baseline CPU con ik (porta temporanea 18081)
BENCH_LOG_DIR="$PWD/results/raw" bench/bench_ik_cpu.sh ik-cpu \
  -ub 1024 -cram 2048 | tee results/raw/ik-cpu.log

# 3) Build CUDA con offload parziale sulla GPU
BENCH_LOG_DIR="$PWD/results/raw" bench/bench_cuda_gpu.sh cuda-ngl0 -ngl 0 \
  | tee results/raw/cuda-ngl0.log
BENCH_LOG_DIR="$PWD/results/raw" bench/bench_cuda_gpu.sh cuda-ngl8 -ngl 8 \
  | tee results/raw/cuda-ngl8.log

# 3b) Offload MoE-aware di produzione (esperti in CPU, attenzione/KV su GPU)
BENCH_LOG_DIR="$PWD/results/raw" BENCH_RUNS=3 \
  bench/bench_cuda_gpu.sh cuda-cmoe -ngl 99 -cmoe -ub 1024 -cram 2048 \
  | tee results/raw/cuda-cmoe.log

# 4) Riassunto dei CSV e rigenerazione degli artefatti deterministici
python3 bench/summarize.py
python3 bench/summarize.py --format markdown --output results/summary.md
python3 bench/plot_gpu_svg.py
python3 bench/plot_experiments_svg.py

# 5) Pianifica o esegui un A/B controbilanciato (produzione ferma)
python3 bench/bench_ab.py --dry-run
python3 bench/bench_ab.py --cycles 5 --runs 2 --log-dir /tmp/ab-clean --prefix ab-clean

# 6) Controlli funzionali su server locale attivo / OpenCode
python3 bench/agent_eval.py --suite api --base http://127.0.0.1:8081
python3 bench/agent_eval.py --suite opencode --cases plain,file
```

Variabili supportate da lanciatori e fingerprint: `AI_ROOT`, `MODEL_FILE`,
`IK_DIR`, `LLM_IMAGE`, `BENCH_PORT`, `BENCH_LOG_DIR`, `BENCH_RUNS`,
`BENCH_BASE_FLAGS`, `BENCH_CONTAINER`, `BENCH_ENV`, `PROD_CONTAINER`. Prima di
avviare un container, `bench/lib_safety.sh` verifica lo SHA256 del modello
(`MODEL_SHA256` sovrascrive il digest atteso), rifiuta di partire se il
container di produzione `ai-coder` è attivo (`BENCH_ALLOW_PROD=1` lo consente
con un avviso), richiede nome container e porta liberi e controlla la RAM
disponibile (`BENCH_MIN_AVAIL_GB`, default 16 GiB) e la VRAM libera per le run
GPU (`BENCH_MIN_VRAM_MIB`, default 3000 MiB). `BENCH_SKIP_VERIFY=1`,
`BENCH_SKIP_RESOURCE_CHECK=1` e `BENCH_ALLOW_PROD=1` stampano un avviso e sono
pensati solo per diagnostica controllata. I log e i CSV presenti qui sono
quelli misurati il 17/12/2026, 18/12/2026 e 20/12/2026; la validazione A/B
pulita del 29/12/2026 è archiviata separatamente in
`results/raw/ab-clean-20261229/` (10 log grezzi dei lanciatori e riassunto
generato, senza modificare `results/benchmarks.csv`). L'harness di valutazione
agente è incluso e coperto da unit test; i suoi output live non sono archiviati
in questa revisione (vedi [`docs/it/limitations.md`](docs/it/limitations.md)).

## Validazione e controlli di qualità

```sh
make check
```

`make check` esegue gli stessi controlli di GitHub Actions:

- `bench/validate_repo.py` valida schemi CSV e campi numerici, link Markdown
  locali, parità documentazione EN/IT e cerca percorsi personali o pattern di
  credenziali in ogni file di testo versionato (docs, script, configurazioni,
  dati e SVG); esegue anche la verifica di provenienza riga per riga di
  `bench/raw_logs.py` (117 misure e 3 avvii falliti rispetto ai log grezzi
  referenziati, con integrazioni di contesto solo se dichiarate in
  `results/raw/provenance-exceptions.json`) e ricalcola il riassunto A/B
  archiviato dai relativi log grezzi, verificando che JSON/Markdown versionati
  coincidano;
- `python3 -m unittest discover -s tests -v` testa client benchmark, parser di
  provenienza, ordinamento/riassunti A/B, valutazione agente (server HTTP e CLI
  OpenCode finti), validatori e generazione deterministica di grafici e
  riassunto;
- `shellcheck -x` analizza tutti gli script shell;
- `python3 bench/plot_gpu_svg.py --check` e
  `python3 bench/plot_experiments_svg.py --check` verificano tutti i grafici
  SVG versionati;
- `python3 bench/summarize.py --format markdown --check` verifica
  `results/summary.md` e `python3 -m compileall -q bench tests` controlla la
  sintassi Python.

GitHub Actions esegue lo stesso `make check` con action fissate a SHA di
commit, permessi in sola lettura, cancellazione delle run concorrenti e
timeout; Dependabot propone aggiornamenti settimanali delle GitHub Actions.

Campi dei dataset, convenzioni dei log grezzi e lacune note sono in
[`docs/it/data-dictionary.md`](docs/it/data-dictionary.md)
([English version](docs/en/data-dictionary.md)); i limiti di provenienza
restano in [`docs/it/limitations.md`](docs/it/limitations.md).

## Contesto e caveat

- I numeri vengono da un **laptop condiviso con altri processi** (load average
  spesso 6–16 durante i test; finestre GPU/SER del 18/12 per lo più ~3–8,
  run speculative esplicite colpite da picchi 17–24): i valori assoluti sono
  più bassi di una macchina silenziosa e vanno letti come confronto tra
  configurazioni nella stessa finestra, non come record assoluto.
- L'A/B pulito del 29/12/2026 è partito senza container del modello, con GPU
  inattiva e load pre-run 0,76, ma restavano attivi programmi desktop/OpenCode;
  il load mediano delle run calde è stato 1,53 per `-cmoe` e 3,93 per CPU-only
  (il server `ik` usa esso stesso thread CPU). È una validazione più pulita su
  host condiviso, non un record su macchina dedicata.
- La CPU era limitata al 70% (`intel_pstate/max_perf_pct = 70`, ~3,3 GHz) per
  evitare throttling termico (~90–95 °C al 100%).
- I pesi del modello non sono inclusi (12,6 GB): usare lo stesso file e
  verificare lo SHA256. I risultati valgono per questo file e questa
  quantizzazione; il modello è una variante *abliterated* di
  Qwen3-30B-A3B-Instruct-2507 e i termini del modello originale e della
  quantizzazione vanno verificati prima di ridistribuirli.
- Il passaggio in produzione a `-cmoe` è stato validato con quattro sessioni
  OpenCode di base (risposta in italiano, read/write, websearch, webfetch) e
  un prompt API da 3617 token, su macchina condivisa con load ~2–5; non è
  stato stressato su sessioni multi-turno lunghe vicino al limite di 28k
  input. L'avvio richiede ~90–160 s e la prima richiesta dopo l'avvio è più
  lenta (~60–80 s di paginazione a freddo), poi resta in cache nel container.
  `-ser` e lo speculative decoding sono stati testati e non adottati. Il draft
  Qwen3-0.6B non è incluso nel repo (URL Hugging Face e SHA256 in
  [`docs/it/results.md`](docs/it/results.md)).
- Alcuni test storici citati nelle note (Q2_K/Q3_K_M, vecchio test GPU 7,3 vs
  7,7 t/s) non hanno log grezzo nel repo: sono marcati come qualitativi/storici
  in [`docs/it/limitations.md`](docs/it/limitations.md)
  ([English version](docs/en/limitations.md)).

## Fonti

- `ik_llama.cpp`: <https://github.com/ikawrakow/ik_llama.cpp>
- `llama.cpp`: <https://github.com/ggml-org/llama.cpp>
- Modello: `Huihui-Qwen3-30B-A3B-Instruct-2507-abliterated` (GGUF IQ3_M imatrix)

## Licenza

Codice e script: MIT ([`LICENSE`](LICENSE)). Documentazione, log e dati:
CC-BY-4.0 ([`LICENSE-DATA`](LICENSE-DATA)).
