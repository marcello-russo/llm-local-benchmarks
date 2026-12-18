[English](README.md) | Italiano

# LLM locale 30B su CPU: benchmark e configurazione riproducibile

Questo repository raccoglie i benchmark, i log grezzi e gli script usati per
dimensionare e ottimizzare un modello LLM locale da 30B (MoE) su un laptop con
30 GiB di RAM e una GPU da 4 GB, senza API cloud.

**Risultato principale:** il modello gira bene in **CPU-only** con
`ik_llama.cpp`, che resta la configurazione di produzione. L'offload standard
a layer (`-ngl`) sulla GPU da 4 GB non porta benefici e oltre 10 layer non
entrano in VRAM. Un test del 18/12/2026 sull'**offload MoE-aware**
(`-ngl 99 -cmoe`, esperti in CPU, attenzione/KV su GPU) ha usato ~2,7 GiB di
VRAM e migliorato prefill (~128–135 vs ~60–67 t/s) e decode a caldo
(~9,4–10,5 vs ~8,4–8,7 t/s) sul laptop condiviso. È un candidato promettente,
**non ancora adottato in produzione**. `-ser` e lo speculative decoding su CPU
non hanno dato guadagni affidabili; l'offload parziale degli esperti
(`-ncmoe 44/43`) va in OOM e `-ncmoe 46` è più lento.

## Setup in breve

| Voce | Valore |
|---|---|
| Modello | `Huihui-Qwen3-30B-A3B-Instruct-2507-abliterated.i1-IQ3_M.gguf` (Qwen3-30B-A3B, MoE ~3B attivi, IQ3_M imatrix) |
| Dimensione pesi | 12,6 GB (`sha256 490dd4f563fd052179025c5aad16229831263b2f2c0fbbe815361905403b4f7a`) |
| Contesto | 32 768 token, KV cache `q8_0` (~1,7 GB) |
| Macchina | Dell Precision 5540, Intel i7-9850H (6 core / 12 thread), 30 GiB RAM visibili, Pop!_OS 24.04 |
| GPU | NVIDIA Quadro T2000 Mobile / Max-Q, 4 GB VRAM |
| Runtime produzione | `ik_llama.cpp` build `3fb19c5`, CPU-only, container Docker |
| Throughput tipico | prefill ~50–65 token/s, decode ~6–10 token/s (finestra stabile ~8–10) |
| RAM container | ~14,3 GiB (picco 14,29 GiB nei log) |
| Costo API | 0 |

## Cosa contiene il repo

- `docs/it/` e `docs/en/` — hardware, metodologia, risultati dettagliati,
  limiti e integrazione agente OpenCode (italiano e inglese).
- `results/benchmarks.csv` — dati parsati (110 righe) con carico, RAM, VRAM,
  prefill, decode e note.
- `results/raw/` — log originali del 17/12/2026 e del 18/12/2026, inclusi i log
  del server CUDA.
- `results/gpu-offload.csv` e `results/gpu-offload.svg` — dati e grafico sul
  confronto GPU (offload standard a layer e offload MoE-aware).
- `bench/` — client, lanciatori CPU/GPU, fingerprint e riassunto; script
  originali degli sweep in `bench/legacy/`.
- `configs/` — flag del server di produzione e prompt agente OpenCode.
- Licenza: MIT per il codice, CC-BY-4.0 per documentazione e dati.

## Risultati chiave

| Decisione | Evidenza |
|---|---|
| **CPU-only (`-ngl 0`)** | Server `ik` di produzione: nuova baseline 18/12 nella stessa finestra, mediana 8,45 t/s (5 run, 7,22–9,12) e 6,28 t/s il 17/12. Resta la configurazione di produzione. |
| **Offload standard a layer (`-ngl 4/8/10/12`)** | Con la GPU: `-ngl 10` usa 3,3 GiB di VRAM e fa ~5,4–6,0 t/s (run calde 17/12) contro CUDA `-ngl 0` ~4,3–5,3/5,77; `-ngl 12` va in OOM (`cudaMalloc failed`). |
| **Offload MoE-aware (`-ngl 99 -cmoe`)** | 18/12: ~2.731 MiB VRAM; decode a caldo 9,03/7,62 e ripetizione 9,84/10,50; prefill ~128–135 t/s contro `ik` ~60–67. `-ncmoe 46` (2 layer esperti su GPU) più lento (8,28/7,90); `-ncmoe 44/43` OOM; `--load-mode none` ~13,1 GiB di RAM senza guadagno chiaro. Solo candidato, **non adottato**. |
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

# 3b) Candidato offload MoE-aware (esperti in CPU, attenzione/KV su GPU)
BENCH_LOG_DIR="$PWD/results/raw" BENCH_RUNS=3 \
  bench/bench_cuda_gpu.sh cuda-cmoe -ngl 99 -cmoe \
  | tee results/raw/cuda-cmoe.log

# 4) Riassunto dei CSV
python3 bench/summarize.py
```

Variabili supportate da lanciatori e fingerprint: `AI_ROOT`, `MODEL_FILE`,
`IK_DIR`, `LLM_IMAGE`, `BENCH_PORT`, `BENCH_LOG_DIR`, `BENCH_RUNS`,
`BENCH_BASE_FLAGS`. I log e i CSV presenti qui sono quelli misurati il
17/12/2026 e il 18/12/2026.

## Contesto e caveat

- I numeri vengono da un **laptop condiviso con altri processi** (load average
  spesso 6–16 durante i test; finestre GPU/SER del 18/12 per lo più ~3–8,
  run speculative esplicite colpite da picchi 17–24): i valori assoluti sono
  più bassi di una macchina silenziosa e vanno letti come confronto tra
  configurazioni nella stessa finestra, non come record assoluto.
- La CPU era limitata al 70% (`intel_pstate/max_perf_pct = 70`, ~3,3 GHz) per
  evitare throttling termico (~90–95 °C al 100%).
- I pesi del modello non sono inclusi (12,6 GB): usare lo stesso file e
  verificare lo SHA256. Il modello è una variante *abliterated*; per un uso
  pubblico del portfolio si può nominare come Qwen3-30B-A3B-Instruct-2507 IQ3_M.
- Il risultato dell'offload MoE-aware è promettente ma misurato con carico
  condiviso e **non** è stato promosso al servizio di produzione; `-ser` e lo
  speculative decoding sono stati testati e non adottati. Il draft Qwen3-0.6B
  non è incluso nel repo (URL Hugging Face e SHA256 in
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
