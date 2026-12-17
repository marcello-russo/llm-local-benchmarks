# LLM locale 30B su CPU: benchmark e configurazione riproducibile

Questo repository raccoglie i benchmark, i log grezzi e gli script usati per
dimensionare e ottimizzare un modello LLM locale da 30B (MoE) su un laptop con
30 GiB di RAM e una GPU da 4 GB, senza API cloud.

**Risultato principale:** il modello gira bene ed è più veloce in **CPU-only**
con `ik_llama.cpp`; l'offload parziale sulla GPU da 4 GB non porta benefici e
oltre 10 layer non entra in VRAM.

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

## Cosa mostra il repo

- `docs/hardware.md` — fingerprint completo di CPU, RAM, GPU, OS, driver, versioni.
- `docs/methodology.md` — prompt di benchmark, metriche, protocollo, rumore.
- `docs/results.md` — tabelle dei benchmark: thread, flag, ubatch, GPU offload, qualità.
- `docs/limitations.md` — limiti, outlier, dati storici senza log grezzo.
- `docs/agent-integration.md` — integrazione OpenCode, tool calling e misure anti-loop.
- `results/benchmarks.csv` — dati parsati (73 righe) con carico, RAM, VRAM, metriche.
- `results/raw/` — log originali del 17/12/2026, inclusi i log del server.
- `bench/` — client, lanciatori CPU/GPU, fingerprint e riassunto.
- `configs/` — configurazione produzione del server e prompt agente.

## Risultati chiave

| Decisione | Evidenza |
|---|---|
| **CPU-only (`-ngl 0`)** | Con la GPU: `-ngl 10` usa 3,3 GiB di VRAM e fa ~5,4–6,0 t/s (run calde) contro 6,28 t/s del server `ik` CPU-only nello stesso periodo; `-ngl 12` va in OOM (`cudaMalloc failed`). |
| **6 thread fisici (`-t 6`)** | Thread 8/10/12 non migliorano e a 12 thread aumentano temperatura/contesa; `-t 6` resta la scelta stabile. |
| **`-ub 1024`** | Prefill più veloce (~57 → ~64 t/s combinando gli sweep) a parità di RAM; decode sostanzialmente invariato. |
| **`-cram 2048`** | Evita di saturare la swap con la cache prompt (swap scesa da ~16 a ~6–7 GiB nel test operativo). |
| **`-rtr`** | Repack CPU dei tensori di `ik_llama.cpp`; corretto solo in CPU-only. |

Dettagli, eccezioni e outlier in [`docs/results.md`](docs/results.md).

## Riprodurre i test

Requisiti: Docker, Python 3, il bootstrap/server `ik` (per i test CPU) oppure
`nvidia-container-toolkit` (per i test GPU). Il modello non è nel repo.

```sh
# 1) Salva il fingerprint della macchina
bench/fingerprint.sh > results/fingerprint.txt

# 2) Baseline CPU con ik (porta temporanea 18081)
BENCH_LOG_DIR="$PWD/results/raw" bench/bench_ik_cpu.sh ik-cpu \
  -ub 1024 -cram 2048 | tee results/raw/ik-cpu.log

# 3) Test GPU CUDA build con offload parziale
BENCH_LOG_DIR="$PWD/results/raw" bench/bench_cuda_gpu.sh cuda-ngl0 -ngl 0 \
  | tee results/raw/cuda-ngl0.log
BENCH_LOG_DIR="$PWD/results/raw" bench/bench_cuda_gpu.sh cuda-ngl8 -ngl 8 \
  | tee results/raw/cuda-ngl8.log

# 4) Riassunto dei CSV
python3 bench/summarize.py
```

Variabili supportate da lanciatori e fingerprint: `AI_ROOT`, `MODEL_FILE`,
`IK_DIR`, `LLM_IMAGE`, `BENCH_PORT`, `BENCH_LOG_DIR`, `BENCH_RUNS`,
`BENCH_BASE_FLAGS`. I log e i CSV presenti qui sono quelli misurati il
17/12/2026.

## Contesto e caveat

- I numeri vengono da un **laptop condiviso con altri processi** (load average
  spesso 6–16 durante i test): i valori assoluti sono più bassi di una macchina
  silenziosa e vanno letti come confronto tra configurazioni nella stessa
  finestra, non come record assoluto.
- La CPU era limitata al 70% (`intel_pstate/max_perf_pct = 70`, ~3,3 GHz) per
  evitare throttling termico (~90–95 °C al 100%).
- I pesi del modello non sono inclusi (12,6 GB): usare lo stesso file e
  verificare lo SHA256. Il modello è una variante *abliterated*; per un uso
  pubblico del portfolio si può nominare come Qwen3-30B-A3B-Instruct-2507 IQ3_M.
- Alcuni test storici citati nelle note (Q2_K/Q3_K_M, vecchio test GPU 7,3 vs
  7,7 t/s) non hanno log grezzo nel repo: sono marcati come qualitativi/storici
  in [`docs/limitations.md`](docs/limitations.md).

## Fonti

- `ik_llama.cpp`: <https://github.com/ikawrakow/ik_llama.cpp>
- `llama.cpp`: <https://github.com/ggml-org/llama.cpp>
- Modello: `Huihui-Qwen3-30B-A3B-Instruct-2507-abliterated` (GGUF IQ3_M imatrix)

## Licenza

Codice e script: MIT ([`LICENSE`](LICENSE)). Documentazione, log e dati:
CC-BY-4.0 ([`LICENSE-DATA`](LICENSE-DATA)).
