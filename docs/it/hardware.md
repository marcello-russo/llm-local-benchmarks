[English](../en/hardware.md) | Italiano

# Hardware e software

Fingerprint rilevato il **17/12/2026** sulla macchina dei benchmark.

## Macchina

| Componente | Dettaglio |
|---|---|
| Modello | Dell Inc. Precision 5540 |
| OS | Pop!_OS 24.04 LTS |
| Kernel | Linux 7.2.15-76070215-generic x86_64 |
| CPU | Intel Core i7-9850H @ 2.60 GHz, 6 core fisici / 12 thread, max 4,6 GHz |
| CPU policy | governor `powersave`, `intel_pstate/max_perf_pct = 70`, `energy_performance_preference = balance_performance`, profilo `balanced`; sotto carico ~3,3 GHz |
| RAM | 32 486 436 kB visibili (~30 GiB); swap zram ~15 GiB |
| GPU | Intel UHD Graphics 630 (integrata) + NVIDIA Quadro T2000 Mobile / Max-Q (TU117GLM), 4 GB VRAM, driver 595.104.02, CUDA 13.2 |
| Storage | NVMe Toshiba XG6, 476,9 GiB (~512 GB di classe): root ext4 391 GiB su partizione da 397,7 GiB; partizione NTFS da 78,1 GiB non toccata |
| Docker | 29.10.2, build 57d3ebd |

## Modello

| Voce | Valore |
|---|---|
| File | `Huihui-Qwen3-30B-A3B-Instruct-2507-abliterated.i1-IQ3_M.gguf` |
| Dimensione | 12,6 GB (13G su disco) |
| Architettura | Qwen3-30B-A3B (MoE, ~3B parametri attivi/token) |
| Quantizzazione | IQ3_M imatrix |
| SHA256 | `490dd4f563fd052179025c5aad16229831263b2f2c0fbbe815361905403b4f7a` |
| Contesto | 32 768 token |
| KV cache | `q8_0` (chiave e valore), ~1,7 GB a 32k |

## Runtime e container

| Voce | Valore |
|---|---|
| Server produzione | build CUDA di `llama.cpp` dall'immagine fissata, `/app/llama-server`, `-ngl 99 -cmoe`; fallback `ik_llama.cpp` CPU-only build `3fb19c5` (`LLM_ENGINE=cpu`) |
| Immagine container | `ghcr.io/ggml-org/llama.cpp:full-cuda@sha256:ddaf345ef68261a997532b344ba4dd06c4705c90d2afd4c19d3946a10a4e4461` |
| Uso dell'immagine | la produzione esegue `/app/llama-server` dell'immagine con `--gpus all`; il fallback CPU esegue `/ik/llama-server` montato da host |
| Test GPU | `/app/llama-server` della stessa immagine, con `docker run --gpus all` |
| Porta produzione | `127.0.0.1:8081` (solo localhost) |
| Porta benchmark | `127.0.0.1:18081` temporanea, container `ai-bench` rimosso a fine test |

## Flag di produzione (`configs/llm-server-coder.sh`)

```text
-ngl 99           offload di attenzione/KV su GPU; esperti restano in CPU (-cmoe)
-cmoe             offload MoE-aware (esperti in CPU)
-c 32768          contesto
-ctk q8_0         KV K quantizzata
-ctv q8_0         KV V quantizzata
-t 6              sei thread fisici
--parallel 1      un solo slot
--jinja           chat template per tool calling
-ub 1024          ubatch da 1024 token
-cram 2048        cache prompt massima 2 GiB
```

Fallback (`LLM_ENGINE=cpu`): `ik_llama.cpp` CPU-only con `-ngl 0`, stessi flag
di contesto/KV/thread/ubatch/prompt-cache e `-rtr` (repack CPU dei tensori).

## Nota sulla GPU

La Quadro T2000 espone 4096 MiB totali. A modello scarico `nvidia-smi` indica
~1 MiB usati; il contesto CUDA di `llama-server` ne occupa ~417 MiB. Con
`-ngl 10` la VRAM sale a ~3,3 GiB e con `-ngl 12` l'allocazione di un buffer
CUDA di 344 392 448 byte fallisce con `cudaMalloc failed: out of memory`. La
produzione `-ngl 99 -cmoe` usa ~2,7–2,8 GiB di VRAM (attenzione/KV su GPU,
esperti in CPU).
