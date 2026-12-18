English | [Italiano](../it/hardware.md)

# Hardware and software

Fingerprint collected on **2026-12-17** on the benchmark machine.

## Machine

| Component | Detail |
|---|---|
| Model | Dell Inc. Precision 5540 |
| OS | Pop!_OS 24.04 LTS |
| Kernel | Linux 7.2.15-76070215-generic x86_64 |
| CPU | Intel Core i7-9850H @ 2.60 GHz, 6 physical cores / 12 threads, max 4.6 GHz |
| CPU policy | `powersave` governor, `intel_pstate/max_perf_pct = 70`, `energy_performance_preference = balance_performance`, `balanced` profile; ~3.3 GHz under load |
| RAM | 32,486,436 kB visible (~30 GiB); ~15 GiB zram swap |
| GPU | Intel UHD Graphics 630 (integrated) + NVIDIA Quadro T2000 Mobile / Max-Q (TU117GLM), 4 GB VRAM, driver 595.104.02, CUDA 13.2 |
| Storage | NVMe Toshiba XG6 |
| Docker | 29.10.2, build 57d3ebd |

## Model

| Item | Value |
|---|---|
| File | `Huihui-Qwen3-30B-A3B-Instruct-2507-abliterated.i1-IQ3_M.gguf` |
| Size | 12.6 GB (13G on disk) |
| Architecture | Qwen3-30B-A3B (MoE, ~3B active parameters/token) |
| Quantization | IQ3_M imatrix |
| SHA256 | `490dd4f563fd052179025c5aad16229831263b2f2c0fbbe815361905403b4f7a` |
| Context | 32,768 tokens |
| KV cache | `q8_0` (keys and values), ~1.7 GB at 32k |

## Runtime and containers

| Item | Value |
|---|---|
| Production server | `ik_llama.cpp` CPU-only, build `3fb19c5` (`version: 1 (3fb19c5)`, built with Debian GCC 12.2) |
| Container image | `ghcr.io/ggml-org/llama.cpp:full-cuda@sha256:ddaf345ef68261a997532b344ba4dd06c4705c90d2afd4c19d3946a10a4e4461` |
| Image usage | container runtime only; production executes the host-mounted `/ik/llama-server` |
| GPU tests | `/app/llama-server` from the same image with `docker run --gpus all` |
| Production port | `127.0.0.1:8081` (localhost only) |
| Benchmark port | `127.0.0.1:18081`, temporary container `ai-bench` removed after each test |

## Production flags (`configs/llm-server-coder.sh`)

```text
-ngl 0            no layers on GPU
-c 32768          context
-ctk q8_0         quantized K cache
-ctv q8_0         quantized V cache
-t 6              six physical threads
--parallel 1      one slot
--jinja           chat template for tool calling
-rtr              CPU tensor repack (CPU-only setups only)
-ub 1024          ubatch of 1024 tokens
-cram 2048        prompt cache capped at 2 GiB
```

## GPU note

The Quadro T2000 has 4096 MiB total. With no model loaded `nvidia-smi` reports
~1 MiB used; the `llama-server` CUDA context takes ~417 MiB. With `-ngl 10`
VRAM rises to ~3.3 GiB, and with `-ngl 12` allocating a 344,392,448-byte CUDA
buffer fails with `cudaMalloc failed: out of memory`.
