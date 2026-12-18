[English](../en/results.md) | Italiano

# Risultati

Tutti i valori sono in token/s. `pp` = prefill/prompt processing, `tg` =
generazione/decode. I dati completi sono in `results/benchmarks.csv`; i log
grezzi in `results/raw/`.

## 1. Configurazione scelta

```text
ik_llama.cpp, CPU-only:
-ngl 0 -c 32768 -ctk q8_0 -ctv q8_0 -t 6 --parallel 1 --jinja
-rtr -ub 1024 -cram 2048
```

- Prefill ~50–65 t/s (dipende dal carico esterno)
- Decode ~6–10 t/s, finestra stabile ~8–10 t/s su macchina tranquilla
- RAM container ~14,3 GiB; swap zram scesa da ~16 a ~6–7 GiB con `-cram 2048`
- Contesto 32 768 token, costo API 0

## 2. Thread CPU (`results/raw/2026-12-17-threads.log`)

Due round con `-t 6/8/10/12`.

| Config | Round 1 pp/tg | Round 2 pp/tg | Nota |
|---|---|---|---|
| `-t 6` | 59,96 / 6,38 | 50,94 / 5,94 | scelto: 6 core fisici |
| `-t 8` | 55,28 / 5,77 | 55,02 / 5,87 | nessun guadagno |
| `-t 10` | 56,66 / 5,69 | 55,75 / 5,99 | nessun guadagno |
| `-t 12` | 53,18 / 5,65 | 37,13 / 0,43 | round 2 con load 39,6 e throttling; outlier |

## 3. Flag e opzioni CPU

Mediane per configurazione (`results/benchmarks.csv`); ogni sweep ha 2–3
cicli controbilanciati salvo dove indicato.

| Sweep | Config | n | pp mediano | tg mediano | Esito |
|---|---|---:|---:|---:|---|
| flags1 | base | 2 | 55,16 | 7,01 | — |
| flags1 | `-muge` | 2 | 51,86 | 6,79 | scartato |
| flags1 | base | 2 | 64,38 | 8,89 | — |
| flags1 | `-thp` | 2 | 56,12 | 8,38 | scartato |
| flags1 | base | 2 | 69,00 | 9,08 | — |
| flags1 | `OMP_WAIT_POLICY=ACTIVE` | 2 | 72,62 | 10,01 | più veloce in inferenza ma ~500% CPU a vuoto: scartato |
| flags1 | `-fa off` | 0 | — | — | incompatibile con KV `q8_0`: START_FAIL |
| flags2 | base | 2 | 56,62 | 8,77 | — |
| flags2 | `-ub 1024` | 2 | 68,75 | 8,59 | prefill in aumento, decode stabile |
| flags2 | `-cr 0-5` (pin) | 2 | 58,02 | 9,03 | non adottato |
| flags2 | `GOMP_SPINCOUNT=1000000` | 2 | 69,47 | 9,84 | non confermato nello sweep successivo |
| flags2 | `GOMP_SPINCOUNT=10000000` | 2 | 60,43 | 8,97 | non adottato |
| flags2 | `OMP_WAIT_POLICY=ACTIVE GOMP_SPINCOUNT=0` | 2 | 62,97 | 7,52 | CPU a vuoto, scartato |
| flags3 | base | 3 | 56,90 | 8,00 | — |
| flags3 | `GOMP_SPINCOUNT=1000000` | 3 | 56,05 | 8,05 | nessun guadagno |
| flags3 | `-ub 1024` | 3 | 60,17 | 8,52 | adottato |
| flags3 | `spin1m + ub1024` | 3 | 60,81 | 7,93 | nessun vantaggio extra |

Sintesi su `-ub 1024`: combinando flags2 e flags3 il prefill medio passa da
circa 57 a 64–65 t/s (+12–14%), il decode resta sostanzialmente invariato
(~8,5 vs ~8,0–8,8 t/s), la RAM non cambia. Il test A/B dedicato con `-tb 12`
(`ab-tb12ub1024`: base 8,00 vs 6,53 t/s) ha confermato che aumentare il batch
oltre `-ub 1024` peggiora; lo sweep `t8` in alta carga (`load 14–19`) non è
conclusivo e non ha portato a usare 8 thread.

## 4. Offload GPU (`results/raw/2026-12-17-gpu-*.log`)

Stessa finestra temporale, stesso modello/contesto/KV, build CUDA standard.
La tabella mostra le due run (run 1 fredda, run 2 calda), VRAM al caricamento
e carico di sistema esterno (load average 7–16 durante la finestra).

| Config | VRAM | Run 1 pp/tg | Run 2 pp/tg | Esito |
|---|---:|---|---|---|
| CUDA `-ngl 0` | 417 MiB | 11,09 / 2,55 | 97,21 / 4,29 | baseline build CUDA |
| CUDA `-ngl 0` ripetuto | 417 MiB | 8,37 / 3,29 | 122,77 / 5,26 | baseline build CUDA |
| CUDA `-ngl 4` | 1 535 MiB | 11,38 / 2,72 | 83,47 / 2,05 | peggiore |
| CUDA `-ngl 8` | 2 699 MiB | 9,45 / 1,47 | 86,48 / 2,11 | peggiore |
| CUDA `-ngl 10` | 3 283 MiB | 10,42 / 1,00 | 90,79 / 6,00 | max VRAM utilizzabile; non meglio |
| CUDA `-ngl 10` ripetuto | 3 283 MiB | 11,90 / 3,14 | 89,87 / 5,38 | non meglio |
| CUDA `-ngl 12` | 4 096 MiB | — | — | **OOM**: `cudaMalloc failed`, buffer 344 392 448 byte |
| `ik` CPU-only produzione (`-ub 1024 -cram 2048`) | 0 | — | 51,35 / **6,28** | baseline di produzione, stesso periodo |

Osservazioni:

- Il prefill della build CUDA standard (ngl 0) è più alto di `ik` in queste
  run, ma il decode è più basso; il confronto tra build diverse non è pulito in
  una macchina rumorosa.
- **Dentro la stessa build CUDA**, l'offload massimo (`-ngl 10`) non batte il
  `-ngl 0`: ~5,4–6,0 vs ~4,3–5,3 t/s (sovrapposti) e sotto `ik` CPU-only
  (6,28 t/s in questo periodo; 7–10 t/s in condizioni più tranquille).
- Oltre 10 layer non ci stanno: `-ngl 12` fallisce in allocazione.
- Nota storica: una prova precedente (non presente con log grezzo) dava 7,3
  t/s con offload vs 7,7 t/s CPU-only; il test del 17/12 la conferma.

## 5. Qualità e scelte di quantizzazione

Test funzionali/qualitativi (non loggati come benchmark JSON; riportati dal
progetto originale, da rifare con harness dedicato per una misura pubblica):

| Test | IQ3_M |
|---|---|
| scatole A/B/C (36 biglie) | ✓ |
| regex IBAN | ✓ |
| LRU cache O(1) | ✓ |
| orario 14:35 + 2h47 | 17:22 ✓ |
| tool call diretto | ✓ |
| OpenCode read + write | ✓ |
| OpenCode websearch | ✓ (~45 s) |

Confronti tra quantizzazioni:

- **Q2_K**: ~15,6 t/s ma sbagliava l'LRU cache O(1) (lista O(n) invece di
  lista doppiamente collegata): scartato per perdita di qualità.
- **Q3_K_M**: stessa velocità di generazione (~9,0 t/s), prefill peggiore
  (~32,5 s vs ~23,2 s per 1,4k token): scartato.
- **IQ3_M**: compromesso scelto (12,6 GB, ~9 t/s nelle prove iniziali).
- **Q4**: ~15 GB, non sta comodamente nei 30 GiB con altri workload.
- **Qwen4-35B-A3B**: pesi troppo grandi, PLE letti da SSD, decode più lento:
  scartato.

## 6. Grafico

![Decode e VRAM per configurazione GPU](../../results/gpu-offload.svg)
