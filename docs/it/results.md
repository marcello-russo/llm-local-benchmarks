[English](../en/results.md) | Italiano

# Risultati

Tutti i valori sono in token/s. `pp` = prefill/prompt processing, `tg` =
generazione/decode. I dati completi sono in `results/benchmarks.csv`; i log
grezzi in `results/raw/`.

## 1. Configurazione scelta

La produzione (`llm-coder`, adottata il 18/12/2026 dopo validazione OpenCode)
usa la build CUDA standard con **offload MoE-aware**:

```text
CUDA llama.cpp, offload MoE-aware:
-ngl 99 -cmoe -c 32768 -ctk q8_0 -ctv q8_0 -t 6 --parallel 1 --jinja
-ub 1024 -cram 2048
```

- Prefill ~130–133 t/s a caldo; decode ~10,8–11,5 t/s a caldo (produzione
  18/12/2026 11,25–11,33; baseline pulita 20/12/2026 10,84–11,45); prima
  richiesta principale dopo l'avvio a freddo 66,67 s (16,69/5,38 t/s)
- ~2,7 GiB di VRAM (2.731–2.789 MiB); RAM container ~1,2–7 GiB (1,8–2,5 GiB
  nella baseline pulita; pesi paginati pigramente)
- Avvio ~94–160 s (128 s misurati il 20/12/2026); prima richiesta dopo
  l'avvio ~60–82 s, poi in cache e veloce
- Contesto 32 768 token, costo API 0

Fallback: `ik_llama.cpp` CPU-only (`LLM_ENGINE=cpu`):

```text
ik_llama.cpp, CPU-only:
-ngl 0 -c 32768 -ctk q8_0 -ctv q8_0 -t 6 --parallel 1 --jinja
-rtr -ub 1024 -cram 2048
```

- Prefill ~50–65 t/s (dipende dal carico esterno)
- Decode ~6–10 t/s, finestra stabile ~8–10 t/s su macchina tranquilla
- RAM container ~14,3 GiB; swap zram scesa da ~16 a ~6–7 GiB con `-cram 2048`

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

## 4b. Offload GPU MoE-aware (18/12/2026, `results/raw/2026-12-18-gpu-*.log`)

Stesso modello/contesto/KV/thread, build CUDA standard. L'offload MoE-aware
tiene gli esperti in CPU e mette attenzione/KV (ed eventualmente pochi layer
esperti) sulla GPU da 4 GB. Le finestre erano condivise (load circa 3–5 per
`-ngl 0` e `-cmoe`, 4,8–6,2 per `-ncmoe 46`).

| Config | RAM container | VRAM | pp/tg fredda | pp/tg calda |
|---|---:|---:|---|---|
| CUDA `-ngl 0` | 3,122 GiB | 417 MiB | 14,92 / 3,91 | 127,29 / 5,77 · 126,23 / 5,77 |
| CUDA `-ngl 99 -cmoe` | 5,231 GiB | 2.731 → 2.779 MiB | 13,33 / 4,08 | 129,10 / 9,03 · 130,03 / 7,62 |
| CUDA `-ngl 99 -cmoe` ripetuto | 1,192 GiB | 2.731 → 2.773 MiB | 16,43 / 5,09 | 128,99 / 9,84 · 128,31 / 10,50 |
| CUDA `-ngl 99 -cmoe --load-mode none` | 13,1 → 13,11 GiB | 2.755 → 2.809 MiB | 16,59 / 5,02 | 135,27 / 10,72 · 135,57 / 10,19 |
| CUDA `-ngl 99 -ncmoe 46` (2 layer esperti su GPU) | 4,054 → 4,566 GiB | 3.225 → 3.273 MiB | 13,05 / 4,41 | 127,26 / 8,28 · 126,32 / 7,90 |
| CUDA `-ngl 99 -ncmoe 44` | — | 4.096 MiB | — | **START_FAIL**: OOM in `ggml_cuda_graph_launch_chunk` / `cudaGraphInstantiate` |
| CUDA `-ngl 99 -ncmoe 43` | — | 4.096 MiB | — | **START_FAIL**: `cudaMalloc failed` allocando 292,02 MiB di compute pp buffer |
| `ik` CPU-only produzione (`-ub 1024 -cram 2048`) | 14,29 GiB | 0 | — | pp/tg calde 65,09 / 8,68, 65,22 / 8,44, 60,27 / 7,22, 61,91 / 8,45, 66,90 / 9,12 (5 run) |

Osservazioni:

- **Dentro la stessa build CUDA**, l'offload MoE-aware (`-ngl 99 -cmoe`) usa
  ~2,7 GiB di VRAM e raddoppia circa il decode rispetto a `-ngl 0` su GPU
  (caldo 7,62–10,50 vs 5,77 t/s). Il prefill è simile a CUDA `-ngl 0`
  (~126–130 t/s).
- Rispetto alla baseline CPU-only `ik` nella stessa finestra (mediana pp
  65,09, tg 8,45 t/s; intervallo 7,22–9,12 su 5 run intercalate), `-cmoe` è
  più veloce sul prefill (~128–135 vs ~60–67 t/s) e sul decode a caldo
  (~9,4–10,5 vs 8,45 t/s); la distribuzione si sovrappone ancora alla baseline
  (7,62 in una run calda). Dopo ulteriore validazione in produzione (sezione
  4d), `-cmoe` è stato **adottato in produzione il 18/12/2026**.
- `-ncmoe 46` (2 layer esperti su GPU) è più lento di `-cmoe` (caldo
  8,28/7,90 t/s) e usa più VRAM; `-ncmoe 44` e `-ncmoe 43` non partono (OOM
  CUDA).
- `--load-mode none` tiene ~13,1 GiB di RAM container (contro 5,2 GiB al load
  / 2,3 GiB a regime con `-cmoe` default, e 1,2 GiB nel ripetuto) e raggiunge
  prefill/decode più alti (~135 t/s, 10,2–10,7 t/s), ma la memoria extra non è
  recuperabile e il guadagno non basta a giustificarla; non adottato.

## 4c. `-ser` e speculative decoding (18/12/2026)

`ik_llama.cpp` CPU-only, flag di produzione più l'opzione; 2 run per setting
(`-ser` richiede un argomento, es. `-ser 6,0.5`; `-ser` da solo consumava
`--host` e falliva).

| Config | n | pp mediano | tg mediano | Esito |
|---|---:|---:|---:|---|
| `ik` baseline (stessa finestra) | 5 | 65,09 | 8,45 | riferimento |
| `-ser 6,0.5` | 2 | 55,86 | 7,68 | più lento |
| `-ser 6,0.8` | 2 | 63,34 | 8,53 | sovrapposto |
| `-ser 6,1` | 2 | 69,16 | 9,67 | più veloce in questo campione |
| `-ser 4,1` | 2 | 69,71 | 9,68 | più veloce in questo campione |
| `-ser 8,1` | 2 | 66,30 | 9,00 | sovrapposto |
| `-ser 2,1` | 2 | 65,77 | 8,62 | sovrapposto |

I risultati `-ser` sono non monotoni e si sovrappongono all'intervallo della
baseline (7,22–9,12 t/s) con sole 2 run per setting; nessun guadagno
affidabile è stabilito e la qualità dell'output non è stata valutata. Non
adottato.

Speculative decoding con `Qwen/Qwen3-0.6B-GGUF` (`Qwen3-0.6B-Q8_0.gguf`,
610 MiB, SHA256 `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`,
draft non incluso nel repo):

- `-md` da solo **non** attivava lo speculative decoding in ik build
  `3fb19c5`; serve `--spec-type draft:n_max=4`.
- Diagnostica su server diretto: wall 27,54 s, pp 49,43 t/s, tg **7,13 t/s**,
  accettazione **49/49 (100%)** su questo benchmark ripetitivo, durata draft
  5.513 ms (5,5 s) in CPU. Più lento della baseline nella stessa finestra
  (~8,4–9,0 t/s) nonostante il 100% di accettazione, perché generare il draft
  in CPU costa più di quanto faccia risparmiare.
- Run esplicite con il draft hanno subito un picco di load (load 16,67 / 18,85,
  sistema 17–24): wall 46,18 / 55,12 s, pp 34,91 / 27,92 t/s, tg 3,22 / 2,87
  t/s, RAM container 16,8 GiB; non confrontabili con la baseline. Non adottato;
  il file draft è stato poi rimosso.

## 4d. Adozione in produzione e validazione (18/12/2026)

Il 18/12/2026 il servizio di produzione `llm-coder` è stato spostato su
`-ngl 99 -cmoe -ub 1024 -cram 2048` (build CUDA standard, digest immagine
fissato) e validato con sessioni reali dell'agente OpenCode sul laptop
condiviso (load ~2–5 durante i controlli):

| Controllo | Risultato |
|---|---|
| Risposta semplice in italiano | risposta proporzionale in italiano; 39,85 s a caldo, 81,76 s per la prima richiesta dopo l'avvio (paginazione a freddo) |
| Tool call read + write | 14,69 s, file di output corretto |
| Websearch | 105,39 s, una ricerca, URL citato |
| Webfetch `https://example.com` | 31,24 s, un fetch, nessun loop |

Run di benchmark in produzione sul container systemd (calde, `BENCH_RUNS=3`,
`results/raw/2026-12-18-production-cmoe-warm.log`): load 2,15/3,43/3,45,
prefill 132,76/130,96/131,19 t/s, decode 11,33/11,29/11,25 t/s, wall
12,47/12,60/12,60 s; RAM container 1,205 GiB, VRAM 2.787 MiB.

Prompt più lungo (`results/raw/2026-12-18-production-cmoe-long870.log`): 3617
token (4× prompt del benchmark), 32 generati; con load 2,33 wall 30,33 s,
prefill 133,60 t/s, decode 9,57 t/s; RAM container 1,78 GiB, VRAM 2.789 MiB.

Baseline pulita (20/12/2026, `results/raw/2026-12-20-production-cmoe-clean.log`):
produzione fermata e stessi flag in un container temporaneo in una finestra
tranquilla (load pre-run 0,44, nessuna VRAM del modello occupata; restano
attivi altri programmi desktop e container). Avvio in 128 s. Run 1 (prima
richiesta principale, paginazione mmap a freddo): 66,67 s, prefill 16,69 t/s,
decode 5,38 t/s, load 1,35, RAM container 1,799 GiB, VRAM 2.731 MiB, 58 °C.
Run 2–5 (calde): wall 12,83/12,48/12,55/12,56 s, prefill
131,02/131,82/130,86/130,83 t/s, decode 10,84/11,45/11,40/11,39 t/s; load
1,74/2,49/2,93/3,03, RAM container 2,49 GiB, VRAM 2.761–2.775 MiB, 64–70 °C.
Il prompt da 3617 token ha dato wall 30,50 s, prefill 131,98 t/s, decode
10,05 t/s, load 2,92, RAM 2,489 GiB, VRAM 2.785 MiB, 71 °C. Il load è salito
durante avvio del container e benchmark rispetto al valore pre-run di 0,44;
la produzione è stata riavviata dopo (`/health` HTTP 200).

Note operative: l'avvio richiede ~94–160 s perché `-cmoe` della mainline usa
mmap e pagina i pesi pigramente; la prima richiesta dopo l'avvio aggiunge
~60–82 s, poi resta in cache. La configurazione CPU-only `ik_llama.cpp` resta
come fallback esplicito (`LLM_ENGINE=cpu`). La validazione copre quattro
sessioni OpenCode di base e il prompt da 3617 token; sessioni multi-turno
lunghe vicino al limite di 28k di contesto non sono state stressate.

## 4e. Validazione A/B pulita controbilanciata (29/12/2026)

La produzione è stata fermata e `bench/bench_ab.py` ha eseguito cinque cicli
alternati (`cmoe,cpu` / `cpu,cmoe`) sul laptop condiviso. Le condizioni
pre-run erano load 0,76, nessun container del modello attivo, GPU inattiva
(1 MiB) e swap ~0; restavano attivi programmi desktop e OpenCode. Ogni
invocazione ha eseguito una run fredda e una calda; la run 1 è esclusa da
tutte le mediane sotto. Tutte le 10 invocazioni dei lanciatori sono terminate
con stderr vuoto e nessun container è rimasto. Dopo le invocazioni CPU-only lo
swap zram era salito a ~2,5 GiB con il modello inattivo.

| Configurazione | Run calde | Mediana prefill (t/s) | Mediana decode (t/s) | Decode min–max (t/s) | Mediana load |
|---|---:|---:|---:|---:|---:|
| CUDA `-ngl 99 -cmoe` | 5 | 131,98 | 11,53 | 10,58–11,61 | 1,53 |
| `ik` CPU-only | 5 | 74,35 | 10,14 | 10,10–10,16 | 3,93 |

Delta decode appaiati (`cmoe − cpu`, mediana delle run calde per ciclo):
+1,34 / +1,39 / +1,45 / +0,43 / +1,45 t/s (rapporti 1,133× / 1,137× / 1,143× /
1,042× / 1,143×), mediana **+1,39 t/s** (intervallo +0,43–+1,45). I delta
prefill sono stati +57,06–+62,30 t/s. Il decode caldo `-cmoe` del ciclo 4
(10,58 t/s) è l'unico outlier evidente; il load delle run calde CPU-only era
più alto anche perché il server `ik` usa thread CPU (fino a 7,33 nel ciclo 5).

I log grezzi dei lanciatori e il riassunto generato sono in
`results/raw/ab-clean-20261229/`:
[`ab-clean-20261229-summary.md`](../../results/raw/ab-clean-20261229/ab-clean-20261229-summary.md)
e `ab-clean-20261229-summary.json`. Questi risultati A/B sono una validazione
separata e non sono aggiunti a `results/benchmarks.csv`.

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

## 6. Grafici e riassunto generato

![Decode e VRAM per configurazione GPU](../../results/gpu-offload.it.svg)

L'SVG è generato in modo deterministico da `results/gpu-offload.csv` con
`bench/plot_gpu_svg.py`; le barre sono mediane, i baffi min–max e le etichette
includono la numerosità delle run calde. La versione inglese è
`results/gpu-offload.svg`. Nota: il grafico include le run calde di test del
18/12/2026 (`cuda-cmoe-ngl99` e il ripetuto) e la serie di produzione `-cmoe`
(`cuda-cmoe-prod`, 3 run calde), insieme ai risultati dell'offload standard
del 17/12/2026; le righe `-ncmoe` e `--load-mode none` sono visibili in
`results/gpu-offload.csv`.

`results/summary.md` è una tabella generata di mediane, min–max, quartili
Q1–Q3 del decode e conteggi per ogni gruppo in `results/benchmarks.csv`
(`bench/summarize.py`). `results/experiments.svg` e `results/experiments.it.svg`
(generati da `bench/plot_experiments_svg.py`) mostrano mediane prefill e decode
con baffi min–max e conteggi per le configurazioni di confronto principali.
Tutti gli artefatti generati sono verificati da `make check`.
