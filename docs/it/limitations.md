[English](../en/limitations.md) | Italiano

# Limiti e provenienza dei dati

## Rumore sperimentale

- La macchina era condivisa con altri processi (build, container, browser,
  test): load average tipicamente 6–16, in alcune finestre molto più alto.
  I numeri assoluti sono quindi più bassi di una macchina dedicata e alcune
  singole run sono outlier (es. `-t 12` round 2: 0,43 t/s con load 39,6).
- I confronti vanno letti come **relativi nella stessa finestra**; dove
  possibile gli sweep sono stati controbilanciati invertendo l'ordine tra i
  cicli.
- La build CUDA standard (`/app/llama-server` dell'immagine) e `ik_llama.cpp`
  hanno kernel CPU diversi: il confronto GPU va fatto dentro la stessa build
  (`-ngl 0` vs `-ngl N`) e contro `ik` come riferimento/fallback CPU-only.
- I test GPU del 17/12 hanno una sola sessione per configurazione (due run,
  fredda/calda); `-ngl 0` e `-ngl 10` sono stati ripetuti due volte.
- Le finestre GPU/SER del 18/12 avevano load per lo più ~3–8, ma le run
  esplicite di speculative decoding hanno subito picchi di load 17–24 e la
  diagnostica del draft non ha registrato il load; `-ser` ha solo 2 run per
  setting e la qualità dell'output non è stata valutata.
- `-cmoe` è stato adottato in produzione il 18/12/2026 dopo validazione con
  quattro sessioni OpenCode di base (risposta in italiano, read+write,
  websearch, webfetch) e un prompt API da 3617 token, misurati con load
  condiviso ~2–5. Non è stato stressato su sessioni multi-turno lunghe vicino
  al limite di 28k di contesto; l'avvio è lento (~90–160 s) e la prima
  richiesta dopo l'avvio paga ~60–82 s di paginazione a freddo. Il server
  CPU-only `ik` resta disponibile come fallback (`LLM_ENGINE=cpu`).
- Baseline pulita (20/12/2026): produzione fermata e stessi flag in un
  container temporaneo in una finestra tranquilla (load pre-run 0,44, nessun
  container del modello attivo); restavano attivi programmi desktop e altri
  container e il load è salito a 1,35–3,03 durante avvio/benchmark. Fornisce
  una prima richiesta principale fredda, quattro run calde e un prompt da 3617
  token (non cicli controbilanciati), documentando il costo della prima
  richiesta (66,67 s) più che un record su macchina completamente dedicata.
- Validazione A/B pulita (29/12/2026): load pre-run 0,76, nessun container del
  modello, GPU inattiva e swap ~0; restavano attivi programmi desktop/OpenCode.
  Cinque cicli alternati con due run ciascuno (run fredda esclusa) hanno dato
  load mediano delle run calde 1,53 per `-cmoe` e 3,93 per CPU-only; durante le
  run calde CPU il load è stato 3,21–7,33, in parte perché il server `ik` usa
  thread CPU. Il decode caldo `-cmoe` del ciclo 4 (10,58 t/s) è l'unico outlier
  evidente (delta appaiato +0,43 t/s contro +1,34–+1,45 t/s negli altri
  quattro cicli). Log grezzi e riassunto sono archiviati in
  `results/raw/ab-clean-20261229/`.

## Dati senza log grezzo

Questi numeri sono citati dal progetto originale ma non hanno un log JSON
archiviato in questo repo; vanno considerati **storici/qualitativi** finché non
rifatti con l'harness:

- vecchio confronto offload GPU 7,3 vs 7,7 t/s;
- velocità Q2_K (~15,6 t/s), Q3_K_M (~9,0 t/s, prefill 32,5 vs 23,2 s per
  1,4k token), IQ3_M ~9 t/s iniziale;
- test funzionali di qualità (scatole, IBAN, LRU, orario, tool calling);
- misura della swap (16 → 6–7 GiB) e del tempo di avvio (~10 s): misure
  operative, non benchmark ripetuti.

## Tracciamento della provenienza

Ogni riga del CSV è confrontata meccanicamente con esattamente una misura del
log grezzo archiviato (o un marker `START_FAIL`) da `bench/raw_logs.py`, inclusi
i campi di contesto registrati. Tre log storici (verifica calda di produzione,
check di produzione da 3617 token ed estratto diagnostico speculative) hanno
registrato memoria/VRAM fuori dal log; quei campi sono dichiarati con
motivazioni esplicite in `results/raw/provenance-exceptions.json`, e
`vram_mib=0` è accettato per le righe CPU-only. Le integrazioni dichiarate
restano visibili invece di essere unite silenziosamente. I numeri
storici/qualitativi elencati sopra restano fuori dal CSV perché privi di log
grezzo. Il riassunto A/B archiviato del 29/12/2026 è verificato anche contro i
suoi 10 log grezzi dei lanciatori da `validate_repo.py`; resta fuori dalla
mappatura di provenienza del CSV perché è un artefatto separato di cicli
appaiati, non una tabella di benchmark riga per riga.

## Limiti hardware

- 30 GiB di RAM visibili su 32 GB: un modello da ~15 GB + KV e altri workload
  non stanno comodamente.
- GPU da 4 GB: il contesto CUDA da solo occupa ~417 MiB; il massimo
  utilizzabile è ~10 layer, 12 vanno in OOM.
- CPU limitata al 70% (~3,3 GHz) per contenere le temperature (~90–95 °C al
  100% con throttling); `max_perf_pct` è configurabile e va annotato in ogni
  replica.
- Lo swap è zram (RAM compressa), non disco: i numeri di swap non sono
  comparabili con uno swap su SSD.

## Riproducibilità

- Il modello non è ridistribuito: servono lo stesso GGUF e lo stesso SHA256.
- Nemmeno il draft Qwen3-0.6B usato nel test di speculative decoding è
  incluso; era `Qwen3-0.6B-Q8_0.gguf` da
  <https://huggingface.co/Qwen/Qwen3-0.6B-GGUF> (610 MiB, SHA256
  `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`) ed è
  stato rimosso dopo il test.
- Fissare l'immagine Docker al digest e `ik_llama.cpp` alla build `3fb19c5`;
  versioni diverse possono cambiare i kernel CPU.
- `bench/bench30.py` usa `cache_prompt: false` e richiesta di 64 token; non
  usare `stream` o prompt diversi se si vuole confrontare con questi CSV.
- I lanciatori verificano lo SHA256 del modello, rifiutano di partire mentre
  il container di produzione `ai-coder` è attivo (`BENCH_ALLOW_PROD=1` lo
  consente con un avviso), richiedono nome container univoco e porta libera,
  controllano RAM e VRAM disponibili e rimuovono all'uscita il proprio
  container etichettato; vedi [`methodology.md`](methodology.md).
- `bench/bench_ab.py` (cicli AB/BA controbilanciati, run fredda esclusa) ha
  ora una validazione live archiviata in `results/raw/ab-clean-20261229/`
  (5 cicli × 2 run; riassunto ricalcolato dai log grezzi da `make check`).
  `bench/agent_eval.py` (smoke test funzionali API e OpenCode) è coperto da
  unit test e smoke validation live separati; i suoi output live non sono
  archiviati in questa revisione. I numeri pubblicati nel CSV restano le
  precedenti finestre del 17/18/20-12-2026.
- Per una pubblicazione definitiva conviene rifare gli sweep principali su
  macchina silenziosa, con almeno 3–5 ripetizioni per configurazione, usare
  l'harness A/B per il confronto di produzione e riportare mediana +
  intervallo; la run del 29/12/2026 va trattata come validazione più pulita su
  host condiviso, non come record su macchina dedicata.
