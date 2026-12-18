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
  (`-ngl 0` vs `-ngl N`) e contro `ik` come riferimento di produzione.
- I test GPU del 17/12 hanno una sola sessione per configurazione (due run,
  fredda/calda); `-ngl 0` e `-ngl 10` sono stati ripetuti due volte.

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
- Fissare l'immagine Docker al digest e `ik_llama.cpp` alla build `3fb19c5`;
  versioni diverse possono cambiare i kernel CPU.
- `bench/bench30.py` usa `cache_prompt: false` e richiesta di 64 token; non
  usare `stream` o prompt diversi se si vuole confrontare con questi CSV.
- Per una pubblicazione definitiva conviene rifare gli sweep principali su
  macchina silenziosa, con almeno 3–5 ripetizioni per configurazione e
  riportare mediana + intervallo.
