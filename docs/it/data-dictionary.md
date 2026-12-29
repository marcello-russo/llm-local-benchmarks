[English](../en/data-dictionary.md) | Italiano

# Dizionario dati e validazione

Questo documento definisce i dataset, le convenzioni dei log grezzi e gli
artefatti generati nel repository. Schema e collegamenti di provenienza sono
verificati da `make check`.

## `results/benchmarks.csv`

Tabella long-format dei benchmark (CSV UTF-8, attualmente 120 righe di dati).
Ogni riga è una richiesta misurata con `bench/bench30.py` oppure un fallimento
di avvio del server registrato negli sweep.

| Colonna | Tipo | Significato |
|---|---|---|
| `date` | data ISO | Data del benchmark (`YYYY-MM-DD`, ora locale) |
| `experiment` | stringa | Gruppo di sweep/confronto (es. `threads`, `flags1`, `gpu-offload`, `gpu-moe-offload`, `ser`, `speculative`) |
| `config` | stringa | Identificativo della configurazione nell'esperimento (es. `t6`, `cuda-cmoe-ngl99`) |
| `run` | stringa | Etichetta/numero della run come nel log grezzo (`1`–`5`, `r1`–`r2`, `c1`–`c3`) |
| `load_avg_1m` | float | Load average a 1 minuto del sistema al momento della misura |
| `mem_gib` | float | Memoria usata dal container da `docker stats`, in GiB |
| `mem_total_gib` | float | Memoria totale riportata con `mem_gib` da `docker stats`, in GiB |
| `vram_mib` | int | Memoria GPU usata da `nvidia-smi`, in MiB |
| `temp_c` | float | Temperatura GPU in °C |
| `freq_mhz` | int | Frequenza CPU in MHz |
| `prompt_n` | int | Token di prompt riportati da llama-server |
| `gen_n` | int | Token generati riportati da llama-server |
| `wall_s` | float | Tempo wall lato client in secondi |
| `pp_tps` | float | Throughput prefill/prompt-processing, token/s |
| `tg_tps` | float | Throughput generazione/decode, token/s |
| `notes` | stringa | Annotazione libera (`warm run`, avvio a freddo, `START_FAIL`, outlier) |
| `raw_log` | percorso | Percorso del log grezzo relativo alla radice del repository |

I valori mancanti sono **vuoti**, non zero: gli sweep iniziali non registravano
tutte le metriche di sistema. Le righe di fallimento avvio (`START_FAIL` in
`notes`) hanno i campi di timing vuoti e mantengono i campi load/VRAM
disponibili. I campi di timing (`wall_s`, `pp_tps`, `tg_tps`) devono essere
tutti presenti o tutti vuoti.

## `results/gpu-offload.csv`

Sottoinsieme curato di 37 righe di `benchmarks.csv` con lo stesso schema,
usato per il grafico sull'offload GPU. Il validatore richiede che ogni riga
corrisponda esattamente a una riga di `results/benchmarks.csv`; non è un
insieme di misure separato.

## Log grezzi

`results/raw/` contiene 57 file `.log` UTF-8 del 17/12/2026, 18/12/2026,
20/12/2026 e 29/12/2026:

- i log dei benchmark scritti dai lanciatori contengono header `=== <config>`,
  osservazioni load/memoria/VRAM e una riga JSON per ogni richiesta misurata;
- `*-server-*.log` e `results/raw/gpu-server/*.log` sono catture stdout/stderr
  del server (caricamento modello, offload, OOM, diagnostica di avvio);
- `results/raw/ab-clean-20261229/*.log` sono i 10 log grezzi dei lanciatori
  della validazione A/B pulita controbilanciata del 29/12/2026 (run fredde +
  calde; non referenziati da `results/benchmarks.csv`);
- ogni riferimento `raw_log` del CSV punta al log principale della riga; i log
  server ausiliari supportano la diagnosi e non sono tutti referenziati riga
  per riga nel CSV.

### Artefatti di validazione A/B

`results/raw/ab-clean-20261229/` contiene anche
`ab-clean-20261229-summary.json` e `.md`, generati da `bench/bench_ab.py`.
L'array JSON `raw_logs` memorizza percorsi relativi alla directory del
riassunto; `configs` contiene mediane/intervalli delle run calde e `paired` i
delta `cmoe − cpu` per ciclo. `bench/validate_repo.py` analizza i log grezzi
referenziati, ricalcola il riassunto con `bench/bench_ab.py` e richiede che
entrambi i file versionati coincidano; questi artefatti A/B sono separati dalla
mappatura di provenienza del CSV.

`results/fingerprint.txt` è lo snapshot macchina/software raccolto il
17/12/2026 da `bench/fingerprint.sh`; vedi [`hardware.md`](hardware.md).

## Verifica di provenienza

`bench/raw_logs.py` (importato anche da `bench/validate_repo.py`) controlla ogni
riga del CSV rispetto al log grezzo indicato nella colonna `raw_log`:

- ogni riga non `START_FAIL` deve corrispondere esattamente a una misura JSON
  del log su tutti e cinque i campi di timing/token (`wall_s`, `pp_tps`,
  `prompt_n`, `gen_n`, `tg_tps`) e su ogni campo di contesto non vuoto
  registrato nel log (`load_avg_1m`, `mem_gib`, `mem_total_gib`, `vram_mib`,
  `temp_c`, `freq_mhz`); il wall time è confrontato con tolleranza 1e-6 e i
  campi interi sono arrotondati solo per il confronto esatto;
- ogni misura JSON di un log referenziato deve essere rappresentata da una riga
  del CSV, e una riga `START_FAIL` deve puntare a un log che contenga
  `START_FAIL`;
- le osservazioni di contesto presenti solo nelle note storiche sono accettate
  solo se elencate esplicitamente con una motivazione non vuota in
  `results/raw/provenance-exceptions.json` (mappa `raw_log` → campo → motivo);
  `vram_mib=0` è accettato per le righe CPU-only. Eccezioni non usate e campi
  sconosciuti sono errori.

Il manifest attuale copre tre log storici (verifica calda di produzione, check
di produzione da 3617 token e estratto diagnostico speculative) in cui memorie o
VRAM totali erano stati raccolti separatamente dal log archiviato. Al momento
della scrittura il validatore conferma **117 misure + 3 avvii falliti**, **268
campi di contesto del log corrispondenti** e **33 integrazioni dichiarate/zero
CPU**. Eseguire `python3 bench/raw_logs.py` stampa lo stesso controllo.

## Artefatti generati

- `results/gpu-offload.svg` (inglese) e `results/gpu-offload.it.svg`
  (italiano) sono generati in modo deterministico da `results/gpu-offload.csv`
  con `bench/plot_gpu_svg.py`; barre = mediane, baffi = min–max ed etichette
  con numerosità campionaria.
- `results/experiments.svg` e `results/experiments.it.svg` sono generati in
  modo deterministico da `results/benchmarks.csv` con
  `bench/plot_experiments_svg.py`; mostrano mediane prefill e decode con baffi
  min–max e conteggi per le serie di confronto principali.
- `bench/summarize.py` stampa mediane, min/max prefill/decode, quartili Q1–Q3
  del decode (gruppi con n ≥ 2) e conteggi per esperimento/configurazione da
  `results/benchmarks.csv`; `--format markdown --output results/summary.md`
  scrive la tabella versionata e `--check` la verifica.
- `make check` valida schema CSV e campi numerici, provenienza riga per riga
  dai log grezzi, provenienza dei riassunti A/B archiviati, link Markdown
  locali, parità documentazione EN/IT, lint Python, script shell, unit test,
  rigenerazione deterministica di grafici/riassunto e compilazione Python; la scansione del testo pubblico copre ogni file di testo
  versionato, SVG inclusi. GitHub Actions esegue gli stessi controlli con
  action fissate a SHA, controllo di concorrenza e timeout.

## Provenienza e limiti

I risultati storici/qualitativi senza log grezzo archiviato sono
deliberatamente esclusi dal CSV e sono elencati in [`limitations.md`](limitations.md).
Metodologia, hardware e discussione completa sono in
[`methodology.md`](methodology.md), [`hardware.md`](hardware.md) e
[`results.md`](results.md). Documentazione, log e dati sono licenziati
CC-BY-4.0; il codice è MIT.
