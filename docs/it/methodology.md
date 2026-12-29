[English](../en/methodology.md) | Italiano

# Metodologia

## Obiettivo

Confrontare configurazioni di inferenza per un unico modello da 30B su
hardware da laptop (30 GiB RAM, GPU 4 GB), misurando prefill e decode via API
OpenAI-compatibile di `llama-server` e scegliendo la configurazione più
stabile entro i vincoli di memoria e temperatura.

## Client (`bench/bench30.py`)

- Endpoint: `POST /v1/completions`.
- Prompt: `("Il gatto dorme sul divano. " * 100) + "\nRipeti la parola ciao esattamente 64 volte."`
  → **917 token** di prompt.
- Generazione: **64 token**, `temperature: 0`, `ignore_eos: true`,
  `cache_prompt: false`.
- Warmup: piccola richiesta `prompt: "ciao"`, `max_tokens: 1` prima della run
  misurata; nei test GPU le due run (fredda e calda) sono registrate
  separatamente.
- Metriche lette da `usage`/`timings` del server: `prompt_n`, `pp_tps`
  (`prompt_per_second`), `predicted_n`, `tg_tps` (`predicted_per_second`),
  più `wall` misurato dal client.
- Output: una riga JSON.

## Protocollo dei test

1. **Un solo server alla volta e preflight dei lanciatori**: `llm-coder` di
   produzione viene fermato prima dei test GPU; il container temporaneo ascolta
   su `127.0.0.1:18081` e viene rimosso a fine test. Prima dell'avvio,
   `bench/lib_safety.sh` verifica lo SHA256 del modello rispetto al digest
   atteso (override `MODEL_SHA256`), rifiuta di partire se il container di
   produzione `ai-coder` è attivo (`BENCH_ALLOW_PROD=1` lo consente con un
   avviso), richiede nome container univoco libero (`BENCH_CONTAINER`, default
   `ai-bench-$$`) e porta libera, e controlla almeno 16 GiB di RAM disponibile
   (`BENCH_MIN_AVAIL_GB`) e, per le run GPU, 3000 MiB di VRAM libera
   (`BENCH_MIN_VRAM_MIB`). `BENCH_SKIP_VERIFY=1` e
   `BENCH_SKIP_RESOURCE_CHECK=1` sono scorciatoie diagnostiche esplicite; i
   container sono etichettati `opencode.benchmark=1` e rimossi da un trap
   `EXIT`.
2. **Stessi flag di base** tra configurazioni confrontate:
  `-c 32768 -ctk q8_0 -ctv q8_0 -t 6 --parallel 1 --jinja`.
3. **Sweep CPU (ik_llama.cpp)**:
   - baseline legacy senza `-ub 1024`/`-cram 2048` nelle prime prove;
   - `-ub 1024` e `-cram 2048` adottati nella configurazione finale;
   - confronti A/B controbilanciati (ordine invertito tra i cicli) per thread,
     flag e spin setting.
4. **Test GPU**: build CUDA standard, `--gpus all`, stessi parametri di
   contesto/KV/thread/ubatch.
   - 17/12/2026: variando solo `-ngl 0/4/8/10/12`. La prima run dopo il
     caricamento è "fredda" (paginazione del modello dal disco); la seconda è
     "calda". Il confronto principale usa le run calde.
   - 18/12/2026: **offload MoE-aware** con `-ngl 99 -cmoe` (esperti in CPU,
     attenzione/KV su GPU), `-ncmoe 46/44/43` (layer esperti su GPU),
     `--load-mode none`, e CUDA `-ngl 0` come riferimento nella stessa build.
     Run fredde e calde registrate separatamente (`BENCH_RUNS=3`).
5. **Esperimenti CPU (18/12/2026, `ik_llama.cpp`)**:
   - flag di produzione come baseline, 5 run intercalate;
   - sweep `-ser` con coppie di argomenti `6,0.5`, `6,0.8`, `6,1`, `4,1`,
     `8,1`, `2,1` (2 run ciascuno; `-ser` da solo consumava `--host` e
     falliva);
   - speculative decoding con draft `Qwen3-0.6B-Q8_0.gguf` da
     `https://huggingface.co/Qwen/Qwen3-0.6B-GGUF` (610 MiB, SHA256
     `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`):
     `-md` da solo non si attivava con ik build `3fb19c5`; serviva
     `--spec-type draft:n_max=4`; una diagnostica su server diretto più due
     run esplicite sotto picco di load.
6. **Validazione in produzione (18/12/2026)**: dopo gli sweep, `llm-coder` è
   stato spostato su CUDA `-ngl 99 -cmoe -ub 1024 -cram 2048` (digest
   immagine fissato) e provato con OpenCode (risposta in italiano, tool call
   read+write, websearch, webfetch) più un prompt di completion da 3617 token;
   run di benchmark calde (`BENCH_RUNS=3`) e RAM/VRAM del container systemd.
   `ik` CPU-only resta come fallback esplicito (`LLM_ENGINE=cpu`).
7. **Baseline pulita di produzione (20/12/2026)**: `llm-coder` è stato fermato
   e gli stessi flag di produzione sono stati avviati in un container
   temporaneo su `127.0.0.1:18081` in una finestra tranquilla (load pre-run
   0,44, nessun container del modello attivo; restavano programmi desktop e
   altri container). Sono state registrate una richiesta principale fredda,
   quattro ripetizioni calde di `bench30.py` e un prompt di completion da 3617
   token con load, RAM container, VRAM e temperatura; la produzione è stata
   riavviata dopo (`/health` HTTP 200).
8. **Raccolta**: `loadavg` (ora stampato per run dai lanciatori), RAM container
   (`docker stats`), VRAM/utilità/temp (`nvidia-smi`), errori del server e
   tempi della richiesta dalla risposta del server.

## Harness A/B controbilanciato (`bench/bench_ab.py`)

`bench/bench_ab.py` confronta la configurazione di produzione CUDA
`-ngl 99 -cmoe` con il fallback CPU-only `ik` alternando l'ordine tra i cicli
(`cmoe,cpu` sui cicli dispari, `cpu,cmoe` sui pari). Richiede almeno due cicli
e almeno due run per invocazione del lanciatore; la run 1 è fredda ed è esclusa
dalle statistiche calde, mentre le run 2+ vengono aggregate per configurazione.
Per ogni ciclo riporta i delta accoppiati delle mediane calde (`cmoe − cpu`) di
decode e prefill e il rapporto del decode. Ogni invocazione avvia un solo
container temporaneo, viene fermata prima della successiva e passa dal preflight
condiviso. Output grezzo dei lanciatori, log stderr e artefatti
autocontenuti `*-summary.json` / `*-summary.md` sono scritti sotto `--log-dir`
(default `results/raw`); i percorsi `raw_logs` nel JSON di riassunto sono
relativi a quella directory di log. `--dry-run` stampa la pianificazione senza
avviare nulla. Una run di validazione pulita live del 29/12/2026 è archiviata
in `results/raw/ab-clean-20261229/` (5 cicli × 2 run: 10 log grezzi dei
lanciatori più riassunto JSON/Markdown; vedi [`results.md`](results.md)).
`validate_repo.py` ricalcola il riassunto da quei log grezzi e verifica
entrambi i file di riassunto versionati. Le run A/B non fanno parte dei CSV
attuali (vedi [`limitations.md`](limitations.md)).

## Valutazione funzionale automatica (`bench/agent_eval.py`)

`bench/agent_eval.py` offre smoke test ripetibili contro un server locale e
un'installazione OpenCode attivi. La suite predefinita `api` chiama
`/v1/chat/completions` con:

- `plain`: risposta in italiano a “Rispondi esattamente con la parola OK.”;
- `tool`: il function calling nativo deve restituire
  `finish_reason: tool_calls` con una chiamata `write` valida per
  `eval_ok.txt` contenente `OK`;
- `multi`: recall in due turni del codice `LUNA-742`;
- `long`: prompt needle-in-a-haystack da 24.000 token di default (testo di
  riempimento con il codice `ALBA-9317` a metà); la risposta deve contenere il
  codice e `usage.prompt_tokens` deve essere almeno metà del target.

La suite opzionale `opencode` usa `opencode run --format json` headless in una
directory temporanea isolata: `plain` verifica la risposta OK, `file` verifica
che `eval_ok.txt` sia scritto con `OK`, e il caso opzionale `failed_fetch`
(dipende dalla rete) verifica che un fetch 404 termini con una risposta finale
chiara senza loop di retry. Ogni caso registra secondi trascorsi e dettagli
diagnostici, il processo esce non-zero se un caso fallisce e `--output` scrive
lo stesso report JSON. L'harness non modifica file del repository ed è
escluso intenzionalmente da `make check` perché richiede server o binario
OpenCode attivi.

## Perché i numeri assoluti variano

La macchina non era dedicata: durante le finestre di test giravano altri
processi (load average tipicamente 6–16, in un caso fino a 88; finestre del
18/12/2026 per lo più ~3–8, con 17–24 durante le run esplicite speculative;
la finestra pulita del 20/12/2026 è partita da load 0,44 ed è salita a
1,35–3,03 durante avvio del container e benchmark). L'A/B pulito del
29/12/2026 è partito con load pre-run 0,76 e nessun container del modello, ma
restavano attivi programmi desktop/OpenCode; il load delle run calde è stato
1,50–1,66 per `-cmoe` e 3,21–7,33 per CPU-only (in parte per i thread del
server `ik`). I log riportano il carico; i valori vanno letti soprattutto
come confronto **relativo** tra configurazioni misurate nella stessa finestra.
Per una replica pulita: fermare carichi esterni, lasciare il modello in page
cache, ripetere più cicli contro-bilanciati e riportare mediana e dispersione.

## Cosa non è coperto da questi benchmark

- Qualità delle risposte: test funzionali separati (vedi `docs/it/results.md`),
  non un benchmark di accuratezza su dataset.
- Latenza end-to-end sistematica dell'agente OpenCode (include prompt di
  sistema, tool call, rete per `websearch`); la validazione del 18/12/2026 ha
  registrato solo tempi di singole sessioni per quattro interazioni di base.
- Test con un modello diverso o con GPU da ≥16 GB.
- Accuratezza sistematica delle risposte o output live archiviati di
  `bench/agent_eval.py`: l'harness A/B controbilanciato ha ora una validazione
  live archiviata (29/12/2026), mentre la logica di valutazione agente è
  coperta da unit test e smoke check separati; le misure CSV in questa
  revisione restano le precedenti finestre del 17/18/20-12-2026.

## Validazione automatica

Il repository è verificato da `make check` (e da GitHub Actions a ogni push e
pull request):

- `bench/validate_repo.py` verifica schema CSV, intervalli numerici, gruppi di
  timing completi o vuoti, riferimenti ai log grezzi, link Markdown locali,
  parità documentazione EN/IT e cerca percorsi personali o pattern di
  credenziali in ogni file di testo versionato (docs, script, configurazioni,
  dati e SVG). Chiama anche `bench/raw_logs.py` per far corrispondere ogni riga
  CSV a esattamente una misura registrata o a un marker `START_FAIL`,
  controllando i campi di contesto del log e richiedendo motivazioni esplicite
  in `results/raw/provenance-exceptions.json` per le integrazioni storiche.
  Ricalcola anche il riassunto A/B archiviato del 29/12/2026 dai relativi log
  grezzi e verifica che JSON/Markdown versionati coincidano.
- `python3 -m unittest discover -s tests -v` esegue unit test su client
  benchmark, parser di provenienza, pianificazione/riassunti A/B, valutazione
  agente (server HTTP e CLI OpenCode finti), validatori e generazione
  deterministica di SVG/riassunto.
- `ruff check bench tests` analizza il codice Python e `shellcheck -x` tutti
  gli script shell.
- `python3 bench/plot_gpu_svg.py --check` e
  `python3 bench/plot_experiments_svg.py --check` verificano tutti i grafici
  SVG versionati; `python3 bench/summarize.py --format markdown --check`
  verifica `results/summary.md`; `python3 -m compileall -q bench tests`
  controlla la sintassi.

La CI fissa le versioni delle action a SHA di commit, usa permessi in sola
lettura, annulla le run superate e applica un timeout; Dependabot gestisce gli
aggiornamenti settimanali di GitHub Actions e pip.

Gli sweep grezzi e gli script legacy restano invariati in `bench/legacy/` e
`results/raw/`; eventuali errori di validazione si correggono nei dati curati,
nella documentazione o negli script, senza riscrivere silenziosamente le
misure storiche.
