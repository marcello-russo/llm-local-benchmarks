[English](../en/agent-integration.md) | Italiano

# Integrazione agente (OpenCode)

Il modello locale è usato come agente in OpenCode, con provider locale
`local/qwen3-30b-abl` e agente `locale-30b` (vedi `configs/locale-30b.md`).

## Configurazione rilevante

- Permessi: `read`, `edit`, `shell`, `webfetch`, `websearch`; nessun MCP
  (evita un system prompt gonfiato dai tool remoti).
- Limiti contesto: `context 32768`, `input 28672`, `output 2048`.
- Web: ricerca keyless con provider gratuiti e failover su errore/quota.
- Compattazione e titoli gestiti dallo stesso modello locale.

## Problema osservato: loop di tool calling

Due sessioni del 17/12/2026 sono entrate in loop su `webfetch`/tool call:

- 26+ fetch ripetuti sul logo di una pagina;
- 57+ `webfetch` vuoti dopo un `websearch` da 27 KB.

Cause concomitanti: output tool troppo grande, sampling non adatto al modello,
nessun limite di passi, istruzioni web troppo generiche.

## Misure applicate

| Area | Modifica |
|---|---|
| Sampling Qwen | `temperature 0.7`, `top_p 0.8`, `top_k 20`, `min_p 0`, `presence_penalty 1.0` |
| Limite passi | `steps: 6` nell'agente |
| Prompt agente | max 2 tool per risposta, max 1 chiamata web per turno, niente sitemap/binari, niente retry su fetch vuoti/falliti, risposta finale dopo max 3 passi di tool |
| Output | `limit.output` 2048 token |
| Output tool | `tool_output` max 20 000 byte / 400 righe |
| Server | `-cram 2048` per limitare la cache prompt a 2 GiB |

## Verifiche

- Test end-to-end con sessione pulita: prompt “Rispondi esattamente con la
  parola OK” → `OK` in ~45 s, 0 tool call.
- `/slots` ha confermato i parametri di sampling applicati.
- Test funzionali: read+write, shell, websearch (~45 s) e tool call diretto
  hanno funzionato; per analisi web lunghe resta consigliato un modello cloud o
  dividere il lavoro in passi piccoli.
- Riverifica il 18/12/2026 dopo il passaggio di produzione a `-ngl 99 -cmoe`:
  risposta in italiano, read+write (14,69 s), websearch (105,39 s), webfetch
  (31,24 s), nessun loop; vedi [`results.md`](results.md) sezione 4d.

### Riverifica del 22/12/2026

Sessioni OpenCode locali mirate e una richiesta diretta a
`/v1/chat/completions` con tool sono state eseguite contro il server di
produzione `-ngl 99 -cmoe`. Un primo prompt shell (`date +%Y`) è stato
risolto direttamente senza invocare il tool, quindi il percorso shell è stato
verificato di nuovo con la lettura di un file tramite `cat`.

| Verifica | Esito |
|---|---|
| Lettura + scrittura file | file di output corretto; un errore `edit` sul nuovo file (`oldString` vuoto) corretto dal modello con `write`; 65 s totali, 3 chiamate tool |
| Shell (`cat` su un file di prova) | valore esatto restituito in 26 s, 1 chiamata tool |
| Ricerca web | risposta attuale con fonte citata in 118 s, 1 chiamata |
| Fetch web (`example.com`) | titolo della pagina restituito in 25 s, 1 chiamata |
| Fetch fallito (URL 404) | un `webfetch` fallito, poi risposta finale chiara in 26 s; nessun retry o loop |
| Risposta semplice in italiano | corretta in 22 s, 0 chiamate tool |
| Tool call diretto API | JSON `tool_calls` valido (`finish_reason: tool_calls`) e risposta semplice corretta; 55 s prima richiesta, 10 s seconda richiesta |

Il laptop condiviso era sotto carico pesante per altri workload durante queste
verifiche, quindi i tempi sono solo indicativi e non benchmark. La sessione di
lettura + scrittura ha anche mostrato due piccole imprecisioni nel seguire il
prompt: il modello ha provato prima `edit` su un file nuovo e la frase finale
ha aggiunto dettagli assenti dal file. Il prompt dell'agente è stato poi
aggiornato per richiedere `write` per i file nuovi, `edit` solo su file
esistenti con `oldString` non vuoto e una riproduzione fedele dei contenuti dei
tool. Dopo questo aggiornamento, una verifica di creazione file (`write` su
`new.txt` con `OK`) è riuscita direttamente in 28 s con 1 chiamata tool.

## Valutazione funzionale automatica

`bench/agent_eval.py` trasforma i controlli di base qui sopra in una suite di
smoke test ripetibile:

```sh
# Suite API contro un llama-server locale (casi default: plain, tool, multi, long)
python3 bench/agent_eval.py --suite api --base http://127.0.0.1:8081

# Suite OpenCode headless in una directory temporanea isolata
python3 bench/agent_eval.py --suite opencode --cases plain,file
# Controllo opzionale di non-retry su fetch fallito (dipende dalla rete)
python3 bench/agent_eval.py --suite opencode --cases failed_fetch
```

La suite API verifica la risposta italiana `OK`, il JSON nativo `tool_calls`
per una richiesta `write` (`eval_ok.txt` = `OK`), il recall in due turni
(`LUNA-742`) e una completion needle-in-a-haystack da 24k token (`ALBA-9317`,
con controllo dei `prompt_tokens` restituiti). La suite OpenCode esegue
`opencode run --format json` in una directory temporanea e verifica la risposta
semplice, la creazione file con il tool `write` e, opzionalmente, che un fetch
404 termini con una risposta finale chiara senza retry. `--output` salva i
risultati JSON; l'exit code è non-zero se un caso fallisce. Lo script non
modifica file del repository e resta fuori da `make check` perché richiede un
modello o un'installazione OpenCode attivi.

Questi controlli manuali e automatici sono smoke test qualitativi, non
benchmark ripetuti; i log delle sessioni non sono inclusi per non esporre
contenuti di lavoro.
