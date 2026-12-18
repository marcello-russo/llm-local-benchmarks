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

Questi sono test qualitativi, non benchmark ripetuti; i log delle sessioni non
sono inclusi per non esporre contenuti di lavoro.
