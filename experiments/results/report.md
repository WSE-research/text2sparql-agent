# mKGQAgent experiment results

Generated 2026-07-08T01:08 — see `tasks.md` for the experiment design and locked decisions.

Metric: macro-averaged precision/recall/F1 of result sets (TEXT2SPARQL challenge metric), computed against the endpoint listed per run. `fallback` counts answers where the agent returned its hardcoded default query after an internal error.

| run | dataset | lang | model | questions | valid | fallback | gold-failed | P | R | F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| [dryrun_db25](dryrun_db25/evaluation.json) | db25 | en | openrouter/free | 2 (limit 2) | 2 | 0 | 0 | 0.200 | 0.200 | 0.200 |
| [dryrun_db26](dryrun_db26/evaluation.json) | db26 | en | openrouter/free | 2 (limit 2) | 2 | 1 | 0 | 0.000 | 0.000 | 0.000 |
| [dryrun_lcquad50](dryrun_lcquad50/evaluation.json) | lcquad50 | en | openrouter/free | 2 (limit 2) | 2 | 1 | 0 | 0.000 | 0.000 | 0.000 |
| [dryrun_qald9plus](dryrun_qald9plus/evaluation.json) | qald9plus | en | openrouter/free | 2 (limit 2) | 2 | 0 | 0 | 0.500 | 0.500 | 0.500 |

## Caveats

- Queries are executed against the public `https://dbpedia.org/sparql` endpoint; gold answers may differ from those on the (unreachable) challenge endpoints due to data-version differences. `gold-failed` questions (gold query itself fails/times out) are excluded from the macro averages.
- LC-QuAD 1.0 gold queries target DBpedia 2016-04; a substantial share returns empty results on today's endpoint.
- Models are routed via OpenRouter; `openrouter/free` routes to arbitrary free models per request, so per-question quality varies by routing.

Raw per-question data: `answers.jsonl` (final queries), `traces.jsonl` (plans, tool calls, intermediate steps, feedback, token counts) in each run directory / results root.
