# mKGQAgent experiment results

Generated 2026-07-28T05:40 — see `tasks.md` for the experiment design and locked decisions.

Metric: macro-averaged precision/recall/F1 of result sets (TEXT2SPARQL challenge metric), computed against the endpoint listed per run. `fallback` counts answers where the agent returned its hardcoded default query after an internal error.

| run | dataset | lang | model | questions | valid | fallback | gold-failed | P | R | F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| [dryrun_db25](dryrun_db25/evaluation.json) | db25 | en | openrouter/free | 2 (limit 2) | 2 | 0 | 0 | 0.200 | 0.200 | 0.200 |
| [dryrun_db26](dryrun_db26/evaluation.json) | db26 | en | openrouter/free | 2 (limit 2) | 2 | 1 | 0 | 0.000 | 0.000 | 0.000 |
| [dryrun_lcquad50](dryrun_lcquad50/evaluation.json) | lcquad50 | en | openrouter/free | 2 (limit 2) | 2 | 1 | 0 | 0.000 | 0.000 | 0.000 |
| [dryrun_qald9plus](dryrun_qald9plus/evaluation.json) | qald9plus | en | openrouter/free | 2 (limit 2) | 2 | 0 | 0 | 0.500 | 0.500 | 0.500 |
| [full_db26_en_openrouter-free](full_db26_en_openrouter-free/evaluation.json) | db26 | en | openrouter/free | 21 | 10 | 0 | 4 | 0.333 | 0.333 | 0.333 |
| [g0_db26_en_openrouter-free](g0_db26_en_openrouter-free/evaluation.json) | db26 | en | openrouter/free | 37 | 31 | 5 | 13 | 0.405 | 0.405 | 0.405 |
| [g0_qald9plus_wd_de_openrouter-free](g0_qald9plus_wd_de_openrouter-free/evaluation.json) | qald9plus_wd | de | openrouter/free | 10 (limit 10) | 9 | 0 | 0 | 0.300 | 0.300 | 0.300 |
| [g0_qald9plus_wd_en_openrouter-free](g0_qald9plus_wd_en_openrouter-free/evaluation.json) | qald9plus_wd | en | openrouter/free | 10 (limit 10) | 10 | 1 | 0 | 0.300 | 0.300 | 0.300 |
| [pilot_db25_openrouter-free](pilot_db25_openrouter-free/evaluation.json) | db25 | en | openrouter/free | 10 (limit 10) | 10 | 1 | 0 | 0.598 | 0.549 | 0.566 |
| [pilot_db26_openrouter-free](pilot_db26_openrouter-free/evaluation.json) | db26 | en | openrouter/free | 10 (limit 10) | 10 | 1 | 0 | 0.500 | 0.500 | 0.500 |
| [pilot_lcquad50_openrouter-free](pilot_lcquad50_openrouter-free/evaluation.json) | lcquad50 | en | openrouter/free | 10 (limit 10) | 10 | 2 | 0 | 0.500 | 0.500 | 0.500 |
| [pilot_qald9plus_openrouter-free](pilot_qald9plus_openrouter-free/evaluation.json) | qald9plus | en | openrouter/free | 10 (limit 10) | 10 | 2 | 0 | 0.300 | 0.300 | 0.300 |

## Comparison with best known results (T4)

| dataset | lang | ours (this run) | official mKGQAgent (WSE 2025) | best official system |
|---|---|---|---|---|
| db26 | en | 0.333 | — | SPARQL-LLM (0.719) |

Published reference points for the non-challenge benchmarks:

- **qald9plus**: QAnswer on QALD-9-plus DBpedia test en (Perevalov et al. 2022, reference system of the QALD-9-plus paper) — F1 0.42
- **lcquad50**: Best published LC-QuAD 1.0 full test set (e.g. NSQA/SGPT era systems, F1 ~0.4-0.5; not directly comparable to the 50-question sample)

Comparison caveats: official 2025/2026 systems were evaluated on the challenge endpoints with the challenge harness; our re-runs use the public DBpedia endpoint, a free-tier routed model instead of gpt-4o, and (for LC-QuAD) a 50-question sample. Numbers are indicative, not a leaderboard submission.

## Caveats

- Queries are executed against the public `https://dbpedia.org/sparql` endpoint; gold answers may differ from those on the (unreachable) challenge endpoints due to data-version differences. `gold-failed` questions (gold query itself fails/times out) are excluded from the macro averages.
- LC-QuAD 1.0 gold queries target DBpedia 2016-04; a substantial share returns empty results on today's endpoint.
- Models are routed via OpenRouter; `openrouter/free` routes to arbitrary free models per request, so per-question quality varies by routing.

Raw per-question data: `answers.jsonl` (final queries), `traces.jsonl` (plans, tool calls, intermediate steps, feedback, token counts) in each run directory / results root.
