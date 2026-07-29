# Running the experiments

Every benchmark is a single command. The scripts live in `experiments/runs/` and handle the
service, the model lease, tracing, evaluation and the report; nothing else has to be prepared.

```bash
experiments/runs/run_db26.sh            # one dataset
LIMIT=10 experiments/runs/run_all.sh    # a quick pass over all of them
```

Results land in `experiments/results/<prefix>_<dataset>_<lang>_<model>/` and are aggregated into
`experiments/results/report.md`.

---

## 1. Configure a backend once

The agent talks to any OpenAI-compatible endpoint. Set three variables — in the shell, in the
repository's `.env`, or in the workspace `.env` (which is outside the repo and therefore the right
place for a token):

```bash
LLM_BASE_URL=<proxy>/gpu01/v1              # HTWK GPU server via the public proxy
LLM_API_KEY=<token>                        # ssh gpu01 ~/vllm-manager/scripts/generate-token.sh
LLM_MODEL_NAME=Qwen/Qwen2.5-14B-Instruct
```

An **already-exported variable always wins** over both `.env` files, so a single run can be pointed
somewhere else without editing anything:

```bash
MODEL=Qwen/Qwen2.5-32B-Instruct experiments/runs/run_db26.sh
```

Tokens are **per server**: a token for h200 returns 403 on gpu01. The GPU servers are reachable
through the public proxy without the VPN; see `docs/architecture.md` §9 for the capacities of each.

Check the whole configuration before a long run:

```bash
.venv/bin/python experiments/preflight.py
```

It verifies the endpoint actually serves the configured model, every SPARQL endpoint in the
registry, and the linking services.

## 2. The datasets

| Script | Dataset | Questions | Languages (default) | Knowledge graph |
|---|---|---|---|---|
| `run_db25.sh` | TEXT2SPARQL 2025 DBpedia | 100 | en, es | DBpedia |
| `run_db26.sh` | TEXT2SPARQL 2026 DBpedia | 50 | en, es | DBpedia |
| `run_ck25.sh` | TEXT2SPARQL 2025 corporate | 50 | en | corporate (**VPN**) |
| `run_ck26.sh` | TEXT2SPARQL 2026 corporate | 50 | de, en | corporate (**VPN**) |
| `run_lcquad50.sh` | LC-QuAD 1.0 sample (seed 42) | 50 | en | DBpedia |
| `run_qald9plus.sh` | QALD-9-plus | 150 | en, de | DBpedia |
| `run_qald9plus_wd.sh` | QALD-9-plus | 136 | en, de | Wikidata |
| `run_dblpquad.sh` | DBLP-QuAD | 2000 | en | DBLP (**generic agent**) |
| `run_all.sh` | all of the above, in sequence | — | — | — |

`qald9plus` and `qald9plus_wd` also carry `ba, be, es, fr, hy, lt, ru, uk`; the scripts default to
`en,de` because a full ten-language sweep is 1360 questions. Pick others with `LANGS`.

`dblpquad` is served by the **generic agent** — nothing in this repository is DBLP-specific, so it
is the measurement of knowledge-base-agnostic behaviour. Use `LIMIT` unless you intend to run all
2000 questions.

Registered but not yet runnable: `urn:kgqa:uniprot` has an endpoint in `data/datasets.yaml` but no
question set. Adding one means writing a converter in `experiments/prepare_datasets.py` (the SIB
`sparql-examples` corpus is the intended source) — see `docs/implementation-plan.md`, WP4.

## 3. Knobs

All are environment variables; none require editing a file.

| Variable | Default | Effect |
|---|---|---|
| `LIMIT` | all | First N questions only. The fastest way to smoke-test a change. |
| `LANGS` | per dataset | Comma-separated language codes, e.g. `LANGS=en,de,ru`. |
| `MODEL` | from env/`.env` | Override the model for this run. |
| `RUN_PREFIX` | `run` (`all` for `run_all.sh`) | Names the result directory; use it to keep experiments apart. |
| `LIMIT`/`TIMEOUT` | `2400` | Per-question HTTP timeout in seconds. |
| `DRY_RUN=1` | off | Print the command that would run, and stop. |
| `SKIP_PREFLIGHT=1` | off | Skip the pre-run checks. |
| `KEEP_SERVICE=1` | off | Reuse a running service instead of restarting it (see below). |
| `LEASE_TTL` | `5400` | Seconds to hold the model lease. |
| `SKIP` / `ORDER` | — | `run_all.sh` only: skip datasets, or set the order. |

```bash
LIMIT=25 LANGS=en RUN_PREFIX=pilot experiments/runs/run_qald9plus_wd.sh
DRY_RUN=1 experiments/runs/run_all.sh
SKIP='ck25 ck26' experiments/runs/run_all.sh      # when the VPN is down
```

## 4. What the scripts do for you

Each guard exists because its absence once produced a wrong number.

- **One experiment at a time.** A lock file refuses a second run. Two runs sharing one backend
  exhaust its quota or its GPU and corrupt each other: an ablation once had its second arm
  fallback-answer five questions and report a difference that measured nothing.
- **A fresh service.** A running service keeps the *code* it was started with, so reusing one after
  an edit measures the old code — indistinguishable from a real result. The service is restarted
  unless `KEEP_SERVICE=1`. `run_all.sh` restarts once and then reuses, since a restart costs about
  two minutes of model loading.
- **A model lease.** The vLLM manager evicts by LRU, so without a lease another user's model load
  can evict yours mid-run. Acquired before the run and released on exit, including on failure.
- **Tracing.** `EXP_TRACE_FILE` is set before the service starts — it has no effect afterwards, and
  the first overnight runs produced no traces at all because of that.
- **Evaluation and reporting.** Each run is scored and `report.md` regenerated; no separate step.

Runs are **resumable**. `answers.jsonl` checkpoints every question, and re-running the same script
skips what already succeeded, so stopping a run costs nothing.

## 5. Reading the results

```bash
cat experiments/results/report.md
jq .summary experiments/results/<run-id>/evaluation.json
```

`macro_f1` is the challenge metric: precision/recall/F1 over result sets, macro-averaged. Also
worth reading: `n_valid` (queries that executed), `n_fallback` (generation failed entirely), and
`n_gold_failed` (the *gold* query failed — 13 of 50 db26 gold queries currently fail against live
DBpedia, so a quarter of that dataset cannot be scored at all).

> **A query that executes is not a correct answer.** A wrong query returning rows passes that bar.
> Only `macro_f1` against `gold_sparql` means anything.

## 6. When a run looks wrong

| Symptom | Cause | Fix |
|---|---|---|
| Every question `fallback=true`, ~10 s each | Backend quota exhausted, or the endpoint rejects the request | Check `grep -c 429 experiments/results/logs/<newest>.log`; a *daily* cap will not clear by retrying |
| Every question `fallback=true`, normal duration | Tool calling unavailable on the endpoint | vLLM needs `--enable-auto-tool-choice --tool-call-parser hermes`; the agent is a tool-calling agent and cannot work without it |
| Results unchanged after editing the agent | A reused service is running the old code | Do not pass `KEEP_SERVICE=1`, or `pkill -f 'uvicorn main:app'` |
| `503 model_startup_failed` | The manager could not start vLLM | `journalctl --user -u vllm-manager -n 200` on the server |
| A quarter of questions unscored | Gold queries failing against a live endpoint | Expected on DBpedia; see `n_gold_failed` |
| Refuses to start, "another experiment is running" | The lock is held | Wait, or remove `/tmp/text2sparql-experiment.lock` if the run is really dead |

## 7. Adding a dataset

1. Add a converter to `experiments/prepare_datasets.py` producing the unified schema — `endpoint`
   and a nullable `agent` (null means the generic agent serves it) — and run it.
2. Register the dataset id in `data/datasets.yaml`.
3. Copy an existing script in `experiments/runs/`; it is two lines.
4. Optionally build an in-context pool from the **train** split (never the split being evaluated):

```bash
.venv/bin/python experiments/build_experience_pool.py \
    --from-prepared data/evaluation/prepared/<train>.json --name <kg>_train --lang en
```
