# Text2SPARQL experiments in workspace /data/git/WSE-research/text2sparql-agent

Executable task plan for evaluating mKGQAgent (this repository) following the process described in
the paper (https://ceur-ws.org/Vol-4094/paper6.pdf, preprint: https://arxiv.org/html/2507.16971v1).
All open decisions were resolved on 2026-07-08 (see "Locked decisions"); after the prerequisites
below are fulfilled, tasks T1–T6 can run fully automatically in order.

## Locked decisions (2026-07-08)

| # | Decision | Choice |
|---|----------|--------|
| D1 | DBpedia SPARQL endpoint (agent feedback step + evaluation) | Public `https://dbpedia.org/sparql` (verified reachable). Endpoint becomes configurable via `.env` (`DBPEDIA_SPARQL_ENDPOINT`); the paper's internal endpoint `http://141.57.8.18:40201/dbpedia/sparql` is unreachable from this machine. |
| D2 | LLM access | OpenRouter, model `openrouter/free` (verified: valid ID, supports tool calling + structured output). Key from an account with ≥ $10 lifetime credit → 1000 free-model requests/day, 20 req/min. Fallback ladder if `openrouter/free` fails the pilot (2026-07-08, user: cheap fallback only): 1. `qwen/qwen3-next-80b-a3b-instruct:free` (curated free, tool-capable), 2. `openai/gpt-5-nano` (very cheap paid: $0.05/M in, $0.40/M out; full scope ≈ $3). Note: `openrouter/free` routes to arbitrary free models incl. unsuitable special-purpose ones (observed: a content-safety classifier) — this is what the pilot gate catches. |
| D3 | Dataset scope | TEXT2SPARQL 2025 (DB25, CK25) + 2026 (DB26, CK26) + QALD-9-plus test DBpedia + LC-QuAD 1.0 test, the latter limited to **50 randomly sampled questions** (fixed seed 42; user decision 2026-07-08). No Wikidata datasets (agent has no Wikidata support). |
| D4 | Run scale | 10-question English pilot per dataset first; on success automatically continue with full multilingual runs (languages per dataset, see T3). |

Known constraint: the corporate NEL service (`CORPORATE_SERVICE_BASE_URL`, default `http://141.57.8.18:9199`)
is unreachable without VPN. CK25/CK26 datasets are **prepared** (T2) but their runs are **optional** and
only executed if the service is reachable at run time (preflight-checked, otherwise skipped with a note
in the report). All T3 result collection targets the DBpedia-related datasets, as originally specified.

## Prerequisites (manual, one-time — the only steps requiring the user)

* [x] P1: OpenRouter key available in `.env` — verified 2026-07-08: it was stored as `OPENAI_API_KEY` (value is an `sk-or-…` OpenRouter key) and has been mirrored to `OPENROUTER_API_KEY`; key is valid, account is **not** free-tier (→ 1000 free-model requests/day), key spend limit $50.
* [ ] P2 (optional): Connect VPN so `141.57.8.18` is reachable **only if** corporate (CK25/CK26) runs are wanted.

## Ground rules for automatic execution

- Every run writes to `experiments/results/<run-id>/` (run-id = `<dataset>_<lang>_<model>_<date>`):
  `config.json` (snapshot of all settings), `traces.jsonl` (per question: plan, tool calls,
  intermediate steps, feedback, final SPARQL, timings, token usage), `answers.json`, logs.
- All runners are **resumable** (per-question checkpointing) and **rate-limit aware**
  (respect 20 req/min; exponential backoff on HTTP 429). Long runs may span days — that is expected.
- Git policy (user decision 2026-07-08): **commit after each milestone, never push.**
- Estimated volume (~6–10 LLM calls/question): DB25 (100 q × en,es) + DB26 (50 q × en,es) +
  QALD-9-plus test (~150 q × en,de,ru) + LC-QuAD 1.0 sample (50 q × en) ≈ 800 question-runs
  ≈ 5k–8k LLM requests ≈ 5–8 days at the 1000/day free quota. Falling back to `openai/gpt-5-nano`
  removes the quota wall at ≈ $3 total.

## Tasks

* [x] T1: As a researcher, I want to start the text2sparql-agent with my locally defined configuration (`.env`). _(done 2026-07-08; note: port 8000 is occupied by an unrelated app on this machine — the service runs on port 8001)_
  * [x] T1.1: Make hardcoded settings configurable via environment variables (keeping current values as defaults): `LLM_MODEL_NAME` (default `gpt-4o-2024-05-13`), `LLM_BASE_URL` (for OpenRouter: `https://openrouter.ai/api/v1`), `LLM_FALLBACK_MODEL`, `DBPEDIA_SPARQL_ENDPOINT` in `services/llm_agent_dbpedia.py`, `services/llm_agent_corporate.py`. Add `.env` loading (python-dotenv) to `main.py`.
  * [x] T1.2: Extend `.env` (untracked; add `.env.example` to the repo) with: `OPENROUTER_API_KEY`, `LLM_MODEL_NAME=openrouter/free`, `LLM_BASE_URL=https://openrouter.ai/api/v1`, `LLM_FALLBACK_MODEL=openrouter/auto`, `DBPEDIA_SPARQL_ENDPOINT=https://dbpedia.org/sparql`, `CORPORATE_SERVICE_BASE_URL=http://141.57.8.18:9199`.
  * [x] T1.3: Create venv (Python ≥ 3.10 — 3.11.13 available), `pip install -r requirements.txt`, pre-download `intfloat/multilingual-e5-large`.
  * [x] T1.4: Write `experiments/preflight.py`: checks .env keys present, one smoke LLM call through the configured model, DBpedia endpoint reachable, Falcon 2.0 API (`https://labs.tib.eu/falcon/falcon2/api`) reachable, corporate NEL reachable (warn-only).
  * [x] T1.5: Start the service (`uvicorn main:app`), smoke test: `GET /api?question=What is the capital of France?&dataset=https://text2sparql.aksw.org/2025/dbpedia/` returns syntactically valid SPARQL.
  * Acceptance: preflight green (corporate check may warn); smoke test returns a parseable `SELECT`/`ASK` query that is not the hardcoded fallback `SELECT ?s ?p ?o … LIMIT 10`.

* [x] T2: As a researcher, I want the datasets and the experiment harness prepared locally. _(done 2026-07-08; CK25 questions come from https://github.com/eccenca/ck25-dataset, not the AKSW repo; dry-run acceptance passed for the four DBpedia-related sets, corporate sets prepared but not runnable without VPN)_
  * [x] T2.1: Download question sets into `data/evaluation/`:
    - DB25 (100 q, en/es) + CK25: `https://raw.githubusercontent.com/AKSW/text2sparql.aksw.org/2025/docs/benchmark/questions_db25.yaml` / `questions_ck25.yaml`
    - DB26 (50 q, en/es): `.../2026/docs/results/db26/questions_db26.yml` (dataset id `https://text2sparql.aksw.org/2026/dbpedia/`)
    - CK26 (50 q, en/de): `.../2026/docs/results/ck26/questions_ck26.yml` (dataset id `https://text2sparql.aksw.org/2026/corporate/`)
    - QALD-9-plus test DBpedia (~150 q, multilingual incl. en/de/ru): `https://github.com/KGQA/QALD_9_plus` (`data/qald_9_plus_test_dbpedia.json`)
    - LC-QuAD 1.0 test (en): `https://github.com/AskNowQA/LC-QuAD` (`test-data.json`), downsampled to 50 random questions (seed 42)
  * [x] T2.2: Convert all sets to the TEXT2SPARQL YAML question format (like `data/evaluation/dbpedia.yaml`), keeping gold SPARQL and per-language question texts.
  * [x] T2.3: Register the 2026 dataset IDs in `main.py` `KNOWN_DATASETS` (DB26 → DBpedia agent, CK26 → corporate agent); route QALD-9-plus and LC-QuAD questions through the DBpedia agent.
  * [x] T2.4: Add trace logging to the agents: per request append plan, intermediate steps, feedback, final query, timings, token usage to the file named by env `EXP_TRACE_FILE` (JSONL; disabled when unset).
  * [x] T2.5: Build `experiments/run_experiment.py`: iterates dataset × language, queries the running service via `GET /api` (protocol-compatible with the official `text2sparql-client`), checkpoints after every question, resumes on restart, backs off on 429/5xx.
  * [x] T2.6: Build `experiments/evaluate.py`: executes gold and generated queries against `DBPEDIA_SPARQL_ENDPOINT` (throttled), compares result sets, computes per-question precision/recall/F1 and macro averages (challenge metric), plus a syntactic-validity flag per query.
  * Acceptance: dry run of 2 questions per dataset completes end-to-end (run → trace → evaluate) without manual intervention; question counts verified (DB25=100, DB26=50, CK26=50, QALD-9-plus≈150, LC-QuAD=1000).

* [ ] T3: As a researcher, I want to collect the results for all DBpedia-related experiments using `openrouter/free`, with all intermediate information stored, and a markdown report.
  * [x] T3.1 (passed 2026-07-08 with `openrouter/free`: valid non-fallback per dataset — db26 9/10, db25 9/10, qald9plus 8/10, lcquad50 8/10; all 40 generated queries executable; no fallback model needed): Pilot: 10 English questions each from DB25, DB26, QALD-9-plus, LC-QuAD-50 with `openrouter/free`. Pass criterion: ≥ 8/10 syntactically valid non-fallback queries per dataset. On failure: repeat the pilot with the next model on the fallback ladder (D2): `qwen/qwen3-next-80b-a3b-instruct:free`, then `openai/gpt-5-nano`.
  * [ ] T3.2: Full runs with the pilot-passing model, in this order (fastest feedback first): DB26 (en, es) → DB25 (en, es) → QALD-9-plus test (en, de, ru) → LC-QuAD-50 (en); background, resumable.
  * [ ] T3.3: Optional (skipped automatically if NEL service unreachable): CK25/CK26 runs (en + de).
  * [ ] T3.4: Evaluate all runs with `experiments/evaluate.py`.
  * [ ] T3.5: Generate `experiments/results/report.md`: table of macro P/R/F1 per dataset × language × model, runtime, request counts, failure/fallback counts, links to raw traces.
  * Acceptance: every completed run has `config.json` + full `traces.jsonl` + evaluation scores; report renders with no empty cells for completed runs; skipped runs are listed with reasons.

* [ ] T4: As a researcher, I want to compare my results with the best known results.
  * Comparison sources (all verified available):
    - TEXT2SPARQL 2025: own published scores (mKGQAgent, challenge winner) from the paper / CEUR Vol-4094 proceedings.
    - TEXT2SPARQL 2026: official results at `https://text2sparql.aksw.org/latest/results/` — 8 systems; best: SPARQL-LLM (F1 0.750 on DB26, 0.832 on CK26); per-system raw answers in `github.com/AKSW/text2sparql.aksw.org` branch `2026` under `docs/results/{db26,ck26}/<SYSTEM>/`.
    - QALD-9-plus and LC-QuAD 1.0: published results from the KGQA leaderboard (`https://github.com/KGQA/leaderboard`) and the corresponding papers.
  * Output: extend `report.md` with comparison tables and explicit caveats (public endpoint vs. challenge endpoint data version; free-tier model vs. gpt-4o in the paper; 2026 systems evaluated on the official endpoint).
  * Acceptance: for every dataset we ran, the report shows our score next to at least the best published score and the paper's own 2025 score where applicable.

* [ ] T5: As a researcher, I want an error analysis identifying the flaws of the current approach.
  * Method: automatic classification over `traces.jsonl` + evaluation output into categories: (a) invalid SPARQL syntax, (b) empty result set, (c) entity-linking miss (gold URIs vs. URIs proposed by Falcon/NEL in the traces), (d) wrong query structure (compare against the `features`/`classes`/`properties` annotations in the DB26/CK26 gold data), (e) endpoint/timeout/rate-limit failure, (f) fallback-query cases (swallowed exceptions), plus per-language deltas (en vs. es/de/ru).
  * Output: `experiments/results/error_analysis.md` with category distribution per dataset, ≥ 3 concrete example traces per major category, and a ranked list of the most frequent failure causes.
  * Acceptance: every failed question (F1 < 1) is assigned ≥ 1 category; document renders standalone.

* [ ] T6: As a researcher, I want a ranked list of possible optimizations (process, source code, parameters).
  * Grounding: each proposal must cite T5 evidence (category + frequency). Candidate areas already known: silent exception handling returning the fallback query (masks failures, `services/llm_agent_dbpedia.py:235`), hardcoded model/endpoint (fixed in T1), single feedback iteration, `return_N=5` ICL examples, temperature, embedding model, plan-step robustness, entity-linking candidate ranking.
  * Output: `experiments/results/optimizations.md` — table ranked by expected impact (est. F1 gain, affected question share) × implementation effort, with rationale per row.
  * Acceptance: ≥ 10 proposals, each linked to T5 evidence or a concrete code location; top 3 have an implementation sketch.
