# Implementation plan: high-quality, self-optimizing, KB-agnostic KGQA

Companion to `docs/dataset-agnostic-agent.md` (the *what and why*); this document is the
*how*: work packages with file-level changes, acceptance criteria, and measurable
validation gates. Every gate is one `experiments/redo_experiments.py` command, so progress
is always benchmarked, never asserted.

Plan date: 2026-07-27, branch `refactor/base-agent` (HEAD `f2908a2` + uncommitted docs/redo tool).

## Status (2026-07-28)

| WP | State | Commits |
|---|---|---|
| WP0 correctness baseline | **done, gate G0 passed** | `20b8a9a` |
| WP1 endpoint injection | **done** — profiler, generic linking, registry, generic agent, endpoint-driven harness, DBLP-QuAD intake | `aae33a0`, `fe16801`, `4d5d232`, merge `3f6363e` |
| WP2 quality loop | **repair loop + answer-type gate done**; voting and ICL-block cleanup outstanding | `1a073aa` |
| WP3–WP5 | not started | — |

**Gate G0 passed.** db26, `openrouter/free`: macro F1 **0.405** over 37 scored questions of 50.
Like for like on the 21 questions the pre-WP0 run also scored, F1 went 0.333 → 0.380 while the
executable-query rate went **10/21 → 20/21**. The F1 delta rests on 3 questions and is noise at
this size; the validity doubling is the real signal. `wp1-harness` was merged once this was read.

**Gate G2 attempt 1 (2026-07-28): invalid, do not cite.** The repair-loop ablation
(1 round vs 3, paired on 10 DBLP-QuAD questions) returned a delta of +0.000 — but its
second arm hit the `openrouter/free` **daily** cap, fallback-answering its last five
questions in ~10 s each, while the first arm ran on real quota. The concurrent gate
re-run exhausted the shared quota. Nothing about the repair loop follows from it.

Three measurement notes for every later gate:

- **Never run two LLM jobs against the free key at once**, and check for runs of
  consecutive `fallback=true` answers (~10 s durations) before believing any number;
  confirm with `grep -c 429 experiments/results/logs/<newest>.log`. `--quota-wait`
  retries hourly and cannot help against a daily cap — stop the run instead, since
  `answers.jsonl` makes it resumable.

- **13 of 50 db26 gold queries fail against live DBpedia**, so a quarter of the dataset cannot be
  scored at all. Live-endpoint drift is a standing limitation of DBpedia-based benchmarks and an
  argument for the frozen-dump hosting in WP4.
- **Never score by "the query executed".** A wrong query that returns rows passes that bar; an
  ad-hoc run during WP2 reported success for a query listing arbitrary `dblp:Person` rows. Score
  against `gold_sparql` with `evaluate.py`'s metric.

`dblpquad` (2000 questions, `agent: null`) is the G1 dataset; a first 5-question sample scored
macro F1 0.114 cold-start, which is the number the ICL warm start and the WP2 features are
measured against.

**KB-agnosticism demonstrated.** With no DBLP-specific code, a cold start and no
ICL pool, the generic agent answered *"What are the titles of the papers authored by
Andreas Both?"* over `sparql.dblp.org`: it linked the name to `dblp.org/pid/07/4780`
and "authored by" to `dblp:authoredBy`, and the generated query returned 130 rows
from the live endpoint. This is the G1 pattern, one dataset early.

**Findings that change the plan:**

1. **SciQA is not a zero-infrastructure target.** `https://orkg.org/triplestore` is
   reachable but *empty* — it serves only Virtuoso system graphs (`DAV`, `virtrdf`);
   `sparql.orkg.org` does not resolve. SciQA therefore needs its Zenodo RDF dump
   hosted (WP4/Phase 3), and **UniProt (`sparql.uniprot.org`) replaces it as the
   second live G1 target**: public, maintained, expert vocabulary, and the harder
   linking case. It already profiles well (50 classes / 150 properties) and links
   correctly ("encoded by" → `up:encodedBy`, "organism" → `up:organism`).
2. **Relation linking must not rely on label search.** Property labels are camelCase
   or snake_case identifiers while users write "authored by", so a `CONTAINS` filter
   misses them. Matching against the profiled vocabulary by shared tokens fixes this
   and costs no round-trip — added in `fe16801`.
3. **Vocabulary sampling needs a cascade** (counted → declared schema → subject
   sample): counting times out on billion-triple endpoints where reading the schema
   costs milliseconds. UniProt goes from 0 to 150 properties this way.
4. **Full-text detection must require results**, not merely the absence of an error:
   QLever answers an unimplemented extension's predicate as an ordinary triple
   pattern with zero rows, which made DBLP report three mutually exclusive
   extensions as supported.
5. **Generic profiling is weak on Wikidata** — frequency-ranked sampling surfaces
   `wikiba.se/ontology#` metadata rather than `wd:Q…`/`wdt:P…` domain vocabulary.
   This is expected and is exactly what the specialized-agent override exists for;
   it also makes the generic-vs-specialized delta a real measurement for G1.

---

## 0. Success criteria (the definition of "truly")

| Property | Measurable criterion |
|---|---|
| **High quality** | On QALD-9-plus (DBpedia + Wikidata, en): meets or beats the current run baselines after WP0 (no regression), then each WP2 feature shows a positive delta in an ablation table (feature on/off, same model, same seed policy). |
| **Self-optimizing** | F1-vs-questions-seen learning curve on a held-out split rises monotonically (smoothed) as the experience pool grows from cold start; pool-frozen control stays flat. Contamination audit of the pool is clean (no test-split items). |
| **KB-agnostic** | A live SPARQL endpoint never seen by the code (DBLP-QuAD, SciQA) reaches a working F1 > fallback level with **zero code changes** — only `?endpoint=` on the request (or one `datasets.yaml` line for bookkeeping). |
| **Reproducible** | Any reported number regenerable by one printed `redo_experiments.py --yes` command. |

---

## 1. Flaw inventory (code-verified) → fix mapping

Audited 2026-07-27 against the actual sources. "WP" = work package that fixes it.

### Correctness bugs

| # | Flaw | Evidence | WP |
|---|---|---|---|
| B1 | All requests use `lang="en"` — non-English runs get English prompts *and* English ICL pool | `main.py:36-43` (`get_agent` never passes `lang`) | WP0 |
| B2 | `last_task` is a **dict** injected whole into plans and feedback prompts (`repr` of `{"en": ...}` reaches the LLM) | `llm_agent_base.py:148` (`plan.steps + [self.prompts.last_task]`), `:182` (`last_task=self.prompts.last_task`) | WP0 |
| B3 | Non-English Wikidata requests would crash to fallback: `system_prompt[self.lang]` KeyErrors (prompt dicts are en-only), swallowed by the broad `except` → silent fallback query | `prompts/wikidata.py` (en-only), `llm_agent_base.py:282,307` | WP0 |
| B4 | Agent instance cache keyed by **class** — db25/db26 share one instance; per-endpoint isolation impossible | `main.py:32-43` | WP1 |
| B5 | `_plan_step` swallows every exception and silently degrades the plan to `[last_task]` — no log, no retry | `llm_agent_base.py:149-151` | WP0 |
| B6 | EAT output parsed with `ast.literal_eval` on free-form LLM text; failure paths inconsistent (raise vs `["None"]`) | `llm_utils.py:345-367` | WP2 |

### Quality defects

| # | Flaw | Evidence | WP |
|---|---|---|---|
| Q1 | Exactly **one** feedback round, and the feedback is an untyped raw triplestore blob — no distinction syntax error / endpoint error / empty result / wrong type | `llm_agent_base.py:239-245` (router), `:172-184` | WP2 |
| Q2 | EAT step is decoration: prediction appended to chat history, never checked against the executed result | `llm_agent_base.py:186-195` | WP2 |
| Q3 | Feedback execution timeout hardcoded to 5 s — complex WDQS queries time out and produce misleading "error" feedback | `ld_utils.py:66` | WP0 |
| Q4 | e5 embeddings used **without** normalization and without the `query:`/`passage:` prefixes the model family requires — degraded ICL retrieval | `llm_agent_base.py:35` (`normalize_embeddings: False`), `:262` | WP0 |
| Q5 | Structured output on deprecated `langchain.pydantic_v1` → silent downgrade to function-calling; `hub.pull` network dependency at init | `llm_utils.py:10`, `llm_config.py:42-45` | WP0 |
| Q6 | Tool-agent system prompt is literally "You are a helpful assistant" (hub prompt / fallback) — no KG context at the step where linking and query writing happen | `llm_config.py:47-53` | WP1 |
| Q7 | `NELInput` schema tells every KG's LLM the URIs are "Wikidata URIs" | `llm_utils.py:39` | WP0 |
| Q8 | Fallback detection in the harness via string-marker matching instead of a structured flag | `run_experiment.py` `FALLBACK_MARKERS` | WP0 |
| Q9 | ICL example block: fixed k=5, no score threshold, `--- End example ---` emitted inside the loop, stray indentation in the template | `llm_agent_base.py:262-278` | WP2 |

### Architecture blockers (KB-agnosticism)

| # | Flaw | Evidence | WP |
|---|---|---|---|
| A1 | Endpoint bound at init from env var, per **class** — cannot inject per task/request | `llm_agent_base.py:100-102` | WP1 |
| A2 | Hardcoded dataset→class registry; unknown dataset → 404, no injection path | `main.py:18-30` | WP1 |
| A3 | ICL pool **mandatory** — `__init__` crashes without an offline-built FAISS index; no cold start | `llm_agent_base.py:111-120` | WP1 |
| A4 | EL/RL tools are per-KG external web services (Falcon, wbsearchentities, corporate REST) — none exists for DBLP/ORKG/Freebase/shipped KBs | `llm_utils.py:44-189` | WP1 |
| A5 | Prompts hand-written per KG ("over Wikidata", `wd:Q…` hints baked in) | `prompts/*.py` | WP1 |
| A6 | Prefixes hand-listed per KG; legacy combined default list still around | `llm_agent_wikidata.py:20-31`, `ld_utils.py:10-24` | WP1 |
| A7 | `execute()` has no per-endpoint content negotiation / User-Agent / politeness (WDQS Accept-header lesson); both error branches identical (dead code) | `ld_utils.py:60-75` | WP1 |
| A8 | Evaluation harness keys endpoints by agent name, not by dataset record | `evaluate.py` `AGENT_ENDPOINTS` | WP1 |

### Dead weight

| # | Flaw | Evidence | WP |
|---|---|---|---|
| D1 | Unused experience-selection helpers from the original repo (`find_first_correct_item` … `construct_shot`) | `llm_utils.py:191-258` | WP0 |

---

## 2. Work packages

Ordering rule: **fix before extend, measure before and after every package.**
Each WP ends with green `pytest`, a benchmark gate, and one commit (or a small series) on
`refactor/base-agent` → PR to `anbo-de`.

### WP0 — Correctness & hygiene baseline (S–M; do first)

Fixes: B1, B2, B3, B5, Q3, Q4, Q5, Q7, Q8, D1.

1. **Per-request `lang`** (B1/B3): add `lang: str = "en"` query param to `/api`; thread through
   `get_agent(dataset, lang)`; cache key becomes `(agent_class, lang)` (interim until WP1 re-keys
   by endpoint). Prompt dicts get a `.get(lang, dict["en"])` accessor helper in `LLMAgentBase`
   (`_p(prompt_dict)`) so missing languages *explicitly* fall back to English instead of crashing —
   and the fallback is logged + traced.
2. **`last_task` unwrapping** (B2): `self.prompts.last_task[self.lang]` via the same accessor at
   `llm_agent_base.py:148` and `:182`.
3. **Plan-step logging + one retry** (B5): log the exception, retry once, then degrade — and record
   `"plan_degraded": true` in the trace event.
4. **Feedback execution** (Q3/A7 first half): `execute()` gains `timeout` (default 30 s),
   Accept-header-only content negotiation, per-endpoint `User-Agent`, and a **typed result**
   `{status: ok|syntax_error|endpoint_error|timeout|empty, data|message}` — WP2's typed repair
   loop builds on this. Collapse the duplicate error branches.
5. **Embeddings** (Q4): `normalize_embeddings: True` + e5 `query:`/`passage:` prefixes at index
   build and retrieval. Requires rebuilding the three FAISS pools with
   `build_experience_pool.py` — do it in this WP and A/B a 25-question sample (old vs new
   retrieval) to confirm no surprise.
6. **Pydantic v2 + local agent prompt** (Q5): migrate `Plan`/`NELInput`/`RELInput` to
   `pydantic.BaseModel`; make the local `ChatPromptTemplate` the primary (drop `hub.pull` to an
   opt-in env flag). Fix `NELInput` wording to "Knowledge Graph URIs" (Q7).
7. **Structured fallback** (Q8): API response gains `"fallback": true|false`;
   `run_experiment.py` reads the flag; keep markers only as legacy fallback for old runs.
8. Delete D1 dead code; keep `git log` as the archive.

**Tests:** unit tests for the lang accessor (missing-lang fallback), typed `execute()` results
(mocked endpoint), pydantic v2 schemas, fallback flag.
**Gate G0:** `redo_experiments.py --datasets qald9plus_wd,db26 --langs en --yes` — F1 within
noise of the existing baseline runs (this WP must not change semantics, only correctness of
plumbing); plus a 10-question `--limit 10 --langs de` smoke on qald9plus_wd proving German
questions now retrieve from the German pool with a logged en-prompt fallback (not a crash).

### WP1 — Endpoint injection & the generic agent (M–L; the KB-agnostic core)

Fixes: B4, A1–A8, Q6. Implements design doc §3.1–3.2.

1. **Request-scoped binding**: `LLMAgentBase.__init__` takes `endpoint`, `lang`; the env-var/class
   defaults become mere defaults. `main.py` replaces `DATASET_AGENT_CLASSES` with a
   `data/datasets.yaml` loader (id → endpoint, agent override, ICL pool, politeness, lang hints);
   unknown dataset **with** `?endpoint=` → `LLMAgentGeneric`. Instance cache keyed by
   `(endpoint, lang)`. 404 only when neither registry entry nor endpoint param exists.
2. **KG profiler** `services/kg_profile.py`: bounded probe (≤60 s, per-step timeouts, graceful
   degradation), cached at `data/kg-profiles/<sha1(endpoint)>.json`:
   engine/full-text detection (`bif:contains`, `text:query`, `bds:search`, `ql:contains-word`),
   VoID/service description, top classes/properties with labels, label-property harvest,
   namespace→prefix generation, dialect notes. CLI entry (`python -m services.kg_profile <url>`)
   for offline warm-up; otherwise runs lazily on first request.
3. **Generic prompt template** `prompts/generic.py`: one module rendering
   `{kg_label, prefix_block, class_samples, property_samples, uri_conventions, tool_docs}` from
   the profile; existing per-KG modules stay as registry-selected overrides. The tool-calling
   agent's system prompt (Q6) is rendered from the same profile — no more "helpful assistant".
4. **Generic EL/RL tools** `services/kg_tools.py`: `kg_search_entity` / `kg_search_property`
   closures bound to the endpoint — full-text extension when detected, else
   `CONTAINS`/`REGEX` over harvested label properties with LIMIT and lang-tag handling.
   Specialized linkers (Falcon, wbsearchentities, corporate) remain per-registry overrides.
5. **Optional ICL** (A3): `icl_pool=None` → skip retrieval, render profile-derived example
   patterns instead; `build_experience_pool.py --dataset <prepared.json>` one-command build when
   a train split exists.
6. **Harness**: `prepare_datasets.py` schema gains `endpoint` (+ optional `train_split`);
   `evaluate.py` resolves the endpoint from the dataset record (drop `AGENT_ENDPOINTS`);
   `preflight.py` iterates `datasets.yaml`; `run_experiment.py` passes `endpoint`/`lang` through.
   `redo_experiments.py` needs nothing — it discovers prepared datasets.

**Tests:** registry loader, profiler against a recorded fixture + live WDQS smoke, generic tools
against a tiny local Fuseki fixture (docker or rdflib-served), cache keying, cold-start path.
**Gate G1 (the KB-agnostic proof):** converters for DBLP-QuAD and the SIB UniProt example
queries (they are also WP4 items, pulled forward); then
`redo_experiments.py --datasets dblpquad,uniprot --langs en --limit 50 --yes` with **no
KG-specific code for either**. Success = F1 meaningfully above fallback level and a written
comparison against published baselines. (SciQA was the original second target; its public
endpoint turned out to be empty — see Status above — so it moves to WP4 once its dump is
hosted.) Then an LC-QuAD 2.0 (Wikidata) 100-question sample to confirm the generic path also
works where a specialized path exists (delta generic vs specialized = the value of specialized
linkers, a paper table in itself).

### WP2 — Quality loop (M; makes "high-quality" true)

Fixes: Q1, Q2, Q9, B6. Implements design doc §3.4.

1. **Typed multi-round repair loop** (Q1): `PlanExecute` gains `feedback_rounds: int` and
   `last_error_type: str`; `_feedback_router` allows up to `N=3` rounds (config), terminating
   early on `status == ok` + non-empty + EAT-compatible. Each `execute()` status maps to a
   targeted critique template (syntax → show parser message; empty → question the property
   direction/pattern, suggest label-based fuzzing; timeout → simplify; type mismatch → cast/fix
   projection). Templates live in the (generic) prompt module.
2. **EAT as validation gate** (Q2/B6): replace the free-form EAT call with
   `with_structured_output` (pydantic v2 model); after execution, compare result
   datatype/URI-ness against prediction (reuse `KNOWN_EAT_MAPPINGS`); mismatch with
   confidence ≥ τ (default 0.8) triggers one repair round with a type-specific critique.
3. **ICL block cleanup** (Q9): fix the loop/format artifacts, add a retrieval score floor,
   dedupe identical queries, cap by token budget rather than fixed k.
4. **Cost-gated agreement voting**: for questions still failing after the loop, sample k=3
   generations (temperature > 0), execute all, majority result set wins; enabled by
   env flag / registry, **off** by default, always on in "quality" runs.

**Tests:** router state machine unit tests (every error type × round count), EAT comparison
matrix, voting tie-breaks.
**Gate G2 (ablation table):** on qald9plus_wd en (136 q) and db26 en, run the 2×2×2 grid
{repair loop on/off} × {EAT gate on/off} × {voting on/off} with `--run-prefix abl_*`. Deliver
`make_report.py` extended with an ablation section. Acceptance: repair loop shows a positive
F1 delta; every feature's cost (tokens, wall-clock) is reported next to its delta.

### WP3 — Self-optimizing experience pool (M; makes "self-optimizing" true)

Implements design doc §3.3.

1. **`services/experience_pool.py`**: per-endpoint pool object wrapping FAISS + JSON sidecar;
   `add(question, query, provenance, confidence, question_id)` via `FAISS.add_texts`
   (incremental, no rebuild); provenance ∈ {train, self, distilled}; atomic writes.
2. **Online growth**: after the repair loop ends with a *validated* query (executes, non-empty,
   EAT-compatible), add it with provenance `self`. **Contamination guard**: never add when
   `question_id` belongs to the split under evaluation; `POOL_FREEZE=1` (and
   `redo_experiments.py --pool-freeze`) disables all writes for clean benchmark runs.
3. **Distillation**: `experiments/distill_pool.py` promotes F1 = 1.0 items from `evaluate.py`
   outputs into the pool (provenance `distilled`), idempotent by question id.
4. **Cross-KG skeleton transfer**: URI-anonymized query skeletons (replace URIs with typed
   slots) retrievable across endpoints for cold starts; retrieval order: own pool → skeletons.
   This is the publishable novelty — keep it behind a flag for clean ablation.
5. **Audit tooling**: `experiments/audit_pool.py` prints pool composition by provenance and
   verifies the contamination guard against all prepared test splits.

**Tests:** guard (attempt to add a test-split id → refused + logged), incremental add + reload,
skeleton anonymizer round-trip, freeze flag.
**Gate G3 (learning curves):** split qald9plus_wd into stream/held-out; run the stream with
growth enabled, evaluating the held-out slice every 25 questions; control run with
`--pool-freeze`. Deliver F1-vs-questions-seen plot in the report. Acceptance: growing pool
curve ends above the frozen control; `audit_pool.py` clean. Repeat on DBLP-QuAD from **cold
start** (no train split) — the strongest self-optimization demonstration.

### WP4 — Dataset intake at scale & heavy backends (L; parallelizable per family)

Implements design doc §4/§2; independent of WP2/WP3 once WP1 lands.

1. Converters in `prepare_datasets.py` (one PR per family): QALD-JSON generic (QALD-9/-10,
   RuBQ), LC-QuAD 2.0, GrailQA/WebQSP/CWQ (Freebase `ns:` passthrough), NSpM token decoder
   (DBNQA, Monument), SIB Turtle-comment extractor, Spider4SPARQL CSV with **per-question
   endpoint** field (exercises the WP1 cache design), KQA Pro (`kqapro_to_rdf.py`).
2. `experiments/kg-hosting/`: docker-compose recipes — Virtuoso + Freebase-2015 dump
   (GrailQA/WebQSP/CWQ/CFQ), Fuseki bulk loader for shipped KBs (BESTIARY, QALD-4 biomed,
   RuBQ sample, Spider4SPARQL's 166 KGs), each with a preflight probe.
3. Federated queries (SIB/Bio-SODA): profile lists federation partners; shipped example
   queries harvested as ICL seeds (provenance `train`).

**Gate G4:** DynBench coverage table in the report — for each of the 23 datasets: converter ✓,
endpoint live ✓, 25-question pilot F1. Not all pilots must be *good*; they must *run*.

### WP5 — Continuous evaluation & research outputs (ongoing)

1. `make_report.py`: ablation section (WP2), learning curves (WP3), coverage table (WP4),
   cost columns (tokens, latency) everywhere.
2. Trace mining: cluster `traces.jsonl` plans by outcome per KG family; feed winning plan
   skeletons into the planner prompt per profile — the second self-optimization loop
   (prompt-level, complements the pool). Flag-gated, ablated like everything else.
3. Paper artifacts: the G1 zero-config table, G2 ablations, G3 curves, and the generic-vs-
   specialized-linker delta are the core result set for the KB-agnostic publication.

---

## 3. Sequencing & effort

```
WP0 ──► WP1 ──► WP2 ──► WP3 ──► (research results)
              └─► WP4 (per-family, parallel to WP2/WP3)
WP5 accrues after every gate
```

| WP | Size | Sessions (est.) | Gate command sketch |
|---|---|---|---|
| WP0 | S–M | 1–2 | `redo_experiments.py --datasets qald9plus_wd,db26 --langs en --yes` |
| WP1 | M–L | 2–4 | `... --datasets dblpquad,sciqa --limit 50 --yes` |
| WP2 | M | 2–3 | `... --run-prefix abl_<feature> ...` (2×2×2 grid) |
| WP3 | M | 2–3 | stream/held-out curve runs + `audit_pool.py` |
| WP4 | L | per family | 25-q pilot per dataset |

Free-tier model latency (observed 20–30 min/question at night) makes gates the wall-clock
bottleneck, not coding: schedule gate runs overnight via `redo_experiments.py` (quota-aware
resume already handles aborts), analyze in the morning.

## 4. Risks (delta to design doc §7)

- **G0 must be boring.** WP0 changes retrieval (e5 fix) and feedback plumbing; if G0 moves F1
  noticeably, stop and bisect before building on it — the e5 rebuild is the likely cause and
  has its own A/B check inside WP0.
- **Profiler on huge endpoints** (WDQS, UniProt): every probe step individually time-capped;
  a partial profile (prefixes only) must still produce a working generic agent.
- **Generic linking quality** is the biggest open research risk (expert vocabularies); the
  G1 DBLP/SciQA numbers tell us early how big, and SIB example-query seeding (WP4.3) is the
  planned mitigation.
- **Contamination discipline** from WP3 on: every published number states pool provenance and
  freeze status; `audit_pool.py` output attached to every report.
- **Licenses**: WebQSP (MSR-LA) and LC-QuAD 1.0 (GPL-3.0) pools stay local, provenance
  documented (design doc §7).
