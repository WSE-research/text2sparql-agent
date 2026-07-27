# Toward a dataset-agnostic mKGQAgent

**Goal.** Run the agent against *any* KGQA dataset — concretely the 23 datasets collected in
`~/Dropbox/Claude-workspaces/ideas/dynbench-datasets/datasets-ranked.md` — by **injecting the
dataset's SPARQL endpoint at the beginning of the task**, with offline preparation reduced to
the unavoidable minimum, while raising answer quality along the research agenda of a
high-quality, **self-optimizing, knowledge-base-agnostic** question-answering system.

Analysis date: 2026-07-27, branch `refactor/base-agent` (HEAD `f2908a2`).

---

## 1. What is KG-specific today — inventory

The `refactor/base-agent` work already isolated the KG-specific surface into declarative class
attributes on `LLMAgentBase` subclasses. That is the right shape, but every attribute is still
**bound at import/instantiation time**, not at task time:

| # | Component | Where | Today | Blocks endpoint injection? |
|---|-----------|-------|-------|---------------------------|
| 1 | Dataset-id → agent registry | `main.py` `DATASET_AGENT_CLASSES` | hardcoded dict, unknown ids → 404 | **Yes** — the API cannot accept a new KG without a code change |
| 2 | SPARQL endpoint | `endpoint_env_var` / `default_sparql_endpoint`, read in `__init__`; used in `_feedback_step` | one endpoint per agent *class*, fixed per process | **Yes** — core of the request |
| 3 | Entity/relation linking tools | `services/llm_utils.py`: Falcon (DBpedia), `wbsearchentities` (Wikidata), corporate REST service | external per-KG web services | **Yes** — no such service exists for DBLP, ORKG, Freebase-2015, UniProt, shipped toy KGs, … |
| 4 | Prompts | `prompts/{dbpedia,corporate,wikidata}.py` | hand-written per KG (URI conventions, "over Wikidata", `wd:Q…` hints) | **Yes** — need a KG-parameterized template |
| 5 | SPARQL prefixes | `sparql_prefixes` class attr, injected by `post_process` | hand-listed per KG | **Yes** — must be derived from the KG |
| 6 | ICL experience pool | `icl_dataset_template` + FAISS index in `data/experience-pool/`, built offline by `build_experience_pool.py` | per-dataset train split, mandatory (`__init__` fails without it) | **Yes** — mandatory offline artifact; no cold-start path |
| 7 | Expected-answer-type step | `use_eat_step` | generic RDF datatypes | No — already KG-agnostic |
| 8 | Fallback query | `fallback_query` + `FALLBACK_MARKERS` in `run_experiment.py` | per KG, markers duplicated in the harness | Minor |
| 9 | Evaluation harness | `prepare_datasets.py` (3 format converters), `evaluate.py` `AGENT_ENDPOINTS` (3 agents), `preflight.py` per-KG checks, `run_full.sh` RUNS list | agent-name-keyed endpoints | **Yes** — endpoint must come from the dataset record, not from the agent name |

Two latent defects found while auditing, both relevant to quality:

- **Language bug:** `main.py:get_agent()` instantiates agents with the default `lang="en"`.
  All non-English runs (qald9plus de/ru, …) therefore used the **English prompts and the English
  ICL pool**. Language must become a per-request property.
- **Instance sharing:** one instance per agent *class* means db25/db26 share state; with injected
  endpoints the cache key must become the endpoint (or dataset id), not the class.

---

## 2. What the DynBench collection actually demands

Grouping the 23 datasets by KG backend shows six situations the agent must handle:

| KG family | Datasets | Endpoint situation | Gap for us |
|---|---|---|---|
| **Wikidata (live)** | LC-QuAD 2.0 (wd), QALD-9-plus, QALD-10, RuBQ 1.0/2.0, MCWQ | public WDQS, supported today | format converters only; MCWQ has entity placeholders (M0…) |
| **DBpedia (live + old dumps)** | LC-QuAD 1.0/2.0 (db), QALD-9, VQuAnDa, ParaQA, DBNQA, Monument | public endpoint supported; gold queries target 2016-04/2016-10 dumps | dump-hosting for faithful gold results (drift already visible in lcquad50 runs); DBNQA/Monument ship SPARQL in NSpM token encoding → decoder needed |
| **Freebase 2015 (dead)** | GrailQA, WebQSP, ComplexWebQuestions, CFQ | none public and none will come — self-hosted Virtuoso from the 2015 dump | KG hosting recipe (offline, unavoidable); linking must work *through the endpoint* (no external EL API exists) |
| **Scholarly (live)** | DBLP-QuAD (`sparql.dblp.org`, QLever), SciQA (ORKG) | public, maintained | pure endpoint injection test case — nothing KG-specific exists in our code, ideal first target |
| **Self-contained shipped KBs** | KQA Pro (`kb.json`), Spider4SPARQL (166 KGs!), BESTIARY, QALD-4 Biomedical (dumps in repo), RuBQ triple sample | must be hosted locally (Fuseki/Virtuoso container) | one-command hosting recipe; KQA Pro needs `kb.json` → RDF conversion; **Spider4SPARQL needs a *per-question* endpoint** — the strongest argument that injection must be request-scoped, not process-scoped |
| **Life-science / EU-projects (live, federated)** | SIB sparql-examples (UniProt, neXtProt, Rhea, Bgee, OMA, …), Bio-SODA (Bgee/OMA/CORDIS) | public expert endpoints; ~100 queries are federated (`SERVICE`) | expert vocabulary → KG profiling + harvesting the shipped example queries as ICL seeds; federation partners must be surfaced to the LLM |

Conclusion: a per-request endpoint plus **online self-configuration** covers every family except
the ones whose KG must first be brought online at all (Freebase, shipped KBs) — and that is KG
*hosting*, not agent preparation, so it does not violate the "minimal offline" constraint.

---

## 3. Target architecture: endpoint injection + online self-configuration

### 3.1 API and registry

- Extend the API: `GET /api?question=…&dataset=…[&endpoint=…][&lang=…]`.
  - Known dataset id → resolved via a **declarative registry file** `data/datasets.yaml`
    (dataset id → endpoint, optional ICL pool name, language hints, politeness settings,
    optional specialized-linker name). Replaces the hardcoded `DATASET_AGENT_CLASSES`.
  - Unknown dataset id **with** `endpoint=` → a `LLMAgentGeneric` bound to that endpoint.
    This is the injection path; the dataset id degrades to a bookkeeping label.
- Agent instance cache keyed by **endpoint URL** (plus lang), not by class. Spider4SPARQL-style
  per-question endpoints then work for free.

### 3.2 `LLMAgentGeneric` — deriving the six KG-specific attributes at first contact

On first request for an endpoint, run a bounded **KG profiling probe** (≤ ~60 s, cached in
`data/kg-profiles/<sha1(endpoint)>.json`):

1. **Capabilities/engine detection** — server header + tolerant probes for full-text extensions
   (Virtuoso `bif:contains`, Jena `text:query`, Blazegraph `bds:search`, QLever's
   `ql:contains-word`); result-format quirks (the WDQS Accept-header lesson generalizes: always
   Accept-only content negotiation, per-endpoint User-Agent).
2. **Vocabulary sample** — VoID/service description if present; else aggregation queries with
   LIMIT: top ~50 classes and ~150 properties by frequency **with labels**, harvested label
   properties (`rdfs:label`, `skos:prefLabel`, `schema:name`, `foaf:name`, …), datatype usage.
3. **Prefixes** — namespace frequency over the sampled URIs → generated `sparql_prefixes`
   (replaces every hand-written list; also fixes `ld_utils.prefixes_list` legacy default).
4. **Prompt instantiation** — ONE generic prompt template module with slots
   `{kg_label, prefix_block, class_samples, property_samples, uri_conventions, tool_docs}`
   replaces `prompts/{dbpedia,corporate,wikidata}.py` (which stay as optional overrides for the
   challenge datasets). The planner prompt stops saying "over Wikidata" and instead renders the
   profile.
5. **Generic EL/RL tools bound to the endpoint** — `kg_search_entity(term)` /
   `kg_search_property(term)` implemented as: full-text query via the detected extension when
   available, else `CONTAINS`/`REGEX` over the harvested label properties with LIMIT + language
   tag handling. Specialized fast paths (Wikidata `wbsearchentities`, Falcon, corporate REST)
   remain as per-registry-entry overrides — measurably better where they exist, but no longer
   required. This also finally fixes the `NELInput` description that hardcodes "Wikidata URIs".
6. **Fallback query** — the generic `SELECT ?s ?p ?o` already works on every endpoint; drop the
   per-KG fallbacks and give `run_experiment.py` a single marker (or better: an explicit
   `"fallback": true` field in the API response instead of string matching).

### 3.3 ICL / experience pool: from mandatory offline artifact to self-growing memory

Today the pool is a *mandatory, offline-built* FAISS index of the dataset's train split. For
dataset-agnostic operation:

- **Cold start (zero offline):** allow `icl_pool=None` → the ICL block in `generate_sparql`
  renders profile-derived example patterns (or nothing). The agent must not crash without a pool.
- **Warm start (offline-lite, allowed):** when a train split exists, `build_experience_pool.py`
  gets a `--dataset <prepared.json>` mode so the build is one automated command (minutes); it can
  even run lazily in the background while the agent already answers zero-shot.
- **Self-optimizing growth (the research agenda):** after the feedback step validates a generated
  query (parses, executes, non-empty result, EAT-compatible), append `(question, query,
  provenance=self, confidence)` to the endpoint's pool (`FAISS.add_texts` + JSON append —
  incremental, no rebuild). Additionally, distill *verified* pairs from evaluation runs
  (`evaluate.py` F1 = 1.0 → promote into the pool) — this is the original mKGQAgent
  "experience" idea, generalized per endpoint.
  **Contamination guard:** never add items whose question id belongs to the benchmark split
  currently being evaluated; keep provenance + a `--pool-freeze` flag for clean runs.
- **Cross-KG transfer (novelty):** for cold endpoints, retrieve *URI-anonymized query skeletons*
  from other endpoints' pools (structure transfers even when vocabulary does not). This is a
  distinguishing, publishable component of the KB-agnostic story.

### 3.4 Quality loop upgrades (KG-independent, benefit every dataset)

Ordered by expected impact per effort:

1. **Multi-round repair loop.** `_feedback_router` allows exactly one feedback iteration today.
   Make it a bounded loop (N≈3) with *typed* critiques: syntax error vs. endpoint error vs. empty
   result vs. EAT mismatch — each with a targeted repair instruction. Empty-result repair alone
   should recover a large share of near-misses (wrong direction of a property, missing
   `DISTINCT`, wrong graph pattern).
2. **Use the EAT step for validation, not decoration.** `_eat_step` currently only appends the
   type to chat history. Check the executed result's type/datatype against the predicted EAT and
   trigger a repair round on mismatch.
3. **Fix per-request language** (bug above) and pass `lang` through the API; multilingual e5
   embeddings already support non-English retrieval against an English pool.
4. **Candidate sampling + result-set agreement voting** for questions still failing after the
   repair loop (k=3 samples, execute all, majority result wins). Cost-gated: only on demand.
5. **Plumbing hygiene** that currently degrades structured outputs: migrate `Plan`/`NELInput`/
   `RELInput` from `langchain.pydantic_v1` to Pydantic v2 so `with_structured_output` can use
   `json_schema` instead of silently downgrading to function-calling; replace deprecated
   `hub.pull`; both are warnings observed in live runs.
6. **Known kept-quirks** to revisit once a regression baseline exists: `last_task` dict injected
   whole (`repr`) into planner/feedback prompts.

Self-optimization beyond the pool (medium-term): mine `traces.jsonl` for *plan patterns* that
correlate with F1=1 per KG family and feed the winning plan skeletons back into the planner
prompt per endpoint profile — closing the loop from evaluation to prompting without human tuning.

---

## 4. Harness changes

| File | Change | Size |
|---|---|---|
| `experiments/prepare_datasets.py` | add `endpoint` (and optional `train_split`) to the unified schema; new converters: QALD-JSON generic (covers QALD-9/-10, RuBQ), LC-QuAD 2.0, DBLP-QuAD, SciQA, GrailQA/WebQSP/CWQ (Freebase `ns:` SPARQL passes through), NSpM token decoder (DBNQA, Monument), SIB Turtle-comment extractor, Spider4SPARQL CSV (+ per-question endpoint field) | M–L (per family, incremental) |
| `experiments/evaluate.py` | resolve endpoint from the prepared dataset record / run config instead of `AGENT_ENDPOINTS[agent]`; per-endpoint politeness (throttle, UA) from `datasets.yaml` | S |
| `experiments/run_experiment.py` | pass `endpoint`/`lang` through to the API; replace `FALLBACK_MARKERS` string matching with the API's fallback flag | S |
| `experiments/preflight.py` | data-driven checks: iterate `datasets.yaml`, probe each required endpoint + linker | S |
| `experiments/redo_experiments.py` | already dataset-driven (discovers `prepared/*.json`); picks up new datasets automatically | — |
| new `experiments/kg-hosting/` | docker-compose recipes: Virtuoso+Freebase-2015 (GrailQA/WebQSP/CWQ/CFQ), Fuseki bulk-loader for shipped KBs (BESTIARY, QALD-4 biomed, RuBQ sample, Spider4SPARQL multi-dataset), `kqapro_to_rdf.py` | L (one-time, unavoidable — this is KG hosting, not agent prep) |

---

## 5. Phased roadmap

**Phase 0 — decouple (small, do first):** `datasets.yaml` registry; `endpoint`+`lang` request
parameters threaded through base agent (request-scoped, instance cache per endpoint);
`evaluate.py` endpoint from dataset record; fix the `lang="en"` bug. *Outcome: injection works
for KGs we already know.*

**Phase 1 — generic agent (medium):** KG profiler + cache; generic endpoint-bound EL/RL tools
with engine adapters; generic prompt template; optional-ICL cold start. Validate on the two
**live zero-infrastructure targets: DBLP-QuAD and SciQA** (nothing about them exists in the code
today — a clean measurement of true KB-agnosticism), then LC-QuAD 2.0 (Wikidata, big and
prominent). *Outcome: any live endpoint works from a URL alone.*

**Phase 2 — self-optimization (medium):** multi-round typed repair loop; EAT validation gate;
self-growing per-endpoint experience pool with contamination guard; F1-verified distillation
from evaluation runs; pool-freeze mode for clean benchmarking. *Outcome: quality rises with
usage — the research-agenda deliverable, measurable as F1-vs-questions-seen curves.*

**Phase 3 — heavy backends (large, parallelizable):** hosting recipes (Freebase, shipped KBs),
NSpM decoder, KQA Pro conversion, Spider4SPARQL per-question endpoints, federated-query support
(profile lists federation partners; SIB example queries as ICL seeds). *Outcome: full DynBench
coverage.*

**Sensible experiment order** after Phase 1, mirroring the DynBench ranking: LC-QuAD 2.0 →
DBLP-QuAD → SciQA → QALD-10/RuBQ (cheap, same Wikidata tooling) → SIB sparql-examples
(non-mainstream showcase) → Freebase family once hosted → shipped-KB family.

---

## 6. The offline residue — what remains and why it is minimal

1. **Dataset intake** (format converter + `datasets.yaml` entry): seconds to minutes, one
   command, unavoidable because gold formats differ.
2. **ICL pool build when a train split exists**: optional (cold start works), automated, can run
   lazily in the background.
3. **KG hosting for dead/shipped KGs**: unavoidable in principle — no agent design can query a
   KG that is not online. Containerized to one command; frozen dumps are even a reproducibility
   *advantage* (no drift, unlike live DBpedia).

Everything else — engine detection, vocabulary/prefix discovery, linking, prompts, experience —
happens **online at first contact and is cached**, which is exactly the "inject the endpoint at
the beginning of the task" contract.

## 7. Risks and open questions

- **Endpoint diversity:** profiling queries (COUNT/GROUP BY) can time out on huge endpoints —
  cap with LIMIT/timeouts and degrade gracefully to prefix-only profiles. Rate limits and UA
  policies differ (WDQS lesson); politeness must be per-endpoint config.
- **Linking quality without specialized services** is the biggest quality risk on expert KGs
  (UniProt vocabulary); mitigation: full-text adapters + shipped example queries as ICL seeds.
- **Synthetic/placeholder datasets** (CFQ, MCWQ with `M0…`; DBNQA templates): decide whether
  they are in scope for a *QA* system evaluation or only for robustness studies.
- **Licenses:** WebQSP (Microsoft Research license) and LC-QuAD 1.0 (GPL-3.0) constrain
  redistribution of derived ICL pools — keep pools local, document provenance.
- **Contamination:** the self-growing pool must never ingest test items of the benchmark under
  evaluation; enforce via provenance + freeze flag (Section 3.3).
- **Freebase SPARQL dialect** (`ns:` prefixes, MQL-ish idioms) may need a dialect note in the
  profile → prompt; verify early with a 10-question WebQSP pilot once Virtuoso is up.
