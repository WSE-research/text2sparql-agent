# Architecture overview

**mKGQAgent** turns a natural-language question into a SPARQL query over a knowledge graph.
This document describes how the running system is put together; it is updated as the
architecture changes (see [Document history](#document-history) at the end).

Companion documents: [`dataset-agnostic-agent.md`](dataset-agnostic-agent.md) (why the
dataset-agnostic design looks like this) and [`implementation-plan.md`](implementation-plan.md)
(what is built, what is next, and the gates that measure it).

Last updated: 2026-07-28 · branch `refactor/base-agent` (`a7ee432`) + branch `wp1-harness` (`ad63ad9`)

---

## 1. The idea in one paragraph

A question is answered by an **LLM agent workflow**, not by a single prompt: the agent first
*plans* the steps, then *executes* them with entity- and relation-linking tools, then *executes
its own draft query against the knowledge graph* and reworks it from the triplestore's response.
Everything specific to a knowledge graph — endpoint, prompts, prefixes, linking tools, in-context
examples — is either declared by a small subclass (for the knowledge graphs we ship) or
**derived online from the endpoint itself** (for any other), which is what makes the system
knowledge-base agnostic.

## 2. Request flow

```mermaid
flowchart TD
    R["GET /api?question&dataset&lang&endpoint"] --> M["main.py: get_agent()"]
    M --> REG["services/registry.py<br/>resolve(dataset, endpoint)"]
    REG -->|"registered + agent"| SPEC["specialized agent<br/>DBpedia · Corporate · Wikidata"]
    REG -->|"registered w/o agent,<br/>or any id + endpoint"| GEN["LLMAgentGeneric"]
    REG -->|"unknown and no endpoint"| E404["404"]
    GEN --> PROF["services/kg_profile.py<br/>profile endpoint (cached)"]
    PROF --> GEN
    SPEC --> WF["LLMAgentBase workflow"]
    GEN --> WF
    WF --> OUT["{query, fallback}"]
```

Agent instances are cached per **(agent, endpoint, language)**. The endpoint is part of the key
so one dataset can be pointed at a mirror, and so a *per-question* endpoint (as Spider4SPARQL
needs) costs nothing structurally. The language is part of the key because prompts and the
in-context-learning pool are language-bound.

**Resolution rules** (`services/registry.py`):

| Request | Served by |
|---|---|
| Registered dataset with `agent:` | that specialized agent |
| Registered dataset without `agent:` | generic agent on the registered endpoint |
| Any dataset id + `endpoint=` | as above, but on the given endpoint |
| Unregistered id + `endpoint=` | generic agent on that endpoint |
| Unregistered id, no endpoint | 404 — the only rejection left |

An injected endpoint overrides *where* the graph is served, never *which* agent serves it: the
dataset id says what the data is. A genuinely different graph gets a different (or unregistered)
dataset id.

## 3. The agent workflow

Implemented once in `services/llm_agent_base.py` as a LangGraph state machine over
`model/agent.py:PlanExecute`. Subclasses contribute configuration, never control flow.

```mermaid
flowchart LR
    P[planner] --> EAT[eat]
    EAT --> A[agent]
    P -.->|"use_eat_step = False"| A
    A -->|"plan steps left"| A
    A -->|"plan done, no feedback yet"| F[feedback]
    F --> A
    A -->|"plan done, feedback given"| END([END])
```

| Node | What it does |
|---|---|
| `planner` | Asks the LLM for an explicit step list; appends the KG's `last_task` closing instruction. Retries once, then degrades to the closing instruction alone and records `plan_degraded`. |
| `eat` | Predicts the expected answer type (xsd datatype / resource) and appends it to the chat history. Optional (`use_eat_step`). |
| `agent` | A LangChain tool-calling agent executes the current step, with the KG's linking tools available. |
| `feedback` | **Executes the drafted query on the endpoint** and feeds a typed result back for one rework round. |

Retrieved in-context examples are prepended to the system message; the final answer is
post-processed (code fence stripped, missing prefixes prepended) by `services/ld_utils.py`.
`generate()` returns `{"query", "fallback", "error"}` — `fallback: true` means every internal
step failed and the static fallback query is returned, which is a *structured* signal rather
than a string the harness has to pattern-match.

## 4. Components

### 4.1 API and routing

| File | Role |
|---|---|
| `main.py` | FastAPI app, `/api` endpoint, agent instance cache, startup warm-up of specialized agents |
| `services/registry.py` | Loads `data/datasets.yaml`, resolves a request to (endpoint, agent, ICL pool) |
| `data/datasets.yaml` | Declarative dataset registry — a knowledge graph can be added without code |

### 4.2 Agents

| File | Role |
|---|---|
| `services/llm_agent_base.py` | The workflow, ICL retrieval, prompt-language selection, tracing, fallback handling |
| `services/llm_agent_dbpedia.py` | DBpedia: Falcon 2.0 linking, QALD-9-plus ICL pool |
| `services/llm_agent_corporate.py` | Corporate KG: REST linking service, own fallback query |
| `services/llm_agent_wikidata.py` | Wikidata: `wbsearchentities` linking, `wd:`/`wdt:`/`p:`/`ps:`/`pq:` prefixes |
| `services/llm_agent_generic.py` | **Any endpoint**: derives prompts, prefixes and tools from the endpoint profile; ICL optional |

A specialized agent is only worth writing when a knowledge graph has hand-written prompts or a
dedicated linking service. Everything else is better served generically.

### 4.3 Knowledge-graph self-configuration

| File | Role |
|---|---|
| `services/kg_profile.py` | Profiles an endpoint within a bounded budget: reachability, full-text extension, label properties, classes and properties with labels, derived prefixes, dialect notes. Cached in `data/kg-profiles/<sha1>.json`; CLI `python -m services.kg_profile <url>` |
| `services/kg_tools.py` | `kg_search_entity` / `kg_search_property` bound to one endpoint |
| `prompts/generic.py` | Renders the four prompts from a profile |

Two behaviours here are deliberate and easy to regress:

- **Full-text detection requires results**, not merely the absence of an error — an engine that
  does not implement an extension will happily treat its predicate as an ordinary triple pattern
  and return zero rows.
- **Vocabulary sampling is a cascade**: counted → declared schema → bounded subject sample.
  Counting ranks a vocabulary best but times out on billion-triple endpoints, where reading the
  schema costs milliseconds.

Relation linking matches the *profiled vocabulary* by camelCase/snake_case-aware token overlap
before it queries anything, because property labels are identifiers (`authoredBy`) while users
write phrases ("authored by").

### 4.4 Supporting services

| File | Role |
|---|---|
| `services/ld_utils.py` | Query post-processing, prefix injection, and `execute()` — which returns a **typed** result: `ok` / `empty` / `syntax_error` / `timeout` / `endpoint_error` |
| `services/llm_utils.py` | Pydantic schemas (`Plan`, `NELInput`, `RELInput`), the shipped linking tools, expected-answer-type analysis |
| `services/llm_config.py` | LLM construction from env (`LLM_MODEL_NAME`, `LLM_BASE_URL`, keys), local tool-agent prompt |
| `services/tracing.py` | Appends one JSON line per question to `EXP_TRACE_FILE`; never raises |
| `prompts/{dbpedia,corporate,wikidata}.py` | Hand-written prompts, keyed by language code |

## 5. Data and artifacts

| Path | Contents |
|---|---|
| `data/datasets.yaml` | Dataset registry |
| `data/datasets/` | In-context-learning datasets (`question` + `sparql`), one file per KG and language |
| `data/experience-pool/` | FAISS indexes over those questions, plus `pool_meta.json` recording the embedding contract |
| `data/kg-profiles/` | Cached endpoint profiles (gitignored — regenerated on first contact) |
| `data/evaluation/raw/` · `prepared/` | Benchmark sources and the unified format |
| `data/evaluation/gold-cache/` | Executed gold results, cached per dataset+endpoint |

**Embedding contract.** Retrieval uses `intfloat/multilingual-e5-large`, which requires
normalized embeddings *and* the `"query: "` task prefix on both indexed and query text. Indexes
must be rebuilt with `experiments/build_experience_pool.py` whenever this changes; agents warn on
load when an index predates it.

## 6. Experiment harness

```mermaid
flowchart LR
    PD[prepare_datasets.py] --> PREP[(prepared/*.json<br/>+ endpoint)]
    PREP --> RE[redo_experiments.py]
    RE --> PF[preflight.py]
    RE --> SVC[uvicorn service]
    RE --> RUN[run_experiment.py]
    RUN --> ANS[(answers.jsonl)]
    ANS --> EV[evaluate.py]
    PREP --> EV
    EV --> MR[make_report.py]
    MR --> REP[(report.md)]
```

| File | Role |
|---|---|
| `experiments/redo_experiments.py` | One-command redo: walks through the options interactively, prints the equivalent fully-parameterized command before and after, manages the service, resumes around quota aborts |
| `experiments/prepare_datasets.py` | Benchmark sources → unified schema carrying `endpoint` and a nullable `agent` |
| `experiments/run_experiment.py` | Sends questions to the service, injects the endpoint, checkpoints every answer |
| `experiments/evaluate.py` | Executes gold and generated queries, scores precision/recall/F1 (challenge metric) |
| `experiments/make_report.py` | Aggregates every `evaluation.json` into `report.md`, with baselines |
| `experiments/preflight.py` | Checks env, LLM, every registry endpoint, and the linking services |
| `experiments/build_experience_pool.py` | Builds ICL datasets and their FAISS indexes |

Runs are **resumable**: `answers.jsonl` is a per-question checkpoint, so a rerun of the same
command skips what already succeeded. Datasets are self-describing, so scoring follows the
dataset's endpoint rather than the agent's name.

## 7. Adding a knowledge graph

1. **Nothing to do** — pass `endpoint=` with any dataset id and the generic agent handles it.
2. **Give it a name** — add an entry to `data/datasets.yaml` so the dataset id alone suffices.
3. **Specialize it** (only if it has hand-written prompts or a dedicated linking service) — add a
   `prompts/<kg>.py`, a small `LLMAgentBase` subclass, and name it in the registry's `agent:`
   field.

## 8. Known limitations

- Generic profiling is weak on **Wikidata**: frequency-ranked sampling surfaces
  `wikiba.se/ontology#` metadata rather than `wd:`/`wdt:` domain vocabulary. This is what the
  specialized agent exists for, and the generic-vs-specialized gap is itself a measurement.
- The feedback step allows **one** rework round, and its critique is untyped. Planned in WP2.
- The expected-answer-type prediction is **not** checked against the executed result. Planned in WP2.
- The experience pool is read-only: nothing learned at answer time is retained. Planned in WP3.

---

## Document history

| Date | Change |
|---|---|
| 2026-07-28 | Created after WP1 (endpoint injection, KG profiling, generic linking, registry). |
