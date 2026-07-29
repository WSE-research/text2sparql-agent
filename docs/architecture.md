# Architecture overview

**mKGQAgent** turns a natural-language question into a SPARQL query over a knowledge graph.
This document describes how the running system is put together; it is updated as the
architecture changes (see [Document history](#document-history) at the end).

Companion documents: [`experiments.md`](experiments.md) (how to run the benchmarks), [`dataset-agnostic-agent.md`](dataset-agnostic-agent.md) (why the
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
    A -->|"plan done"| F[feedback]
    F -->|"query failed,<br/>budget left"| A
    F -->|"answered, or<br/>budget spent"| END([END])
    A -->|"answered, or<br/>budget spent"| END
```

| Node | What it does |
|---|---|
| `planner` | Asks the LLM for an explicit step list; appends the KG's `last_task` closing instruction. Retries once, then degrades to the closing instruction alone and records `plan_degraded`. |
| `eat` | Predicts the expected answer type (xsd datatype / resource) via structured output, and stores it for the repair loop's type gate. Optional (`use_eat_step`). |
| `agent` | A LangChain tool-calling agent executes the current step, with the KG's linking tools available. |
| `feedback` | **Executes the drafted query on the endpoint**, classifies the outcome, and hands back a targeted critique. |

### The repair loop

The endpoint's answer is classified rather than passed through raw, so each failure kind gets the
instruction that can actually fix it:

| Outcome | Critique |
|---|---|
| `ok` | Accepted — the loop stops immediately. |
| `placeholder` | An IRI was never substituted — checked *before* executing, since a relative IRI like `<author-uri>` is legal SPARQL and an `ASK` over it answers `false` convincingly. |
| `ungrounded` | The query is about an entity the question never mentions (see below). |
| `type_mismatch` | Executed, but answered a different kind of question — project the value actually asked for. |
| `empty` | Questions the graph pattern, **naming the URIs the graph does not contain** (see below). |
| `syntax_error` | The parser message, plus "fix exactly this". |
| `timeout` | Ask for a cheaper query: selective pattern first, no unbounded paths, add `LIMIT`. |
| `endpoint_error` | Restrict to vocabulary this graph actually provides. |

**Empty-result diagnosis.** An empty result rarely means "no answer" — far more often one term is
not in the graph. So the URIs of the failing query are extracted (prefixed names expanded via the
query's own `PREFIX` lines and the agent's prefixes) and each is probed with a cheap `ASK`. Any URI
the graph does not contain is named back to the model. This catches the common failure where the
local name is right but the prefix belongs to another vocabulary — a real observed case was
`schema:yearOfPublication` instead of `dblp:yearOfPublication`, where the query is valid, returns
nothing, and the untargeted critique gives the model no way to find the mistake.

**Grounding check.** When linking finds no candidate, models readily invent a plausible URI — and
on a large graph an invented one usually exists, so the query executes, returns rows, and looks
like an answer. Each entity URI in an otherwise-accepted query therefore has its label fetched and
compared against the question's words; a URI whose label shares nothing with the question is
rejected. Vocabulary (properties and classes) is exempt, because a question says "papers", not
`authoredBy`, and a URI with no retrievable label is left alone — absence of evidence never
triggers a repair.

Its limits are worth stating plainly. It catches *blatantly* wrong entities, and on the cases
tested it produced no false positives. It cannot resolve **same-name ambiguity**, which is the
dominant error mode measured on DBLP-QuAD: for "Which papers did the author Rodríguez, S. write?"
the agent chose `Domingo S. Rodríguez` where the gold is `Sara Rodríguez 0001`. Both labels match
the question, the question is genuinely ambiguous, and the agent's answer scores 0 while being
defensible. No label-based check can fix that.

`type_mismatch` comes from the **expected-answer-type gate**: the `eat` node predicts what kind of
answer the question asks for, and the executed result is checked against it (`integer` vs a
returned `uri`, and so on) using the equivalence groups in `KNOWN_EAT_MAPPINGS`. The gate only
fires on positive evidence — an unknown predicted type, a confidence below
`eat_gate_confidence` (default 0.8, `EAT_GATE_CONFIDENCE` overrides), or a result whose type
cannot be read all count as a match, so the gate never invents work.

The loop runs at most `max_feedback_rounds` (default 3, `MAX_FEEDBACK_ROUNDS` overrides it; `1`
reproduces the original single-round behaviour, which is how the ablation is run). A prompt module
may override any critique by exposing a `repair_hints` dict.

Because a rework round can *regress*, drafts are ranked by how the endpoint answered them
(`ok` > `empty` > `timeout` > `endpoint_error` > `syntax_error`) and the **best** draft is
returned, not the last. The trace records `feedback_rounds`, the final status, and whether the
query was accepted.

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

**Entity lookup is ordered by cost, and that ordering is load-bearing.** An exact label match is
index-backed and answers instantly; a substring scan is linear in the number of values of the
property being scanned. Scanning every `rdfs:label` of DBLP times out, while the same scan over
the narrow `dblp:title` answers in seconds — so the profiler harvests the knowledge graph's *own*
naming properties (any profiled property whose local name looks like `label`/`title`/`name`/…)
in addition to the standard vocabularies, and each lookup fails fast so the next strategy gets
its turn: exact match → full-text extension → substring scan, over each label property in turn.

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

**Reproducing the DBLP setup.** DBLP-QuAD is not vendored beyond its test split; the train split
(6.7 MB) and the FAISS index built from it (~29 MB) are fetched and generated locally:

```bash
curl -L -o DBLP-QuAD.zip https://zenodo.org/api/records/7643971/files/DBLP-QuAD.zip/content
unzip DBLP-QuAD.zip
python experiments/build_experience_pool.py --from-dblp-quad DBLP-QuAD/train/questions.json \
    --name dblp_quad_train --lang en
```

That writes `data/datasets/dblp_quad_train_en.json` and its index; the registry already points
`urn:kgqa:dblp` at it. Skipping this step is fine — the agent answers cold.

**Pools are optional, and always built from train splits.** A knowledge graph with no pool
answers cold; one with a train split gets a warm start from a single command
(`--from-qald`, `--from-dblp-quad`, or `--from-prepared`). Building a pool from the split being
evaluated would leak the gold answers, so only train splits are ever used. Large indexes are not
kept in the repository — the DBLP-QuAD pool alone is ~29 MB against a ~12 MB history — so a
missing index is treated as a cold start with a warning naming the rebuild command, never as a
failure.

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

## 8. Measured quality

First correctness measurement of the knowledge-base-agnostic path, scored against gold queries
with the challenge metric (precision/recall/F1 over result sets):

| Dataset | Endpoint | Setup | Questions | Macro F1 |
|---|---|---|---|---|
| db26 | `dbpedia.org/sparql` | DBpedia agent, `openrouter/free` | 37 scored of 50 | **0.405** |
| QALD-9-plus (de) | `query.wikidata.org` | Wikidata agent, German questions | 10 | **0.300** |
| QALD-9-plus (en) | `query.wikidata.org` | Wikidata agent, same 10 questions | 10 | **0.300** |
| DBLP-QuAD | `sparql.dblp.org` | generic agent, cold start (no ICL) | 5 | 0.114 |
| DBLP-QuAD | `sparql.dblp.org` | generic agent, **warm start** (7000-example train pool) | 5 | **0.400** |

**The in-context pool is worth more than anything else measured so far.** Same questions, same
code, same model; only the pool differs:

| | Macro F1 | Exact answers |
|---|---|---|
| cold start | 0.114 | 0 / 5 |
| warm start | **0.400** | **2 / 5** |

(Over the six questions the warm run scored — one gold query had failed transiently in the cold
run — it reaches 0.500 with 3 exact answers.) Retrieving five worked examples from a train split
costs minutes of offline work and nothing at answer time, and it is what teaches the model the
graph's query *idiom*, which no amount of vocabulary profiling conveys.

Two cautions about these numbers. The sample is tiny, and `openrouter/free` is genuinely
non-deterministic — the same question has produced both a correct 130-row answer and a degenerate
query on consecutive runs, so differences of one question are noise. And every one of the six
warm-start queries ended `accepted` by the repair loop, yet three scored 0: **the loop's
acceptance test (it executed and returned rows of the expected type) is much weaker than
correctness**, which is the next thing worth strengthening.

**Gate G0 (no regression after the WP0 correctness work).** Compared like for like on the 21
db26 questions both runs scored:

| | Macro F1 | Executable queries |
|---|---|---|
| before WP0 | 0.333 | 10 / 21 |
| after WP0 | 0.380 | **20 / 21** |

The F1 difference rests on 3 questions and is within noise at this sample size; the doubling of
the executable-query rate is the real signal, and is what the WP0 fixes (working planner, typed
execution, retry on a failed plan step) were for.

The German QALD-9-plus run is the first benchmark-scale exercise of the per-request language
path: 3 exact answers of 10, 9 of 10 queries executable, no fallbacks. Before the WP0 language
fix these questions were answered with English prompts and the English example pool.

**German and English score identically (0.300) on the same ten questions — and succeed on
disjoint ones.** German answered 49, 64 and 81 exactly; English answered 56, 86 and 99; the two
agree on only 4 of 10. Equal aggregate scores from non-overlapping successes say the run-to-run
variance of `openrouter/free` dominates any language effect at this sample size, which is the
strongest available warning against reading small per-language differences as real.

> **These gate numbers measure the WP0 code, not the current code.** The service had been running
> since before WP1 and WP2 landed, and `redo_experiments.py` reuses a running service — keeping
> its model, *its code*, and its tracing setting. That is correct for gate G0, which exists to
> measure WP0, but the repair loop and answer-type gate are not in these figures. The script now
> warns loudly and offers to abort when it reuses a service.

The DBLP-QuAD figures are a baseline, not a regression — that dataset had never been run before,
and nothing in the repository is DBLP-specific. The dominant error modes there were wrong entity
choice among same-name authors, and answering with the wrong query shape (a `COUNT` or an `ASK`
where the question asks for a list).

Traces record the plan, repair rounds, predicted answer type and final status per question, but
only when `EXP_TRACE_FILE` is set *before the service starts* — the first G0 runs produced none,
so `redo_experiments.py` now sets it for services it launches.

**A source-data defect depresses the DBLP-QuAD numbers.** The published files are double-escaped:
5.3% of test questions and 4.3% of train examples contain the literal characters `í` where
`í` was meant. Asked verbatim, those questions cannot be answered — no linker matches
`Rodríguez` against a graph containing `Rodríguez` — so linking returns nothing and the model
invents a URI. The importers now decode the escapes, which is the actual fix for that family of
failures; the grounding check above is only the safety net.

> **Do not score by "the query executed".** A wrong query that returns rows passes that bar: an
> earlier ad-hoc run reported success for a query that listed arbitrary `dblp:Person` rows. Always
> compare result sets against the dataset's `gold_sparql`.

## 9. Running experiments on the HTWK GPU servers

The hosted free tier enforces a **daily** cap, which silently turns a benchmark into a
run of fallback answers (see §8). The GPU servers remove that constraint: both run a
**vLLM manager** on port 8081 that loads models on demand and speaks the OpenAI API, so
the agent needs configuration only, no code path of its own.

| Server | VRAM | Suits |
|---|---|---|
| `h200` | 141 GB | up to 72B (AWQ), 32B bf16 |
| `gpu01` | 46 GB | up to ~14B |

```bash
# once: a personal token (SSH proves you have an account)
ssh h200 /data/shared/scripts/generate-token.sh

# then, in .env
LLM_BASE_URL=http://h200:8081/v1
LLM_API_KEY=<token>
LLM_MODEL_NAME=Qwen/Qwen2.5-32B-Instruct

python experiments/preflight.py        # confirms the endpoint serves that model
python experiments/redo_experiments.py --datasets db26 --langs en --yes
```

Three things this required, none of them obvious:

- **`LLM_API_KEY`.** The key was previously sent only to OpenRouter, so a self-hosted
  endpoint received an OpenRouter key — which authenticates nothing there.
- **Thinking suppression.** Qwen3 and later wrap replies in `<think>…</think>`; the agent
  extracts SPARQL from the reply, so this breaks generation outright rather than merely
  padding it. Suppressed automatically for models whose name looks like Qwen3
  (`LLM_DISABLE_THINKING` overrides).
- **A preflight that lists the served models.** A manager that was never told about the
  model, or a wrong token, otherwise shows up only as every question falling back —
  indistinguishable from a quota wall.

The servers are reachable only through the HTWK VPN, and the `h200`/`gpu01` SSH aliases
must exist in `~/.ssh/config`. Model loading is shared: the manager evicts by LRU, so for
a long sweep take a **lease** (`POST :8081/lock/acquire`) to stop another user's load
evicting the model mid-experiment.

## 10. Known limitations

- Generic profiling is weak on **Wikidata**: frequency-ranked sampling surfaces
  `wikiba.se/ontology#` metadata rather than `wd:`/`wdt:` domain vocabulary. This is what the
  specialized agent exists for, and the generic-vs-specialized gap is itself a measurement.
- A question whose true answer is legitimately empty consumes the whole repair budget before
  giving up, because an empty result is indistinguishable from a wrong graph pattern without
  further evidence.
- The experience pool is read-only: nothing learned at answer time is retained. Planned in WP3.

---

## Document history

| Date | Change |
|---|---|
| 2026-07-28 | Created after WP1 (endpoint injection, KG profiling, generic linking, registry). |
