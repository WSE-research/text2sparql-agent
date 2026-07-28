from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.messages import SystemMessage, AIMessage
from langgraph.graph import StateGraph, END
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

from typing import List

import os
import json
import logging
import re
import time

from langchain_community.callbacks import get_openai_callback

from services.tracing import trace_event
from services.llm_utils import (
    Plan, get_expected_answer_type, eat_group, result_answer_type)
from services.llm_config import build_chat_llm, get_agent_prompt, get_model_name
from services.ld_utils import execute, post_process
from model.agent import PlanExecute


_embeddings_cache = {}

# Bounds for the empty-result diagnosis: a handful of cheap ASK probes.
MAX_DIAGNOSED_URIS = 8
DIAGNOSTIC_TIMEOUT_S = 10

# Namespaces whose URIs are schema, not entities, and so are never expected to
# be named in the question.
GROUNDING_EXEMPT_NAMESPACES = (
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
    "http://www.w3.org/2000/01/rdf-schema#",
    "http://www.w3.org/2002/07/owl#",
    "http://www.w3.org/2004/02/skos/core#",
    "http://purl.org/dc/terms/",
    "http://purl.org/dc/elements/1.1/",
    "http://xmlns.com/foaf/0.1/",
    "http://schema.org/",
    "https://schema.org/",
)


def _words(text: str) -> list:
    """Lowercase word tokens, for comparing a label against a question."""
    return [w for w in re.split(r"[^0-9A-Za-zÀ-ÿ]+", (text or "").lower()) if len(w) > 1]

# How a drafted query fared when executed, best first. Used to keep the best
# draft across repair rounds instead of whatever the last round produced.
STATUS_RANK = {
    "ok": 6,             # executed and returned an answer of the expected type
    "ungrounded": 5,     # executed, but about an entity the question never named
    "type_mismatch": 4,  # executed, but answered a different kind of question
    "empty": 3,          # executed, but the graph had nothing to say
    "timeout": 2,        # plausible query, too expensive
    "endpoint_error": 1,
    "syntax_error": 0,
    "placeholder": 0,    # never substituted a real URI; not an answer at all
}

# Targeted critiques per failure kind. A prompt module can override any of
# them by exposing a `repair_hints` dict.
REPAIR_HINTS = {
    "syntax_error": (
        "The query could not be parsed. Fix the syntax exactly as reported "
        "above and output the corrected query."),
    "empty": (
        "An empty result usually means the graph pattern does not match, not "
        "that the answer is unknown. Check, in this order: is the property "
        "used in the right direction (subject and object swapped)? Is the "
        "entity URI the one the linking tool returned? Are there too many "
        "constraints — can any be dropped or made OPTIONAL? Is a language "
        "filter excluding the labels? Then output a corrected query."),
    "timeout": (
        "The query was too expensive. Make it cheaper: constrain the most "
        "selective triple pattern first, avoid unbounded property paths and "
        "cross products, and add a LIMIT. Then output the simplified query."),
    "endpoint_error": (
        "The endpoint rejected the query. Use only prefixes and vocabulary "
        "that this knowledge graph provides, and output a corrected query."),
    "type_mismatch": (
        "Answer the question that was asked: project the value the question "
        "asks for (a count, a date, a label, a URI, or ASK for a yes/no "
        "question) rather than a related resource. Then output the corrected "
        "query."),
    "placeholder": (
        "Substitute the actual URIs returned by the linking tools. If a term "
        "could not be linked, search for it again with a shorter or more "
        "distinctive part of the name instead of leaving a placeholder."),
    "ungrounded": (
        "Never guess a URI. Use only URIs a linking tool returned for a term "
        "that appears in the question. If nothing was found, search again "
        "with a shorter or more distinctive part of the name, or match the "
        "name in the query itself with a label filter — an invented URI often "
        "exists and returns rows, which looks like an answer but is not one."),
}

# The e5 model family requires a task prefix on every embedded text; for
# symmetric retrieval (question -> similar questions) it is "query: " on both
# the indexed texts and the search text. Indexes must be built with the same
# prefix and normalization (see experiments/build_experience_pool.py, which
# records both in the index's pool_meta.json).
E5_TEXT_PREFIX = "query: "


def get_shared_embeddings(model_name: str) -> HuggingFaceEmbeddings:
    """
    One embedding model instance per model name, shared by all agents: the
    model weighs ~2 GB in memory and is stateless, so loading it once per
    process is enough.
    """
    if model_name not in _embeddings_cache:
        _embeddings_cache[model_name] = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
    return _embeddings_cache[model_name]


class LLMAgentBase:
    """
    Shared implementation of the mKGQAgent plan--action--feedback workflow that
    converts natural language questions to SPARQL queries.

    Knowledge-graph-specific agents subclass this and only declare their
    configuration (see the class attributes below); the workflow itself is
    identical for every knowledge graph. See LLMAgentDBpedia and
    LLMAgentCorporate for examples.
    """

    # --- KG-specific configuration; subclasses must override -----------------
    agent_name: str = None              # label used in trace events
    prompts = None                      # module exposing system_prompt, last_task,
                                        # planner_prompt_dct, feedback_step_dict
    # --- endpoint: an explicit endpoint passed to __init__ wins (that is the
    # dataset-agnostic injection path), then the env var, then the class default
    endpoint_env_var: str = None        # env var holding the SPARQL endpoint URL
    default_sparql_endpoint: str = None # endpoint used when the env var is unset
    icl_dataset_template: str = None    # ICL dataset path with a {lang} placeholder;
                                        # the FAISS index in data/experience-pool/
                                        # must carry the same base name.
                                        # None -> cold start: the agent runs
                                        # without in-context examples
    # --- optional overrides --------------------------------------------------
    default_tools: List = []            # entity/relation linking tools
    use_eat_step: bool = False          # add the expected-answer-type node
    max_feedback_rounds: int = 3        # repair rounds before giving up;
                                        # MAX_FEEDBACK_ROUNDS overrides it
                                        # (1 reproduces the single-round
                                        # behaviour, for ablations)
    eat_gate_confidence: float = 0.8    # below this the predicted answer type
                                        # never triggers a repair round;
                                        # EAT_GATE_CONFIDENCE overrides it
                                        # (>1 disables the gate entirely)
    sparql_prefixes: List = None        # KG-specific prefix declarations injected
                                        # into generated queries (list of
                                        # {name: "PREFIX name: <iri>"} dicts);
                                        # None → the combined default list in
                                        # services.ld_utils.prefixes_list
    fallback_query: str = """SELECT ?s ?p ?o
WHERE {
    ?s ?p ?o
}
LIMIT 10"""

    _REQUIRED_CONFIG = (
        "agent_name",
        "prompts",
    )

    def __init__(
            self,
            openai_model_name: str = None,
            embedding_model_name: str = "intfloat/multilingual-e5-large",
            return_N: int = 5,
            tools: List = None,
            lang: str = "en",
            endpoint: str = None
        ):
        """Initialize the LLM agent with any required configurations"""
        for attr in self._REQUIRED_CONFIG:
            if getattr(self, attr) is None:
                raise NotImplementedError(
                    f"{type(self).__name__} must define the class attribute '{attr}'"
                )

        openai_model_name = openai_model_name or get_model_name()
        self.model_name = "text-to-sparql-mock"
        self.sparql_endpoint = (
            endpoint
            or (os.environ.get(self.endpoint_env_var) if self.endpoint_env_var else None)
            or self.default_sparql_endpoint
        )
        if not self.sparql_endpoint:
            raise NotImplementedError(
                f"{type(self).__name__} has no SPARQL endpoint: pass endpoint=..., "
                f"or define endpoint_env_var/default_sparql_endpoint"
            )
        self.lang = lang
        self.embedding_model_name = embedding_model_name
        self.openai_model_name = openai_model_name
        self.max_feedback_rounds = max(1, int(os.environ.get(
            "MAX_FEEDBACK_ROUNDS", self.max_feedback_rounds)))
        self.eat_gate_confidence = float(os.environ.get(
            "EAT_GATE_CONFIDENCE", self.eat_gate_confidence))

        ### START Initialize embeddings
        self.hf_embeddings = get_shared_embeddings(self.embedding_model_name)
        ### END Initialize embeddings

        ### START Load ICL VDB
        self.icl_lang = lang
        self.icl_db = None
        self.icl_json_data = []
        self.return_N = return_N
        if self.icl_dataset_template:
            self._load_icl_pool(lang)
        else:
            logging.info("%s: no ICL dataset configured, running without "
                         "in-context examples (cold start)", self.agent_name)
        ### END Load ICL VDB

        ### START Initialize agent
        self.tools = tools if tools is not None else list(self.default_tools)
        self.plan_llm = build_chat_llm(
            model=openai_model_name,
            temperature=0
        ).with_structured_output(Plan)

        prompt = get_agent_prompt()

        # Choose the LLM that will drive the agent
        self.llm = build_chat_llm(model=openai_model_name)

        # Construct the OpenAI Functions agent
        self.agent_runnable = create_tool_calling_agent(self.llm, self.tools, prompt)

        self.agent_executor = AgentExecutor(
            agent=self.agent_runnable, tools=self.tools, verbose=True, return_intermediate_steps=True
        )

        self.app = None

        ### END Initialize agent

    def _load_icl_pool(self, lang: str):
        """Load the in-context-learning dataset and its FAISS index for a language."""
        icl_file_path = self.icl_dataset_template.format(lang=lang)
        if not os.path.exists(icl_file_path):
            logging.warning(
                "%s: no '%s' ICL dataset (%s), falling back to the 'en' pool "
                "(multilingual embeddings still retrieve cross-lingually)",
                self.agent_name, lang, icl_file_path)
            self.icl_lang = "en"
            icl_file_path = self.icl_dataset_template.format(lang="en")
        with open(icl_file_path, "r", encoding='utf-8') as f:
            self.icl_json_data = json.load(f)

        icl_faiss_vdb = icl_file_path.split("/")[-1].replace(".json", "")
        icl_faiss_vdb_path = os.path.join(".", "data", "experience-pool", icl_faiss_vdb)
        if not os.path.isdir(icl_faiss_vdb_path):
            # large pools are not kept in the repository; a missing index is a
            # cold start, which the agent supports, not a reason to fail
            logging.warning(
                "%s: no FAISS index at %s — answering without in-context "
                "examples. Build it with: python experiments/build_experience_pool.py %s",
                self.agent_name, icl_faiss_vdb_path, icl_file_path)
            self.icl_json_data = []
            return
        meta_path = os.path.join(icl_faiss_vdb_path, "pool_meta.json")
        if not os.path.exists(meta_path):
            logging.warning(
                "%s: %s has no pool_meta.json — index predates the e5 "
                "normalization/prefix fix; rebuild it with "
                "experiments/build_experience_pool.py", self.agent_name, icl_faiss_vdb_path)
        self.icl_db = FAISS.load_local(icl_faiss_vdb_path, self.hf_embeddings, allow_dangerous_deserialization = True)

    def _p(self, prompt_dict: dict) -> str:
        """Prompt variant for the request language, falling back to English."""
        if self.lang in prompt_dict:
            return prompt_dict[self.lang]
        logging.warning("%s: no '%s' prompt variant, falling back to 'en'",
                        self.agent_name, self.lang)
        return prompt_dict["en"]

    def _plan_step(self, state: PlanExecute):
        prompt = self._p(self.prompts.planner_prompt_dct).format(objective=state["input"])
        last_task = self._p(self.prompts.last_task)
        for attempt in (1, 2):
            try:
                plan = self.plan_llm.invoke(prompt)
                return {"plan": plan.steps + [last_task], "plan_degraded": False}
            except Exception as e:
                logging.warning("%s: plan step attempt %d failed: %s",
                                self.agent_name, attempt, e)
        return {"plan": [last_task], "plan_degraded": True}

    def _execute_step(self, state: PlanExecute):
        if state["gave_feedback"]:
            task = state["feedback_task"]
        else:
            task = state["plan"].pop(0)

        try:
            agent_response = self.agent_executor.invoke({"input": task, "chat_history": state['chat_history']})
            state['chat_history'].append(AIMessage(agent_response['output'])) # update chat history
        except Exception as e:
            state['chat_history'].append(AIMessage(str(e)))
            agent_response = {"output": str(e), "intermediate_steps": "No"}

        return {
            "past_steps": [task, agent_response["output"]],
            "intermediate_steps": [task, agent_response["intermediate_steps"]],
            "gave_feedback": state["gave_feedback"]
        }

    def _repair_hint(self, status: str) -> str:
        """The targeted critique for one failure kind (prompt modules may override)."""
        overrides = getattr(self.prompts, "repair_hints", None) or {}
        return overrides.get(status, REPAIR_HINTS.get(status, ""))

    def _query_uris(self, query: str) -> list:
        """
        The URIs a query refers to, with prefixed names expanded.

        Prefixes are taken from the query's own PREFIX lines first, then from
        the agent's declared prefixes (which are injected into the query
        anyway), so a name written as dblp:title resolves the same way the
        endpoint would resolve it.
        """
        namespaces = {}
        for prefix in (self.sparql_prefixes or []):
            declaration = list(prefix.values())[0]
            match = re.match(r"\s*PREFIX\s+([^:]+):\s*<([^>]*)>", declaration)
            if match:
                namespaces[match.group(1).strip()] = match.group(2)
        namespaces.update(dict(re.findall(r"PREFIX\s+([^:\s]+):\s*<([^>]*)>", query)))

        uris = list(re.findall(r"<(https?://[^>\s]+)>", query))
        # a colon inside a string literal is not a prefixed name
        without_literals = re.sub(r'"[^"]*"|\'[^\']*\'', '""', query)
        for name, local in re.findall(r"\b([A-Za-z][\w.-]*):([A-Za-z][\w.-]*)", without_literals):
            if name in namespaces:
                uris.append(namespaces[name] + local)
        # keep order, drop duplicates and the SPARQL/RDF plumbing vocabulary
        seen, out = set(), []
        for uri in uris:
            if uri in seen or uri.startswith("http://www.w3.org/2001/XMLSchema#"):
                continue
            seen.add(uri)
            out.append(uri)
        return out

    def _ungrounded_uris(self, query: str, question: str) -> list:
        """
        Entity URIs in the query that nothing in the question justifies.

        A query can execute, return rows, and still answer about the wrong
        thing: when linking finds no candidate, models readily invent a
        plausible URI, and on a large graph an invented one often exists. The
        check asks the graph for each URI's label and keeps those sharing no
        word with the question — an executable query about an entity the
        question never mentions is not an answer.

        Only entities are checked. Properties and classes are vocabulary, and
        a question says "papers", not "authoredBy".
        """
        vocabulary = {item["uri"] for item in
                      (self.profile.get("properties", []) + self.profile.get("classes", []))} \
            if getattr(self, "profile", None) else set()
        candidates = [uri for uri in self._query_uris(query)
                      if uri not in vocabulary
                      and not any(uri.startswith(ns) for ns in GROUNDING_EXEMPT_NAMESPACES)]
        if not candidates:
            return []

        asked = set(_words(question))
        label_properties = (self.profile.get("label_properties") if getattr(self, "profile", None)
                            else None) or ["http://www.w3.org/2000/01/rdf-schema#label"]
        values = " ".join(f"<{uri}>" for uri in candidates[:MAX_DIAGNOSED_URIS])
        labelled, ungrounded = {}, []
        for label_property in label_properties[:2]:
            result = execute(
                f"SELECT ?s ?l WHERE {{ VALUES ?s {{ {values} }} ?s <{label_property}> ?l }}",
                endpoint_url=self.sparql_endpoint, prefixes=[], timeout=DIAGNOSTIC_TIMEOUT_S)
            if result["status"] != "ok":
                continue
            for binding in result["response"].get("results", {}).get("bindings", []):
                labelled.setdefault(binding["s"]["value"], binding["l"]["value"])

        for uri in candidates[:MAX_DIAGNOSED_URIS]:
            label = labelled.get(uri)
            if label and not (set(_words(label)) & asked):
                ungrounded.append((uri, label))
        return ungrounded

    def _placeholder_uris(self, query: str) -> list:
        """
        IRIs the model left as placeholders instead of substituting a real URI.

        A relative IRI such as <author-uri> is legal SPARQL -- it resolves
        against the base IRI -- so the query executes and an ASK even answers
        `false`, which would otherwise be mistaken for a real answer.
        """
        return [iri for iri in re.findall(r"<([^<>\s]*)>", query)
                if iri and not re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", iri)]

    def _diagnose_empty(self, query: str) -> list:
        """
        Which URIs in an empty-returning query the knowledge graph does not know.

        An empty result rarely means "no answer"; far more often one term is
        simply not in the graph -- a misspelled local name, or the right local
        name under the wrong prefix. Asking the endpoint which URIs occur at
        all turns "no rows" into a pointed correction.
        """
        unknown = []
        for uri in self._query_uris(query)[:MAX_DIAGNOSED_URIS]:
            probe = (f"ASK {{ {{ ?s <{uri}> ?o }} UNION {{ <{uri}> ?p ?o }} "
                     f"UNION {{ ?s ?p <{uri}> }} }}")
            result = execute(probe, endpoint_url=self.sparql_endpoint, prefixes=[],
                             timeout=DIAGNOSTIC_TIMEOUT_S)
            if result["status"] == "ok" and result["response"].get("boolean") is False:
                unknown.append(uri)
        return unknown

    def _feedback_step(self, state: PlanExecute):
        """
        Execute the drafted query and turn the outcome into a targeted critique.

        The endpoint's answer is classified rather than passed through raw, so
        each failure kind gets the instruction that can actually fix it: a
        syntax error needs the parser message, an empty result needs the
        property direction questioned, a timeout needs a simpler query.
        """
        query = state['chat_history'][-1].content
        task = self._p(self.prompts.feedback_step_dict)

        placeholders = self._placeholder_uris(query)
        if placeholders:
            # executing it would answer a question about a non-existent
            # resource, and an ASK would answer `false` convincingly
            status, result = "placeholder", {}
            feedback = ("The query still contains placeholder IRIs that were never "
                        "replaced with real URIs:\n"
                        + "\n".join(f"  <{iri}>" for iri in placeholders))
        else:
            result = execute(query=query, endpoint_url=self.sparql_endpoint,
                             prefixes=self.sparql_prefixes)
            status = result["status"]
            feedback = None

        if status == "placeholder":
            pass  # the critique was already written above
        elif status == "ok":
            response = result["response"]
            if isinstance(response, dict) and "boolean" in response:
                feedback = json.dumps({"boolean": response["boolean"]})
            else:
                feedback = json.dumps(response["results"]["bindings"][:3])
            # an executable query that answers the wrong kind of question is
            # still wrong: check the result against the predicted answer type
            matches, observed = self._answer_type_matches(state, result)
            if not matches:
                status = "type_mismatch"
                feedback += (f"\n\nThe question expects an answer of type "
                             f"{state['expected_answer_type']}, but the query "
                             f"returned {observed}.")
            else:
                # ... and one that answers about an entity the question never
                # mentions is wrong however many rows it returns
                ungrounded = self._ungrounded_uris(query, state["input"])
                if ungrounded:
                    status = "ungrounded"
                    feedback += ("\n\nThese URIs are about something the question does "
                                 "not mention:\n" + "\n".join(
                                     f"  <{uri}> is \"{label}\"" for uri, label in ungrounded))
        elif status == "empty":
            feedback = ("The query is syntactically valid and was executed, "
                        "but it returned an EMPTY result.")
            unknown = self._diagnose_empty(query)
            if unknown:
                feedback += ("\n\nThese URIs do not occur in this knowledge graph at all, "
                             "so any pattern using them matches nothing:\n"
                             + "\n".join(f"  <{uri}>" for uri in unknown)
                             + "\nCheck the namespace: the local name may be right while the "
                               "prefix belongs to a different vocabulary. Use the exact URIs "
                               "the linking tools returned.")
        else:
            feedback = f"{status}: {result.get('message', '')}"

        hint = self._repair_hint(status)
        if hint:
            feedback = f"{feedback}\n\n{hint}"

        update = self._remember_candidate(state, query, status)
        update.update({
            "feedback_task": str(task.format(
                question=state["input"], query=query, feedback=feedback,
                last_task=self._p(self.prompts.last_task))),
            "gave_feedback": True,
            "feedback_rounds": state.get("feedback_rounds", 0) + 1,
            "last_status": status,
            "query_accepted": status == "ok",
        })
        return update

    def _remember_candidate(self, state: PlanExecute, query: str, status: str) -> dict:
        """
        Keep the best draft seen, not merely the last one.

        A rework round can produce a worse query than the one it was asked to
        repair, so drafts are ranked by how the endpoint answered them and the
        best is what the caller finally gets.
        """
        if STATUS_RANK.get(status, 0) <= STATUS_RANK.get(state.get("best_status"), -1):
            return {}
        return {"best_query": query, "best_status": status}

    def _eat_step(self, state: PlanExecute):
        """Predict the expected answer type; it also gates the repair loop later."""
        try:
            prediction = get_expected_answer_type(state['input'], self.llm)["expected_answer_type"]
            state['chat_history'].append(AIMessage(prediction["eat"])) # update chat history
            return {
                "gave_feedback": state["gave_feedback"],
                "expected_answer_type": prediction["eat"],
                "eat_confidence": float(prediction.get("confidence") or 0.0),
            }
        except Exception as e:
            logging.warning("%s: expected-answer-type step failed: %s", self.agent_name, e)

        return {
            "gave_feedback": state["gave_feedback"]
        }

    def _answer_type_matches(self, state: PlanExecute, result: dict):
        """
        Whether an executed result has the type the question asked for.

        Returns (matches, observed_type). `matches` is True whenever there is
        no evidence to the contrary -- an unknown predicted type, a low
        confidence, or a result whose type cannot be read must never trigger a
        repair round.
        """
        expected = state.get("expected_answer_type")
        confidence = state.get("eat_confidence") or 0.0
        if not expected or confidence < self.eat_gate_confidence:
            return True, None

        expected_group = eat_group(expected)
        if expected_group is None:
            return True, None

        observed = result_answer_type(result.get("response"))
        observed_group = eat_group(observed)
        if observed is None or observed_group is None:
            return True, observed

        return observed_group == expected_group, observed

    def _init_workflow(self):
        workflow = StateGraph(PlanExecute)

        # Add the plan node
        workflow.add_node("planner", self._plan_step)

        # Add the execution step
        workflow.add_node("agent", self._execute_step)

        # Add the feedback step
        workflow.add_node("feedback", self._feedback_step)

        workflow.set_entry_point("planner")

        if self.use_eat_step:
            # From plan we go to the expected-answer-type step, then to agent
            workflow.add_node("eat", self._eat_step)
            workflow.add_edge("planner", "eat")
            workflow.add_edge("eat", "agent")
        else:
            # From plan we go to agent
            workflow.add_edge("planner", "agent")

        workflow.add_conditional_edges(
            "agent",
            # Next, we pass in the function that will determine which node is called next.
            self._feedback_router,
            {
                "feedback": "feedback",
                "agent": "agent",
                END: END
            }
        )

        # After a feedback round the agent reworks the query -- unless the
        # query already answered, or the repair budget is spent
        workflow.add_conditional_edges(
            "feedback",
            self._repair_router,
            {
                "agent": "agent",
                END: END
            }
        )

        self.app = workflow.compile()

        return True

    def _budget_spent(self, state: PlanExecute) -> bool:
        return state.get("feedback_rounds", 0) >= self.max_feedback_rounds

    def _feedback_router(self, state: PlanExecute):
        """After an agent step: keep executing the plan, then verify the query."""
        if len(state["plan"]) > 0:
            return "agent"
        if state.get("query_accepted") or self._budget_spent(state):
            return END
        return "feedback"

    def _repair_router(self, state: PlanExecute):
        """After a feedback round: rework the query, or stop."""
        if state.get("query_accepted") or self._budget_spent(state):
            return END
        return "agent"

    def generate_sparql(self, input_question: str) -> str:
        """Convert a natural language question to a SPARQL query string."""
        return self.generate(input_question)["query"]

    def generate(self, input_question: str) -> dict:
        """
        Convert a natural language question to a SPARQL query.

        Args:
            input_question: The natural language question

        Returns:
            {"query": <SPARQL string>, "fallback": <bool>, "error": <str|None>}
            — "fallback" is True when every internal step failed and the
            static fallback query is returned instead of a generated one.
        """
        t_start = time.time()
        try:
            if self.app is None:
                self._init_workflow()

            example = ""
            if self.icl_db is not None:
                results = self.icl_db.similarity_search_with_score(
                    E5_TEXT_PREFIX + input_question, k=self.return_N)

                example = "--- Successful example for in context learning ---"

                for result in results[:self.return_N]:
                    idx = result[0].metadata['seq_num'] - 1
                    question = self.icl_json_data[idx]["question"]
                    sparql = self.icl_json_data[idx]["sparql"]

                    example += f"""

        Input: {question}
        Output: {sparql}

        """

                    example += "--- End example ---"

            with get_openai_callback() as token_cb:
                agent_result = self.app.invoke(
                    {"input": input_question, "chat_history": [SystemMessage(content=f"""{self._p(self.prompts.system_prompt)}
                    {example}""")],
                    "gave_feedback": False, "feedback_rounds": 0}
                )

            # the last draft is not necessarily the best one: a repair round
            # can regress, so the best-scoring draft wins when one was verified
            sparql_result = (agent_result.get("best_query")
                             or agent_result['chat_history'][-1].content)

            generated_query = post_process(sparql_result, prefixes=self.sparql_prefixes)

            trace_event({
                "agent": self.agent_name,
                "model": self.openai_model_name,
                "question": input_question,
                "lang": self.lang,
                "icl_lang": self.icl_lang,
                "plan": agent_result.get("plan"),
                "plan_degraded": agent_result.get("plan_degraded", False),
                "past_steps": agent_result.get("past_steps"),
                "intermediate_steps": agent_result.get("intermediate_steps"),
                "feedback_task": agent_result.get("feedback_task"),
                "feedback_rounds": agent_result.get("feedback_rounds", 0),
                "expected_answer_type": agent_result.get("expected_answer_type"),
                "eat_confidence": agent_result.get("eat_confidence"),
                "final_status": agent_result.get("best_status"),
                "query_accepted": bool(agent_result.get("query_accepted")),
                "final_query": generated_query,
                "fallback": False,
                "duration_s": round(time.time() - t_start, 2),
                "prompt_tokens": token_cb.prompt_tokens,
                "completion_tokens": token_cb.completion_tokens,
                "error": None,
            })

            return {"query": generated_query, "fallback": False, "error": None}
        except Exception as e:
            logging.error(f"Error in generate_sparql: {e}")
            trace_event({
                "agent": self.agent_name,
                "model": self.openai_model_name,
                "question": input_question,
                "lang": self.lang,
                "final_query": self.fallback_query,
                "fallback": True,
                "duration_s": round(time.time() - t_start, 2),
                "error": str(e),
            })
            return {"query": self.fallback_query, "fallback": True, "error": str(e)}
