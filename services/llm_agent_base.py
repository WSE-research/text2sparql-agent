from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.messages import SystemMessage, AIMessage
from langgraph.graph import StateGraph, END
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

from typing import List

import os
import json
import logging
import time

from langchain_community.callbacks import get_openai_callback

from services.tracing import trace_event
from services.llm_utils import Plan, get_expected_answer_type
from services.llm_config import build_chat_llm, get_agent_prompt, get_model_name
from services.ld_utils import execute, post_process
from model.agent import PlanExecute


_embeddings_cache = {}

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

    def _feedback_step(self, state: PlanExecute):
        task = self._p(self.prompts.feedback_step_dict)
        result = execute(query=state['chat_history'][-1].content,
                         endpoint_url=self.sparql_endpoint, prefixes=self.sparql_prefixes)
        status = result["status"]
        if status == "ok":
            response = result["response"]
            if isinstance(response, dict) and "boolean" in response:
                feedback = json.dumps({"boolean": response["boolean"]})
            else:
                feedback = json.dumps(response["results"]["bindings"][:3])
        elif status == "empty":
            feedback = ("The query is syntactically valid and was executed, "
                        "but it returned an EMPTY result.")
        else:
            feedback = f"{status}: {result.get('message', '')}"

        return {
            "feedback_task": str(task.format(question=state["input"], query=state['chat_history'][-1].content, feedback=feedback, last_task=self._p(self.prompts.last_task))),
            "gave_feedback": True
        }

    def _eat_step(self, state: PlanExecute):
        try:
            expected_answer_type = get_expected_answer_type(state['input'], self.llm)
            state['chat_history'].append(AIMessage(expected_answer_type["expected_answer_type"]["eat"])) # update chat history
        except Exception as e:
            pass

        return {
            "gave_feedback": state["gave_feedback"]
        }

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

        # From feedback we go to agent
        workflow.add_edge("feedback", "agent")


        self.app = workflow.compile()

        return True

    def _feedback_router(self, state: PlanExecute):
        if len(state["plan"]) > 0:
            return "agent"
        if len(state["plan"]) == 0 and state["gave_feedback"] == False:
            return "feedback"
        if len(state["plan"]) == 0 and state["gave_feedback"] == True:
            return END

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
                    "gave_feedback": False}
                )

            sparql_result = agent_result['chat_history'][-1].content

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
