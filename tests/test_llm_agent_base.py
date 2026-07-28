import re
from types import SimpleNamespace

import pytest

from langgraph.graph import END

from services import llm_agent_base
from services.llm_utils import eat_group
from services.llm_agent_base import LLMAgentBase
from services.llm_agent_dbpedia import LLMAgentDBpedia
from services.llm_agent_corporate import LLMAgentCorporate
from services.llm_agent_wikidata import LLMAgentWikidata


def test_base_class_requires_configuration():
    with pytest.raises(NotImplementedError):
        LLMAgentBase()


def test_missing_attribute_is_named_in_the_error():
    class PartiallyConfigured(LLMAgentBase):
        agent_name = "partial"
        endpoint_env_var = "PARTIAL_SPARQL_ENDPOINT"
        default_sparql_endpoint = "http://example.org/sparql"
        icl_dataset_template = "./data/datasets/partial_{lang}.json"
        # prompts intentionally missing

    with pytest.raises(NotImplementedError) as exc:
        PartiallyConfigured()
    assert "prompts" in str(exc.value)


def _router_agent(max_rounds=3):
    agent = object.__new__(LLMAgentDBpedia)
    agent.max_feedback_rounds = max_rounds
    return agent


def test_feedback_router_finishes_the_plan_before_verifying():
    agent = _router_agent()
    assert agent._feedback_router({"plan": ["next step"], "gave_feedback": False}) == "agent"


def test_feedback_router_verifies_a_finished_plan():
    agent = _router_agent()
    assert agent._feedback_router({"plan": [], "gave_feedback": False}) == "feedback"


def test_feedback_router_keeps_verifying_until_the_budget_is_spent():
    agent = _router_agent(max_rounds=3)
    assert agent._feedback_router({"plan": [], "feedback_rounds": 1}) == "feedback"
    assert agent._feedback_router({"plan": [], "feedback_rounds": 2}) == "feedback"
    assert agent._feedback_router({"plan": [], "feedback_rounds": 3}) == END


def test_routers_stop_as_soon_as_the_query_answered():
    agent = _router_agent()
    state = {"plan": [], "feedback_rounds": 1, "query_accepted": True}
    assert agent._feedback_router(state) == END
    assert agent._repair_router(state) == END


def test_repair_router_sends_a_failed_query_back_to_the_agent():
    agent = _router_agent()
    state = {"plan": [], "feedback_rounds": 1, "query_accepted": False}
    assert agent._repair_router(state) == "agent"


def test_single_round_configuration_reproduces_the_old_behaviour():
    agent = _router_agent(max_rounds=1)
    assert agent._repair_router({"plan": [], "feedback_rounds": 1, "query_accepted": False}) == END


def _bare_agent(lang):
    """A DBpedia agent shell without running __init__ (no models, no FAISS)."""
    agent = object.__new__(LLMAgentDBpedia)
    agent.lang = lang
    return agent


def test_prompt_accessor_prefers_the_request_language():
    agent = _bare_agent("de")
    assert agent._p({"en": "english", "de": "deutsch"}) == "deutsch"


def test_prompt_accessor_falls_back_to_english():
    agent = _bare_agent("de")
    assert agent._p({"en": "english"}) == "english"


def test_plan_step_appends_last_task_text_not_the_dict():
    from services.llm_utils import Plan

    agent = _bare_agent("en")

    class OkLLM:
        def invoke(self, prompt):
            return Plan(steps=["link entities"])

    agent.plan_llm = OkLLM()
    result = agent._plan_step({"input": "who?"})
    assert result["plan_degraded"] is False
    assert result["plan"][0] == "link entities"
    assert result["plan"][-1] == agent.prompts.last_task["en"]
    assert isinstance(result["plan"][-1], str)


def _feedback_agent(monkeypatch, result, max_rounds=3):
    """A DBpedia agent shell whose endpoint returns a fixed execute() result."""
    agent = _bare_agent("en")
    agent.max_feedback_rounds = max_rounds
    agent.sparql_endpoint = "http://example.org/sparql"
    agent.sparql_prefixes = []
    monkeypatch.setattr(llm_agent_base, "execute", lambda **kwargs: result)
    return agent


def _state(query="SELECT ?s WHERE { ?s ?p ?o }"):
    from langchain_core.messages import AIMessage
    return {"input": "who?", "chat_history": [AIMessage(query)], "plan": [],
            "gave_feedback": False, "feedback_rounds": 0}


def test_feedback_accepts_a_query_that_answered(monkeypatch):
    agent = _feedback_agent(monkeypatch, {
        "status": "ok",
        "response": {"results": {"bindings": [{"s": {"value": "http://example.org/x"}}]}}})

    update = agent._feedback_step(_state())

    assert update["query_accepted"] is True
    assert update["feedback_rounds"] == 1
    assert update["best_status"] == "ok"


def test_feedback_on_an_empty_result_questions_the_graph_pattern(monkeypatch):
    agent = _feedback_agent(monkeypatch, {"status": "empty", "response": {}})

    update = agent._feedback_step(_state())

    assert update["query_accepted"] is False
    assert "EMPTY" in update["feedback_task"]
    assert "direction" in update["feedback_task"], "the empty-result hint must be included"


def test_feedback_on_a_syntax_error_reports_the_parser_message(monkeypatch):
    agent = _feedback_agent(monkeypatch, {"status": "syntax_error", "message": "boom at line 2"})

    update = agent._feedback_step(_state())

    assert "boom at line 2" in update["feedback_task"]
    assert "could not be parsed" in update["feedback_task"]


def test_feedback_on_a_timeout_asks_for_a_cheaper_query(monkeypatch):
    agent = _feedback_agent(monkeypatch, {"status": "timeout", "message": "timed out"})

    update = agent._feedback_step(_state())

    assert "LIMIT" in update["feedback_task"]


def test_a_boolean_answer_counts_as_answered(monkeypatch):
    agent = _feedback_agent(monkeypatch, {"status": "ok", "response": {"boolean": False}})

    update = agent._feedback_step(_state("ASK { ?s ?p ?o }"))

    assert update["query_accepted"] is True
    assert "false" in update["feedback_task"].lower()


DBLP_PREFIXES = [
    {"dblp": "PREFIX dblp: <https://dblp.org/rdf/schema#>"},
    {"schema": "PREFIX schema: <https://schema.org/>"},
]


def _diagnosis_agent(monkeypatch, known_uris):
    """An agent whose endpoint knows exactly `known_uris`."""
    agent = _bare_agent("en")
    agent.sparql_endpoint = "http://example.org/sparql"
    agent.sparql_prefixes = DBLP_PREFIXES

    def fake_execute(query, endpoint_url, prefixes=None, timeout=None):
        uri = re.search(r"<([^>]+)>", query).group(1)
        return {"status": "ok", "response": {"boolean": uri in known_uris}}

    monkeypatch.setattr(llm_agent_base, "execute", fake_execute)
    return agent


def test_query_uris_expands_prefixed_names():
    agent = _bare_agent("en")
    agent.sparql_prefixes = DBLP_PREFIXES
    uris = agent._query_uris("SELECT ?y WHERE { ?s dblp:title ?t ; schema:yearOfPublication ?y }")
    assert "https://dblp.org/rdf/schema#title" in uris
    assert "https://schema.org/yearOfPublication" in uris


def test_query_uris_reads_prefixes_declared_in_the_query():
    agent = _bare_agent("en")
    agent.sparql_prefixes = []
    query = "PREFIX ex: <http://ex.org/> SELECT ?s WHERE { ?s ex:knows ?o }"
    assert "http://ex.org/knows" in agent._query_uris(query)


def test_query_uris_ignores_colons_inside_literals():
    agent = _bare_agent("en")
    agent.sparql_prefixes = DBLP_PREFIXES
    query = 'SELECT ?s WHERE { ?s dblp:title "A study: part two" }'
    assert agent._query_uris(query) == ["https://dblp.org/rdf/schema#title"]


def test_query_uris_keeps_full_uris_and_drops_datatypes():
    agent = _bare_agent("en")
    agent.sparql_prefixes = []
    query = ('SELECT ?s WHERE { ?s <http://ex.org/p> "1"^^'
             '<http://www.w3.org/2001/XMLSchema#integer> }')
    assert agent._query_uris(query) == ["http://ex.org/p"]


def test_diagnose_empty_names_the_uris_the_graph_does_not_know(monkeypatch):
    agent = _diagnosis_agent(monkeypatch, {"https://dblp.org/rdf/schema#title"})
    query = "SELECT ?y WHERE { ?s dblp:title ?t ; schema:yearOfPublication ?y }"
    assert agent._diagnose_empty(query) == ["https://schema.org/yearOfPublication"]


def test_diagnose_empty_reports_nothing_when_every_uri_exists(monkeypatch):
    agent = _diagnosis_agent(monkeypatch, {"https://dblp.org/rdf/schema#title"})
    assert agent._diagnose_empty("SELECT ?t WHERE { ?s dblp:title ?t }") == []


def test_empty_feedback_includes_the_diagnosis(monkeypatch):
    agent = _bare_agent("en")
    agent.max_feedback_rounds = 3
    agent.sparql_endpoint = "http://example.org/sparql"
    agent.sparql_prefixes = DBLP_PREFIXES

    def fake_execute(query=None, endpoint_url=None, prefixes=None, timeout=None):
        if query.lstrip().startswith("ASK"):
            uri = re.search(r"<([^>]+)>", query).group(1)
            return {"status": "ok", "response": {"boolean": "dblp.org" in uri}}
        return {"status": "empty", "response": {}}

    monkeypatch.setattr(llm_agent_base, "execute", fake_execute)

    update = agent._feedback_step(_state("SELECT ?y WHERE { ?s schema:yearOfPublication ?y }"))

    assert "do not occur in this knowledge graph" in update["feedback_task"]
    assert "https://schema.org/yearOfPublication" in update["feedback_task"]


def test_a_missing_pool_is_a_cold_start_not_a_failure(tmp_path, monkeypatch, caplog):
    """Large pools are not kept in the repository, so the index may be absent."""
    agent = _bare_agent("en")
    agent.agent_name = "test"
    agent.icl_dataset_template = str(tmp_path / "icl_{lang}.json")
    agent.icl_lang = "en"
    agent.icl_db = None
    agent.icl_json_data = ["stale"]
    (tmp_path / "icl_en.json").write_text('[{"question": "q", "sparql": "SELECT 1"}]',
                                          encoding="utf-8")

    with caplog.at_level("WARNING"):
        agent._load_icl_pool("en")

    assert agent.icl_db is None, "no index means no retrieval, not a crash"
    assert agent.icl_json_data == []
    assert "build_experience_pool" in caplog.text


def test_placeholder_iris_are_detected():
    agent = _bare_agent("en")
    query = "ASK { <author-uri> <https://dblp.org/rdf/schema#authoredBy> ?paper }"
    assert agent._placeholder_uris(query) == ["author-uri"]


def test_absolute_iris_are_not_placeholders():
    agent = _bare_agent("en")
    query = "SELECT ?p WHERE { <https://dblp.org/pid/07/4780> ?p ?o }"
    assert agent._placeholder_uris(query) == []


def test_a_placeholder_query_is_never_executed(monkeypatch):
    """An unsubstituted IRI is a relative IRI: legal SPARQL, and an ASK over it
    answers `false`, which would otherwise pass as a real answer."""
    def unreachable(**kwargs):
        raise AssertionError("a placeholder query must not reach the endpoint")

    agent = _bare_agent("en")
    agent.max_feedback_rounds = 3
    agent.sparql_endpoint = "http://example.org/sparql"
    agent.sparql_prefixes = []
    monkeypatch.setattr(llm_agent_base, "execute", unreachable)

    update = agent._feedback_step(_state("ASK { <author-uri> ?p ?o }"))

    assert update["query_accepted"] is False
    assert update["best_status"] == "placeholder"
    assert "<author-uri>" in update["feedback_task"]
    assert "Substitute the actual URIs" in update["feedback_task"]


def test_a_placeholder_never_becomes_the_best_draft():
    agent = _bare_agent("en")
    state = {"best_query": "REAL", "best_status": "empty"}
    assert agent._remember_candidate(state, "ASK { <uri> ?p ?o }", "placeholder") == {}


URI_RESULT = {"status": "ok", "response": {"results": {"bindings": [
    {"x": {"type": "uri", "value": "http://ex.org/a"}}]}}}
COUNT_RESULT = {"status": "ok", "response": {"results": {"bindings": [
    {"n": {"type": "literal", "value": "42",
           "datatype": "http://www.w3.org/2001/XMLSchema#integer"}}]}}}


def _eat_state(expected, confidence=0.95):
    state = _state()
    state["expected_answer_type"] = expected
    state["eat_confidence"] = confidence
    return state


def test_answer_type_gate_accepts_a_matching_result():
    agent = _bare_agent("en")
    agent.eat_gate_confidence = 0.8
    state = _eat_state("http://www.w3.org/2001/XMLSchema#integer")
    matches, observed = agent._answer_type_matches(state, COUNT_RESULT)
    assert matches is True
    assert eat_group(observed) == eat_group("integer")


def test_answer_type_gate_rejects_a_resource_where_a_number_was_asked_for():
    agent = _bare_agent("en")
    agent.eat_gate_confidence = 0.8
    state = _eat_state("http://www.w3.org/2001/XMLSchema#integer")
    matches, observed = agent._answer_type_matches(state, URI_RESULT)
    assert matches is False
    assert observed == "uri"


def test_answer_type_gate_stays_silent_below_the_confidence_threshold():
    agent = _bare_agent("en")
    agent.eat_gate_confidence = 0.8
    state = _eat_state("http://www.w3.org/2001/XMLSchema#integer", confidence=0.4)
    assert agent._answer_type_matches(state, URI_RESULT)[0] is True


def test_answer_type_gate_stays_silent_without_a_prediction():
    agent = _bare_agent("en")
    agent.eat_gate_confidence = 0.8
    assert agent._answer_type_matches(_state(), URI_RESULT)[0] is True


def test_answer_type_gate_stays_silent_on_unknown_types():
    agent = _bare_agent("en")
    agent.eat_gate_confidence = 0.8
    state = _eat_state("http://example.org/SomeMadeUpType")
    assert agent._answer_type_matches(state, URI_RESULT)[0] is True


def test_type_mismatch_triggers_a_repair_round(monkeypatch):
    agent = _feedback_agent(monkeypatch, URI_RESULT)
    agent.eat_gate_confidence = 0.8

    update = agent._feedback_step(_eat_state("http://www.w3.org/2001/XMLSchema#integer"))

    assert update["query_accepted"] is False, "an executable query can still answer the wrong question"
    assert update["best_status"] == "type_mismatch"
    assert "returned uri" in update["feedback_task"]
    assert "project the value the question asks for" in update["feedback_task"]


def test_a_type_mismatch_outranks_an_empty_result():
    agent = _bare_agent("en")
    state = {"best_query": "EMPTY_ONE", "best_status": "empty"}
    assert agent._remember_candidate(state, "WRONG_TYPE", "type_mismatch") == {
        "best_query": "WRONG_TYPE", "best_status": "type_mismatch"}


def test_the_best_draft_is_kept_when_a_repair_regresses():
    agent = _bare_agent("en")

    # an executable-but-empty draft, then a repair that does not even parse
    first = agent._remember_candidate({}, "GOOD", "empty")
    assert first == {"best_query": "GOOD", "best_status": "empty"}

    state = {"best_query": "GOOD", "best_status": "empty"}
    assert agent._remember_candidate(state, "BROKEN", "syntax_error") == {}, \
        "a worse draft must not replace the best one"

    assert agent._remember_candidate(state, "BETTER", "ok") == \
        {"best_query": "BETTER", "best_status": "ok"}


def test_prompt_modules_may_override_a_repair_hint():
    agent = _bare_agent("en")
    agent.prompts = SimpleNamespace(repair_hints={"empty": "KG-specific advice"})
    assert agent._repair_hint("empty") == "KG-specific advice"
    assert "parsed" in agent._repair_hint("syntax_error"), "others fall back to the defaults"


def test_plan_step_retries_once_then_degrades():
    agent = _bare_agent("en")
    calls = []

    class FailingLLM:
        def invoke(self, prompt):
            calls.append(prompt)
            raise RuntimeError("boom")

    agent.plan_llm = FailingLLM()
    result = agent._plan_step({"input": "who?"})
    assert len(calls) == 2
    assert result["plan_degraded"] is True
    assert result["plan"] == [agent.prompts.last_task["en"]]


def test_shared_embeddings_are_cached_per_model_name(monkeypatch):
    created = []

    class FakeEmbeddings:
        def __init__(self, **kwargs):
            created.append(kwargs["model_name"])

    monkeypatch.setattr(llm_agent_base, "HuggingFaceEmbeddings", FakeEmbeddings)
    monkeypatch.setattr(llm_agent_base, "_embeddings_cache", {})

    first = llm_agent_base.get_shared_embeddings("model-a")
    second = llm_agent_base.get_shared_embeddings("model-a")
    other = llm_agent_base.get_shared_embeddings("model-b")

    assert first is second
    assert first is not other
    assert created == ["model-a", "model-b"]


def test_dbpedia_agent_configuration():
    assert LLMAgentDBpedia.agent_name == "dbpedia"
    assert LLMAgentDBpedia.endpoint_env_var == "DBPEDIA_SPARQL_ENDPOINT"
    assert "qald_9_plus_train_dbpedia" in LLMAgentDBpedia.icl_dataset_template
    assert [t.name for t in LLMAgentDBpedia.default_tools] == ["dbpedia_el"]
    assert LLMAgentDBpedia.use_eat_step is True
    assert LLMAgentDBpedia.prompts.system_prompt["en"]


def test_corporate_agent_configuration():
    assert LLMAgentCorporate.agent_name == "corporate"
    assert LLMAgentCorporate.endpoint_env_var == "CORPORATE_SPARQL_ENDPOINT"
    assert "corporate" in LLMAgentCorporate.icl_dataset_template
    assert [t.name for t in LLMAgentCorporate.default_tools] == ["corporate_el", "corporate_rel"]
    assert LLMAgentCorporate.use_eat_step is False
    assert "pv:Hardware" in LLMAgentCorporate.fallback_query


def test_wikidata_agent_configuration():
    assert LLMAgentWikidata.agent_name == "wikidata"
    assert LLMAgentWikidata.endpoint_env_var == "WIKIDATA_SPARQL_ENDPOINT"
    assert "qald_9_plus_train_wikidata" in LLMAgentWikidata.icl_dataset_template
    assert [t.name for t in LLMAgentWikidata.default_tools] == ["wikidata_el", "wikidata_rel"]
    assert LLMAgentWikidata.use_eat_step is True
    assert "wdt:P31" in LLMAgentWikidata.fallback_query
    assert LLMAgentWikidata.prompts.system_prompt["en"]


def test_wikidata_prefixes_cover_the_statement_namespaces():
    names = [list(p.keys())[0] for p in LLMAgentWikidata.sparql_prefixes]
    for expected in ("wd", "wdt", "p", "ps", "pq"):
        assert expected in names


PROFILE_WITH_VOCAB = {
    "properties": [{"uri": "https://dblp.org/rdf/schema#authoredBy", "label": "authoredBy"}],
    "classes": [{"uri": "https://dblp.org/rdf/schema#Publication", "label": "Publication"}],
    "label_properties": ["http://www.w3.org/2000/01/rdf-schema#label"],
}


def _grounding_agent(monkeypatch, labels):
    """An agent whose endpoint reports `labels` for the URIs asked about."""
    agent = _bare_agent("en")
    agent.max_feedback_rounds = 3
    agent.eat_gate_confidence = 0.8
    agent.sparql_endpoint = "http://example.org/sparql"
    agent.sparql_prefixes = []
    agent.profile = PROFILE_WITH_VOCAB

    def fake_execute(query=None, endpoint_url=None, prefixes=None, timeout=None):
        if "VALUES ?s" in query:
            return {"status": "ok", "response": {"results": {"bindings": [
                {"s": {"value": uri}, "l": {"value": label}}
                for uri, label in labels.items()]}}}
        return {"status": "ok", "response": {"results": {"bindings": [
            {"a": {"type": "uri", "value": "http://ex.org/answer"}}]}}}

    monkeypatch.setattr(llm_agent_base, "execute", fake_execute)
    return agent


def test_a_uri_the_question_never_mentions_is_rejected(monkeypatch):
    """An invented URI often exists and returns rows, which is not an answer."""
    agent = _grounding_agent(monkeypatch, {"https://dblp.org/pid/04/4741": "Sergio Rodrigues"})
    state = _state("SELECT ?a WHERE { ?a <https://dblp.org/rdf/schema#authoredBy> "
                   "<https://dblp.org/pid/04/4741> }")
    state["input"] = "Which papers did the author Kawasaki, H. write?"

    update = agent._feedback_step(state)

    assert update["query_accepted"] is False
    assert update["best_status"] == "ungrounded"
    assert "Sergio Rodrigues" in update["feedback_task"]
    assert "Never guess a URI" in update["feedback_task"]


def test_a_uri_the_question_does_mention_is_accepted(monkeypatch):
    agent = _grounding_agent(monkeypatch, {"https://dblp.org/pid/07/4780": "Andreas Both 0001"})
    state = _state("SELECT ?a WHERE { ?a <https://dblp.org/rdf/schema#authoredBy> "
                   "<https://dblp.org/pid/07/4780> }")
    state["input"] = "Which papers did Andreas Both write?"

    assert agent._feedback_step(state)["query_accepted"] is True


def test_vocabulary_uris_are_not_expected_in_the_question(monkeypatch):
    """A question says "papers", not "authoredBy"."""
    agent = _grounding_agent(monkeypatch, {})
    ungrounded = agent._ungrounded_uris(
        "SELECT ?a WHERE { ?a <https://dblp.org/rdf/schema#authoredBy> ?b }",
        "Which papers did someone write?")
    assert ungrounded == []


def test_grounding_stays_silent_when_no_label_is_known(monkeypatch):
    """Without a label there is no evidence, so no repair round is triggered."""
    agent = _grounding_agent(monkeypatch, {})
    ungrounded = agent._ungrounded_uris(
        "SELECT ?a WHERE { ?a ?p <http://ex.org/unlabelled> }", "anything")
    assert ungrounded == []
