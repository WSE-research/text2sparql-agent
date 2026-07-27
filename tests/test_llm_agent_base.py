import pytest

from langgraph.graph import END

from services import llm_agent_base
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


def test_feedback_router():
    router = LLMAgentBase._feedback_router
    assert router(None, {"plan": ["next step"], "gave_feedback": False}) == "agent"
    assert router(None, {"plan": [], "gave_feedback": False}) == "feedback"
    assert router(None, {"plan": [], "gave_feedback": True}) == END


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
