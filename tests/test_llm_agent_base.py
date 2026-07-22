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
