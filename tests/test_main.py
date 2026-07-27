import pytest
from fastapi.testclient import TestClient

import main


class FakeAgent:
    def __init__(self):
        self.questions = []

    def generate(self, question):
        self.questions.append(question)
        return {"query": "SELECT ?s WHERE { ?s ?p ?o }", "fallback": False, "error": None}


@pytest.fixture
def client(monkeypatch):
    fakes = {cls: FakeAgent() for cls in set(main.DATASET_AGENT_CLASSES.values())}
    monkeypatch.setattr(main, "_agent_instances",
                        {(cls, "en"): fake for cls, fake in fakes.items()})
    return TestClient(main.app), fakes


def test_every_known_dataset_routes_to_an_agent(client):
    test_client, _ = client
    for dataset in main.KNOWN_DATASETS:
        response = test_client.get("/api", params={"question": "q?", "dataset": dataset})
        assert response.status_code == 200, dataset
        body = response.json()
        assert body["dataset"] == dataset
        assert body["question"] == "q?"
        assert body["lang"] == "en"
        assert body["query"] == "SELECT ?s WHERE { ?s ?p ?o }"
        assert body["fallback"] is False


def test_pseudo_ids_route_to_the_dbpedia_agent(client):
    test_client, fakes = client
    test_client.get("/api", params={"question": "who?", "dataset": "urn:kgqa:qald-9-plus-test-dbpedia"})
    test_client.get("/api", params={"question": "what?", "dataset": "urn:kgqa:lc-quad-1-test-dbpedia"})
    assert fakes[main.LLMAgentDBpedia].questions == ["who?", "what?"]
    assert fakes[main.LLMAgentCorporate].questions == []


def test_corporate_datasets_route_to_the_corporate_agent(client):
    test_client, fakes = client
    test_client.get("/api", params={"question": "q?", "dataset": "https://text2sparql.aksw.org/2025/corporate/"})
    test_client.get("/api", params={"question": "q?", "dataset": "https://text2sparql.aksw.org/2026/corporate/"})
    assert len(fakes[main.LLMAgentCorporate].questions) == 2
    assert fakes[main.LLMAgentDBpedia].questions == []


def test_wikidata_datasets_route_to_the_wikidata_agent(client):
    test_client, fakes = client
    test_client.get("/api", params={"question": "q?", "dataset": "https://text2sparql.aksw.org/2026/wikidata/"})
    test_client.get("/api", params={"question": "q?", "dataset": "urn:kgqa:qald-9-plus-test-wikidata"})
    assert len(fakes[main.LLMAgentWikidata].questions) == 2
    assert fakes[main.LLMAgentDBpedia].questions == []
    assert fakes[main.LLMAgentCorporate].questions == []


def test_unknown_dataset_returns_404(client):
    test_client, fakes = client
    response = test_client.get("/api", params={"question": "q?", "dataset": "https://example.org/unknown/"})
    assert response.status_code == 404
    assert all(fake.questions == [] for fake in fakes.values())


def test_get_agent_instantiates_one_instance_per_class_and_lang(monkeypatch):
    class StubAgent:
        instances = 0
        langs = []

        def __init__(self, lang="en"):
            StubAgent.instances += 1
            StubAgent.langs.append(lang)

    monkeypatch.setattr(main, "DATASET_AGENT_CLASSES", {"d1": StubAgent, "d2": StubAgent})
    monkeypatch.setattr(main, "_agent_instances", {})

    first = main.get_agent("d1")
    second = main.get_agent("d2")
    german = main.get_agent("d1", "de")

    assert first is second
    assert first is not german
    assert main.get_agent("d1", "de") is german
    assert StubAgent.instances == 2
    assert StubAgent.langs == ["en", "de"]
    assert main.get_agent("unknown") is None


def test_lang_param_reaches_the_agent_factory(monkeypatch):
    class StubAgent:
        langs = []

        def __init__(self, lang="en"):
            StubAgent.langs.append(lang)

        def generate(self, question):
            return {"query": "Q", "fallback": True, "error": "x"}

    monkeypatch.setattr(main, "DATASET_AGENT_CLASSES", {"d1": StubAgent})
    monkeypatch.setattr(main, "_agent_instances", {})

    response = TestClient(main.app).get(
        "/api", params={"question": "q?", "dataset": "d1", "lang": "de"})
    body = response.json()
    assert StubAgent.langs == ["de"]
    assert body["lang"] == "de"
    assert body["fallback"] is True
