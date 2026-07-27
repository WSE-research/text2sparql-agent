import pytest
from fastapi.testclient import TestClient

import main


class FakeAgent:
    def __init__(self, endpoint="http://example.org/sparql"):
        self.questions = []
        self.sparql_endpoint = endpoint

    def generate(self, question):
        self.questions.append(question)
        return {"query": "SELECT ?s WHERE { ?s ?p ?o }", "fallback": False, "error": None}


@pytest.fixture
def client(monkeypatch):
    """Every registered dataset served by a fake agent, keyed by agent name."""
    fakes = {name: FakeAgent() for name in main.AGENT_CLASSES}
    fakes["generic"] = FakeAgent()

    instances = {}
    for dataset, entry in main.DATASET_REGISTRY.items():
        key = (entry.get("agent") or "generic", entry["endpoint"], "en")
        instances[key] = fakes[entry.get("agent") or "generic"]
    monkeypatch.setattr(main, "_agent_instances", instances)
    return TestClient(main.app), fakes


def test_every_registered_dataset_routes_to_an_agent(client):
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
        assert body["endpoint"]


def test_datasets_route_to_their_configured_agent(client):
    test_client, fakes = client
    test_client.get("/api", params={"question": "who?", "dataset": "urn:kgqa:qald-9-plus-test-dbpedia"})
    test_client.get("/api", params={"question": "q?", "dataset": "https://text2sparql.aksw.org/2026/corporate/"})
    test_client.get("/api", params={"question": "wd?", "dataset": "https://text2sparql.aksw.org/2026/wikidata/"})

    assert fakes["dbpedia"].questions == ["who?"]
    assert fakes["corporate"].questions == ["q?"]
    assert fakes["wikidata"].questions == ["wd?"]


def test_registered_dataset_without_an_agent_uses_the_generic_agent(client):
    test_client, fakes = client
    test_client.get("/api", params={"question": "dblp?", "dataset": "urn:kgqa:dblp"})
    assert fakes["generic"].questions == ["dblp?"]


def test_unknown_dataset_without_an_endpoint_returns_404(client):
    test_client, fakes = client
    response = test_client.get("/api", params={"question": "q?", "dataset": "https://example.org/unknown/"})
    assert response.status_code == 404
    assert "endpoint" in response.json()["detail"]
    assert all(not fake.questions for fake in fakes.values())


def test_unknown_dataset_with_an_endpoint_is_served_generically(monkeypatch):
    built = []

    class StubGeneric:
        def __init__(self, endpoint, lang="en", icl_dataset_template=None):
            built.append((endpoint, lang))
            self.sparql_endpoint = endpoint

        def generate(self, question):
            return {"query": "SELECT ?x WHERE { ?x ?y ?z }", "fallback": False, "error": None}

    monkeypatch.setattr(main, "LLMAgentGeneric", StubGeneric)
    monkeypatch.setattr(main, "_agent_instances", {})

    response = TestClient(main.app).get("/api", params={
        "question": "q?",
        "dataset": "urn:kgqa:brand-new",
        "endpoint": "https://sparql.dblp.org/sparql",
    })

    assert response.status_code == 200
    assert built == [("https://sparql.dblp.org/sparql", "en")]
    assert response.json()["endpoint"] == "https://sparql.dblp.org/sparql"


def test_agents_are_cached_per_agent_endpoint_and_language(monkeypatch):
    class StubAgent:
        instances = 0

        def __init__(self, lang="en", endpoint=None):
            StubAgent.instances += 1
            self.lang = lang
            self.sparql_endpoint = endpoint or "http://example.org/sparql"

    monkeypatch.setattr(main, "AGENT_CLASSES", {"stub": StubAgent})
    monkeypatch.setattr(main, "DATASET_REGISTRY", {
        "d1": {"agent": "stub", "endpoint": "http://example.org/sparql"},
        "d2": {"agent": "stub", "endpoint": "http://example.org/sparql"},
    })
    monkeypatch.setattr(main, "_agent_instances", {})

    first = main.get_agent("d1")
    second = main.get_agent("d2")
    german = main.get_agent("d1", "de")

    assert first is second, "same agent and endpoint share one instance"
    assert first is not german, "a different language needs its own instance"
    assert StubAgent.instances == 2
    assert main.get_agent("unknown") is None


def test_injected_endpoint_reaches_the_specialized_agent(monkeypatch):
    built = []

    class StubSpecialized:
        instances = 0

        def __init__(self, lang="en", endpoint=None):
            StubSpecialized.instances += 1
            built.append(endpoint)
            self.sparql_endpoint = endpoint

    monkeypatch.setattr(main, "AGENT_CLASSES", {"stub": StubSpecialized})
    monkeypatch.setattr(main, "DATASET_REGISTRY", {
        "d1": {"agent": "stub", "endpoint": "http://registered.example/sparql"},
    })
    monkeypatch.setattr(main, "_agent_instances", {})

    main.get_agent("d1", "en", "http://mirror.example/sparql")
    main.get_agent("d1", "en", "http://mirror.example/sparql")

    assert built == ["http://mirror.example/sparql"], (
        "a mirror endpoint must be handed to the dataset's own agent, not the generic one")
    assert StubSpecialized.instances == 1, "the per-endpoint instance is reused"
