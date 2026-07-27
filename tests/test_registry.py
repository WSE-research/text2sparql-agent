import pytest

from services.registry import load_registry, resolve

REGISTRY = {
    "urn:known": {"endpoint": "http://known.example/sparql", "agent": "dbpedia",
                  "icl": "./data/datasets/x_{lang}.json"},
    "urn:generic": {"endpoint": "http://generic.example/sparql"},
}


def test_shipped_registry_is_loadable_and_complete():
    registry = load_registry()
    assert registry, "data/datasets.yaml should ship with entries"
    for dataset_id, entry in registry.items():
        assert entry["endpoint"].startswith("http"), dataset_id


def test_missing_registry_file_is_not_fatal(tmp_path):
    assert load_registry(str(tmp_path / "absent.yaml")) == {}


def test_entry_without_endpoint_is_rejected(tmp_path):
    path = tmp_path / "datasets.yaml"
    path.write_text("datasets:\n  urn:broken:\n    agent: dbpedia\n", encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        load_registry(str(path))
    assert "urn:broken" in str(exc.value)


def test_known_dataset_resolves_to_its_agent_and_endpoint():
    info = resolve("urn:known", registry=REGISTRY)
    assert info["agent"] == "dbpedia"
    assert info["endpoint"] == "http://known.example/sparql"
    assert info["icl"].endswith("_{lang}.json")
    assert info["known"] is True


def test_registered_dataset_without_agent_resolves_generically():
    info = resolve("urn:generic", registry=REGISTRY)
    assert info["agent"] is None
    assert info["endpoint"] == "http://generic.example/sparql"


def test_unknown_dataset_without_endpoint_is_unservable():
    assert resolve("urn:nope", registry=REGISTRY) is None


def test_unknown_dataset_with_endpoint_is_servable():
    info = resolve("urn:nope", endpoint="http://new.example/sparql", registry=REGISTRY)
    assert info == {"endpoint": "http://new.example/sparql", "agent": None,
                    "icl": None, "known": False}


def test_injected_endpoint_overrides_the_registered_one_and_its_agent():
    info = resolve("urn:known", endpoint="http://other.example/sparql", registry=REGISTRY)
    assert info["endpoint"] == "http://other.example/sparql"
    assert info["agent"] is None, ("the specialized agent describes the registered "
                                   "graph, which the caller has replaced")


def test_repeating_the_registered_endpoint_keeps_the_specialized_agent():
    info = resolve("urn:known", endpoint="http://known.example/sparql", registry=REGISTRY)
    assert info["agent"] == "dbpedia"
