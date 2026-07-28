import json
import os

from services import kg_profile
from services.kg_profile import (
    _Budget, derive_prefixes, split_namespace, build_profile, get_profile,
    sample_classes, sample_properties, detect_fulltext,
)


class FakeEndpoint:
    """Answers probe queries from a list of (match, bindings, error) rules."""

    def __init__(self, rules):
        self.rules = rules
        self.asked = []

    def __call__(self, endpoint, query, budget, timeout=None):
        self.asked.append(query)
        for match, bindings, error in self.rules:
            if match in query:
                return bindings, error
        return [], None


def uri_binding(var, value, count=None):
    binding = {var: {"type": "uri", "value": value}}
    if count is not None:
        binding["n"] = {"value": str(count)}
    return binding


def test_split_namespace_handles_hash_and_slash():
    assert split_namespace("http://ex.org/ns#Term") == ("http://ex.org/ns#", "Term")
    assert split_namespace("http://ex.org/path/Term") == ("http://ex.org/path/", "Term")


def test_derive_prefixes_names_well_known_namespaces():
    prefixes = derive_prefixes([
        "http://www.wikidata.org/prop/direct/P31",
        "http://www.w3.org/2000/01/rdf-schema#label",
    ])
    names = [list(p)[0] for p in prefixes]
    assert "wdt" in names and "rdfs" in names


def test_derive_prefixes_generates_readable_names_for_unknown_namespaces():
    prefixes = derive_prefixes(["https://dblp.org/rdf/schema#Publication"] * 2)
    declaration = list(prefixes[0].values())[0]
    assert declaration.startswith("PREFIX ")
    assert "<https://dblp.org/rdf/schema#>" in declaration


def test_derive_prefixes_does_not_reuse_a_name():
    prefixes = derive_prefixes([
        "http://a.example/schema#X", "http://b.example/schema#Y",
    ])
    names = [list(p)[0] for p in prefixes]
    assert len(names) == len(set(names))


def test_fulltext_requires_results_not_just_absence_of_errors(monkeypatch):
    # an engine ignoring the extension answers with zero rows and no error
    monkeypatch.setattr(kg_profile, "_ask", FakeEndpoint([
        ("ql:contains-word", [uri_binding("s", "http://ex.org/x")], None),
    ]))
    assert detect_fulltext("http://ex.org/sparql", _Budget(10)) == ["qlever_contains_word"]


def test_class_sampling_falls_through_to_the_next_strategy(monkeypatch):
    monkeypatch.setattr(kg_profile, "_ask", FakeEndpoint([
        ("COUNT(?s)", None, "timed out"),
        ("owl:Class", [uri_binding("c", "http://ex.org/Person")], None),
    ]))
    classes, strategy = sample_classes("http://ex.org/sparql", _Budget(10))
    assert strategy == "schema"
    assert classes[0]["uri"] == "http://ex.org/Person"


def test_property_sampling_uses_counts_when_available(monkeypatch):
    monkeypatch.setattr(kg_profile, "_ask", FakeEndpoint([
        ("COUNT(*)", [uri_binding("p", "http://ex.org/knows", count=42)], None),
    ]))
    properties, strategy = sample_properties("http://ex.org/sparql", _Budget(10))
    assert strategy == "counted"
    assert properties[0]["count"] == 42


def test_sampling_skips_triplestore_internal_vocabulary(monkeypatch):
    monkeypatch.setattr(kg_profile, "_ask", FakeEndpoint([
        ("COUNT(?s)", [
            uri_binding("c", "http://www.openlinksw.com/schemas/virtrdf#QuadMapFormat", 999),
            uri_binding("c", "http://ex.org/Person", 5),
        ], None),
    ]))
    classes, _ = sample_classes("http://ex.org/sparql", _Budget(10))
    assert [c["uri"] for c in classes] == ["http://ex.org/Person"]


def test_unreachable_endpoint_still_yields_a_profile(monkeypatch):
    monkeypatch.setattr(kg_profile, "_ask", FakeEndpoint([
        ("SELECT ?s WHERE", None, "HTTP Error 502: Bad Gateway"),
    ]))
    profile = build_profile("http://ex.org/sparql")
    assert profile["reachable"] is False
    assert profile["classes"] == [] and profile["prefixes"] == []
    assert "502" in profile["errors"][0]


def test_profile_is_cached_and_reused(monkeypatch, tmp_path):
    monkeypatch.setattr(kg_profile, "PROFILE_DIR", str(tmp_path))
    calls = []

    def fake_build(endpoint, budget_s=None):
        calls.append(endpoint)
        return {"endpoint": endpoint, "reachable": True, "classes": []}

    monkeypatch.setattr(kg_profile, "build_profile", fake_build)

    first = get_profile("http://ex.org/sparql")
    second = get_profile("http://ex.org/sparql")

    assert first == second
    assert calls == ["http://ex.org/sparql"], "the cached profile must not be rebuilt"
    assert len(os.listdir(tmp_path)) == 1


def test_refresh_rebuilds_the_cached_profile(monkeypatch, tmp_path):
    monkeypatch.setattr(kg_profile, "PROFILE_DIR", str(tmp_path))
    calls = []
    monkeypatch.setattr(kg_profile, "build_profile",
                        lambda endpoint, budget_s=None: calls.append(endpoint) or {"endpoint": endpoint})

    get_profile("http://ex.org/sparql")
    get_profile("http://ex.org/sparql", refresh=True)

    assert len(calls) == 2


def test_cached_profile_is_valid_json(monkeypatch, tmp_path):
    monkeypatch.setattr(kg_profile, "PROFILE_DIR", str(tmp_path))
    monkeypatch.setattr(kg_profile, "build_profile",
                        lambda endpoint, budget_s=None: {"endpoint": endpoint, "prefixes": []})

    get_profile("http://ex.org/sparql")
    written = os.path.join(tmp_path, os.listdir(tmp_path)[0])
    with open(written, encoding="utf-8") as f:
        assert json.load(f)["endpoint"] == "http://ex.org/sparql"


def test_label_properties_include_the_graphs_own_naming_property(monkeypatch):
    monkeypatch.setattr(kg_profile, "_ask", FakeEndpoint([
        ("dblp.org/rdf/schema#title", [{"o": {"type": "literal", "value": "A paper"}}], None),
        ("rdf-schema#label", [{"o": {"type": "literal", "value": "A label"}}], None),
    ]))
    properties = [{"uri": "https://dblp.org/rdf/schema#title", "label": "title"},
                  {"uri": "https://dblp.org/rdf/schema#authoredBy", "label": "authoredBy"}]

    found = kg_profile.detect_label_properties("http://ex.org/sparql", _Budget(10), properties)

    assert "https://dblp.org/rdf/schema#title" in found, (
        "a narrow KG-specific title property is what makes label search affordable")
    assert "https://dblp.org/rdf/schema#authoredBy" not in found


def test_label_property_detection_ignores_properties_without_data(monkeypatch):
    monkeypatch.setattr(kg_profile, "_ask", FakeEndpoint([
        ("ex.org/name", [], None),
    ]))
    properties = [{"uri": "http://ex.org/name", "label": "name"}]
    assert kg_profile.detect_label_properties("http://ex.org/sparql", _Budget(10), properties) == []
