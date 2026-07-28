from services import kg_tools
from services.kg_tools import _tokens, _match_profile_vocabulary, build_kg_tools

PROFILE = {
    "label_properties": ["http://www.w3.org/2000/01/rdf-schema#label"],
    "fulltext": [],
    "properties": [
        {"uri": "https://dblp.org/rdf/schema#authoredBy", "label": "authoredBy"},
        {"uri": "https://dblp.org/rdf/schema#publishedIn", "label": "publishedIn"},
        {"uri": "http://purl.obolibrary.org/obo/chebi#has_functional_parent",
         "label": "has_functional_parent"},
    ],
    "classes": [],
}


def ok(bindings):
    return {"status": "ok", "response": {"results": {"bindings": bindings}}}


def test_tokens_split_camel_case_and_snake_case():
    assert _tokens("authoredBy") == ["authored", "by"]
    assert _tokens("has_functional_parent") == ["has", "functional", "parent"]
    assert _tokens("published In Year") == ["published", "in", "year"]


def test_profile_matching_finds_camel_case_properties():
    matches = _match_profile_vocabulary(PROFILE, "authored by", "properties")
    assert matches[0]["uri"] == "https://dblp.org/rdf/schema#authoredBy"


def test_profile_matching_prefers_the_tighter_candidate():
    matches = _match_profile_vocabulary(PROFILE, "has functional parent", "properties")
    assert matches[0]["uri"].endswith("has_functional_parent")


def test_profile_matching_returns_nothing_without_shared_tokens():
    assert _match_profile_vocabulary(PROFILE, "completely unrelated", "properties") == []


def test_relation_linking_uses_the_profile_without_querying(monkeypatch):
    calls = []
    monkeypatch.setattr(kg_tools, "execute",
                        lambda *a, **kw: calls.append(a) or ok([]))

    _, relation_tool = build_kg_tools("http://ex.org/sparql", PROFILE)
    result = relation_tool.invoke({"rel_list": ["authored by"]})

    assert result[0]["uri"].endswith("authoredBy")
    assert calls == [], "a profiled property must not cost an endpoint round-trip"


def test_relation_linking_falls_back_to_the_endpoint(monkeypatch):
    monkeypatch.setattr(kg_tools, "execute", lambda *a, **kw: ok([
        {"uri": {"value": "http://ex.org/p/unknown"}, "label": {"value": "unknown"}},
    ]))

    _, relation_tool = build_kg_tools("http://ex.org/sparql", PROFILE)
    result = relation_tool.invoke({"rel_list": ["nothing profiled matches this"]})

    assert result[0]["uri"] == "http://ex.org/p/unknown"


def test_entity_linking_queries_the_endpoint(monkeypatch):
    queries = []

    def fake_execute(query, endpoint_url, **kwargs):
        queries.append(query)
        return ok([{"uri": {"value": "http://ex.org/e/1"}, "label": {"value": "Berlin"}}])

    monkeypatch.setattr(kg_tools, "execute", fake_execute)

    entity_tool, _ = build_kg_tools("http://ex.org/sparql", PROFILE)
    result = entity_tool.invoke({"ne_list": ["Berlin"]})

    assert result == [{"label": "Berlin", "uri": "http://ex.org/e/1"}]
    assert "berlin" in queries[0].lower()


def test_entity_linking_escapes_quotes(monkeypatch):
    queries = []
    monkeypatch.setattr(kg_tools, "execute",
                        lambda query, **kw: queries.append(query) or ok([]))

    entity_tool, _ = build_kg_tools("http://ex.org/sparql", PROFILE)
    entity_tool.invoke({"ne_list": ['say "hi"']})

    assert '\\"hi\\"' in queries[0]
    assert not any(line.count('"') % 2 for line in queries[0].splitlines())


def test_linking_survives_endpoint_failures(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("endpoint down")

    monkeypatch.setattr(kg_tools, "execute", boom)

    entity_tool, _ = build_kg_tools("http://ex.org/sparql", PROFILE)
    assert entity_tool.invoke({"ne_list": ["Berlin"]}) == []


def test_linking_caps_the_number_of_terms(monkeypatch):
    seen = []
    monkeypatch.setattr(kg_tools, "execute",
                        lambda query, **kw: seen.append(query) or ok([]))

    entity_tool, _ = build_kg_tools("http://ex.org/sparql", PROFILE)
    entity_tool.invoke({"ne_list": [f"term{i}" for i in range(20)]})

    # one query per label property per term, for at most MAX_TERMS terms
    assert len(seen) <= kg_tools.MAX_TERMS * 2


def test_full_text_extension_is_used_when_available(monkeypatch):
    queries = []
    monkeypatch.setattr(kg_tools, "execute",
                        lambda query, **kw: queries.append(query) or ok([]))

    profile = dict(PROFILE, fulltext=["qlever_contains_word"])
    entity_tool, _ = build_kg_tools("http://ex.org/sparql", profile)
    entity_tool.invoke({"ne_list": ["Berlin"]})

    assert any("ql:contains-word" in q for q in queries)


def test_the_cheapest_lookup_is_tried_first(monkeypatch):
    queries = []
    monkeypatch.setattr(kg_tools, "execute",
                        lambda query, **kw: queries.append(query) or ok([]))

    profile = dict(PROFILE, fulltext=["qlever_contains_word"])
    entity_tool, _ = build_kg_tools("http://ex.org/sparql", profile)
    entity_tool.invoke({"ne_list": ["Berlin"]})

    # an exact match is index-backed; the substring scan is linear and last
    assert "VALUES ?label" in queries[0]
    assert "CONTAINS" in queries[-1]


def test_an_exact_match_stops_the_search(monkeypatch):
    queries = []

    def fake_execute(query, **kwargs):
        queries.append(query)
        return ok([{"uri": {"value": "http://ex.org/e/1"}, "label": {"value": "Berlin"}}])

    monkeypatch.setattr(kg_tools, "execute", fake_execute)

    entity_tool, _ = build_kg_tools("http://ex.org/sparql", PROFILE)
    assert entity_tool.invoke({"ne_list": ["Berlin"]}) == [
        {"label": "Berlin", "uri": "http://ex.org/e/1"}]
    assert len(queries) == 1, "no further lookups once a term is resolved"


def test_a_timed_out_scan_falls_through_to_the_next_strategy(monkeypatch):
    def fake_execute(query, **kwargs):
        if "VALUES ?label" in query:
            return {"status": "timeout", "message": "too slow"}
        return ok([{"uri": {"value": "http://ex.org/e/2"}, "label": {"value": "Berlin"}}])

    monkeypatch.setattr(kg_tools, "execute", fake_execute)

    entity_tool, _ = build_kg_tools("http://ex.org/sparql", PROFILE)
    assert entity_tool.invoke({"ne_list": ["Berlin"]})[0]["uri"] == "http://ex.org/e/2"
