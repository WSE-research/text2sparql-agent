import pytest

from services import ld_utils
from services.ld_utils import extract_code_blocks, post_process, execute, prefixes_list


WIKIDATA_PREFIXES = [
    {"wd": "PREFIX wd: <http://www.wikidata.org/entity/>"},
    {"wdt": "PREFIX wdt: <http://www.wikidata.org/prop/direct/>"},
]


def test_extract_sparql_fenced_block():
    text = "Here is the query:\n```sparql\nSELECT ?s WHERE { ?s ?p ?o }\n```\nDone."
    assert extract_code_blocks(text) == ["\nSELECT ?s WHERE { ?s ?p ?o }\n"]


def test_extract_generic_fenced_block():
    text = "```\nSELECT ?s WHERE { ?s ?p ?o }\n```"
    assert extract_code_blocks(text) == ["\nSELECT ?s WHERE { ?s ?p ?o }\n"]


def test_post_process_adds_all_default_prefixes():
    query = "SELECT ?country WHERE { dbr:Berlin dbo:country ?country }"
    result = post_process(query)
    for pref in prefixes_list:
        assert list(pref.values())[0] in result
    assert result.endswith(query)


def test_post_process_does_not_duplicate_declared_prefixes():
    query = ("PREFIX dbo: <http://dbpedia.org/ontology/>\n"
             "SELECT ?country WHERE { dbr:Berlin dbo:country ?country }")
    result = post_process(query)
    assert result.count("PREFIX dbo:") == 1
    assert result.count("PREFIX dbr:") == 1


def test_post_process_honors_custom_prefix_list():
    query = "SELECT ?o WHERE { wd:Q64 wdt:P17 ?o }"
    result = post_process(query, prefixes=WIKIDATA_PREFIXES)
    assert "PREFIX wd:" in result
    assert "PREFIX wdt:" in result
    assert "dbo" not in result
    assert "pv" not in result


def test_post_process_with_empty_prefix_list_keeps_query_untouched():
    query = "SELECT ?s WHERE { ?s ?p ?o }"
    assert post_process(query, prefixes=[]) == query


def test_post_process_extracts_query_from_markdown():
    text = "The answer is:\n```sparql\nSELECT ?s WHERE { ?s ?p ?o }\n```"
    result = post_process(text, prefixes=[])
    assert result == "SELECT ?s WHERE { ?s ?p ?o }"


def test_post_process_raises_on_invalid_sparql():
    with pytest.raises(Exception):
        post_process("this is not a SPARQL query")


class _FakeSPARQLWrapper:
    last = None

    def __init__(self, endpoint):
        self.endpoint = endpoint
        self.query_text = None
        _FakeSPARQLWrapper.last = self

    def setQuery(self, query):
        self.query_text = query

    def setReturnFormat(self, fmt):
        pass

    def query(self):
        class _Result:
            def convert(self):
                return {"results": {"bindings": []}}
        return _Result()


class _BrokenSPARQLWrapper(_FakeSPARQLWrapper):
    def query(self):
        raise RuntimeError("MalformedQueryException: bad query")


def test_execute_applies_prefixes_and_returns_response(monkeypatch):
    monkeypatch.setattr(ld_utils, "SPARQLWrapper", _FakeSPARQLWrapper)
    result = execute("SELECT ?s WHERE { ?s rdf:type foaf:Person }",
                     endpoint_url="http://example.org/sparql")
    fake = _FakeSPARQLWrapper.last
    assert fake.endpoint == "http://example.org/sparql"
    assert fake.query_text.count("PREFIX rdf:") == 1
    assert fake.query_text.count("PREFIX foaf:") == 1
    assert result == {"results": {"bindings": []}}


def test_execute_honors_custom_prefixes(monkeypatch):
    monkeypatch.setattr(ld_utils, "SPARQLWrapper", _FakeSPARQLWrapper)
    execute("SELECT ?o WHERE { wd:Q64 wdt:P17 ?o }",
            endpoint_url="http://example.org/sparql", prefixes=WIKIDATA_PREFIXES)
    assert "PREFIX wd:" in _FakeSPARQLWrapper.last.query_text
    assert "dbo" not in _FakeSPARQLWrapper.last.query_text


def test_execute_returns_error_dict_on_failure(monkeypatch):
    monkeypatch.setattr(ld_utils, "SPARQLWrapper", _BrokenSPARQLWrapper)
    result = execute("SELECT ?s WHERE { ?s ?p ?o }",
                     endpoint_url="http://example.org/sparql")
    assert "error" in result
    assert "MalformedQueryException" in result["error"]
