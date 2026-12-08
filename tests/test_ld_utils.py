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


def test_post_process_keeps_query_rdflib_cannot_parse():
    # an aggregate without AS: rdflib rejects it, several endpoints accept it;
    # the model's query must survive (it once became the static fallback query)
    q = "SELECT MIN(?y) WHERE { ?p dblp:yearOfPublication ?y }"
    out = post_process(q, prefixes=[{"dblp": "PREFIX dblp: <https://dblp.org/rdf/schema#>"}])
    assert out.endswith(q)
    assert out.startswith("PREFIX dblp: <https://dblp.org/rdf/schema#>")


class _FakeSPARQLWrapper:
    last = None
    result_json = {"results": {"bindings": []}}

    def __init__(self, endpoint, agent=None):
        self.endpoint = endpoint
        self.agent = agent
        self.query_text = None
        self.timeout = None
        self.only_conneg = None
        _FakeSPARQLWrapper.last = self

    def setQuery(self, query):
        self.query_text = query

    def setReturnFormat(self, fmt):
        pass

    def setTimeout(self, timeout):
        self.timeout = timeout

    def setOnlyConneg(self, value):
        self.only_conneg = value

    def query(self):
        result_json = self.result_json

        class _Result:
            def convert(self):
                return result_json
        return _Result()


class _PopulatedSPARQLWrapper(_FakeSPARQLWrapper):
    result_json = {"results": {"bindings": [{"s": {"type": "uri", "value": "http://example.org/x"}}]}}


class _AskSPARQLWrapper(_FakeSPARQLWrapper):
    result_json = {"head": {}, "boolean": False}


class _BrokenSPARQLWrapper(_FakeSPARQLWrapper):
    def query(self):
        raise RuntimeError("MalformedQueryException: bad query")


class _TimeoutSPARQLWrapper(_FakeSPARQLWrapper):
    def query(self):
        raise RuntimeError("The read operation timed out")


def test_execute_applies_prefixes_and_configures_the_wrapper(monkeypatch):
    monkeypatch.setattr(ld_utils, "SPARQLWrapper", _PopulatedSPARQLWrapper)
    result = execute("SELECT ?s WHERE { ?s rdf:type foaf:Person }",
                     endpoint_url="http://example.org/sparql")
    fake = _PopulatedSPARQLWrapper.last
    assert fake.endpoint == "http://example.org/sparql"
    assert fake.query_text.count("PREFIX rdf:") == 1
    assert fake.query_text.count("PREFIX foaf:") == 1
    assert fake.agent == ld_utils.DEFAULT_USER_AGENT
    assert fake.timeout == ld_utils.DEFAULT_TIMEOUT_S
    assert fake.only_conneg is True
    assert result["status"] == "ok"
    assert result["response"] == _PopulatedSPARQLWrapper.result_json


def test_execute_honors_custom_prefixes(monkeypatch):
    monkeypatch.setattr(ld_utils, "SPARQLWrapper", _FakeSPARQLWrapper)
    execute("SELECT ?o WHERE { wd:Q64 wdt:P17 ?o }",
            endpoint_url="http://example.org/sparql", prefixes=WIKIDATA_PREFIXES)
    assert "PREFIX wd:" in _FakeSPARQLWrapper.last.query_text
    assert "dbo" not in _FakeSPARQLWrapper.last.query_text


def test_execute_flags_empty_results(monkeypatch):
    monkeypatch.setattr(ld_utils, "SPARQLWrapper", _FakeSPARQLWrapper)
    result = execute("SELECT ?s WHERE { ?s ?p ?o }",
                     endpoint_url="http://example.org/sparql")
    assert result["status"] == "empty"
    assert result["response"] == {"results": {"bindings": []}}


def test_execute_treats_ask_false_as_ok_not_empty(monkeypatch):
    monkeypatch.setattr(ld_utils, "SPARQLWrapper", _AskSPARQLWrapper)
    result = execute("ASK { ?s ?p ?o }", endpoint_url="http://example.org/sparql")
    assert result["status"] == "ok"


def test_execute_classifies_syntax_errors(monkeypatch):
    monkeypatch.setattr(ld_utils, "SPARQLWrapper", _BrokenSPARQLWrapper)
    result = execute("SELECT ?s WHERE { ?s ?p ?o }",
                     endpoint_url="http://example.org/sparql")
    assert result["status"] == "syntax_error"
    assert "MalformedQueryException" in result["message"]


def test_execute_classifies_timeouts(monkeypatch):
    monkeypatch.setattr(ld_utils, "SPARQLWrapper", _TimeoutSPARQLWrapper)
    result = execute("SELECT ?s WHERE { ?s ?p ?o }",
                     endpoint_url="http://example.org/sparql")
    assert result["status"] == "timeout"


def test_execute_reports_unparseable_queries_without_calling_the_endpoint(monkeypatch):
    class _Unreachable(_FakeSPARQLWrapper):
        def query(self):
            raise AssertionError("endpoint must not be contacted")

    monkeypatch.setattr(ld_utils, "SPARQLWrapper", _Unreachable)
    result = execute("this is not a SPARQL query",
                     endpoint_url="http://example.org/sparql")
    assert result["status"] == "syntax_error"
