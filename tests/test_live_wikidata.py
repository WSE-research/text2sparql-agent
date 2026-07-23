"""
Live end-to-end test for the Wikidata agent.

Asks the real agent (LLM planning + linking tools) the mayor-of-Berlin
question and verifies that it answers from the Wikidata KG alone: the
generated SPARQL may only use Wikidata namespaces, it is executed on the
agent's Wikidata endpoint, and the expected answer is itself looked up live
in Wikidata (current head of government of Berlin, wd:Q64 wdt:P6) instead of
being hardcoded -- so the test relies on no knowledge outside the KG and
stays valid when the office changes hands.

Skipped by default (needs network and LLM credentials); enable with:

    RUN_LIVE_TESTS=1 pytest tests/test_live_wikidata.py
"""
import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_LIVE_TESTS") != "1",
    reason="live end-to-end test (LLM + Wikidata endpoint); set RUN_LIVE_TESTS=1 to run",
)

QUESTION = "Who is the mayor of Berlin? Retrieve the answer from Wikidata"

# Gold answer, resolved at test time from the KG: the current head of
# government (P6) of Berlin (Q64), plus its English and German labels so the
# agent may answer with either the entity URI or the person's name.
GOLD_QUERY = """PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT ?mayor ?label
WHERE {
    wd:Q64 wdt:P6 ?mayor .
    ?mayor rdfs:label ?label .
    FILTER(lang(?label) IN ("en", "de"))
}"""

FOREIGN_NAMESPACES = ("dbpedia.org", "ld.company.org", "eccenca.com")


def all_binding_values(response: dict) -> set:
    return {
        value["value"]
        for binding in response["results"]["bindings"]
        for value in binding.values()
    }


def test_mayor_of_berlin_is_answered_from_wikidata():
    import main
    from services.ld_utils import execute

    agent = main.get_agent("https://text2sparql.aksw.org/2026/wikidata/")

    gold = execute(GOLD_QUERY, agent.sparql_endpoint, prefixes=agent.sparql_prefixes)
    assert "error" not in gold, f"gold lookup failed: {gold}"
    expected = all_binding_values(gold)
    assert expected, "Wikidata returned no current head of government for Berlin"

    query = agent.generate_sparql(QUESTION)
    assert query != agent.fallback_query, "generation failed: the agent returned its fallback query"

    # the query must stay within the Wikidata KG
    assert "wikidata.org" in query, f"query does not target Wikidata: {query}"
    for namespace in FOREIGN_NAMESPACES:
        assert namespace not in query, f"query uses non-Wikidata namespace {namespace}: {query}"

    response = execute(query, agent.sparql_endpoint, prefixes=agent.sparql_prefixes)
    assert "error" not in response, f"generated query failed on Wikidata: {response}\nquery: {query}"
    assert "results" in response, f"expected a SELECT result, got: {response}\nquery: {query}"

    answers = all_binding_values(response)
    assert answers & expected, (
        f"the mayor according to Wikidata {sorted(expected)} is not among the "
        f"query results {sorted(answers)[:10]}\nquery: {query}"
    )
