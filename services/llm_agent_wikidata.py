from services.llm_agent_base import LLMAgentBase
from services.llm_utils import wikidata_el, wikidata_rel
from prompts import wikidata as wikidata_prompts


class LLMAgentWikidata(LLMAgentBase):
    """
    LLM agent that converts natural language questions to SPARQL queries over
    Wikidata. The workflow is implemented in LLMAgentBase; this class only
    provides the Wikidata-specific configuration.
    """

    agent_name = "wikidata"
    endpoint_env_var = "WIKIDATA_SPARQL_ENDPOINT"
    default_sparql_endpoint = "https://query.wikidata.org/sparql"
    icl_dataset_template = "./data/datasets/qald_9_plus_train_wikidata_{lang}.json"
    prompts = wikidata_prompts
    default_tools = [wikidata_el, wikidata_rel]
    use_eat_step = True
    sparql_prefixes = [
        {"wd": "PREFIX wd: <http://www.wikidata.org/entity/>"},
        {"wdt": "PREFIX wdt: <http://www.wikidata.org/prop/direct/>"},
        {"p": "PREFIX p: <http://www.wikidata.org/prop/>"},
        {"ps": "PREFIX ps: <http://www.wikidata.org/prop/statement/>"},
        {"pq": "PREFIX pq: <http://www.wikidata.org/prop/qualifier/>"},
        {"rdf": "PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>"},
        {"rdfs": "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>"},
        {"xsd": "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>"},
        {"skos": "PREFIX skos: <http://www.w3.org/2004/02/skos/core#>"},
        {"schema": "PREFIX schema: <http://schema.org/>"},
    ]
    fallback_query = """PREFIX wd: <http://www.wikidata.org/entity/>
PREFIX wdt: <http://www.wikidata.org/prop/direct/>
SELECT ?uri
WHERE {
    ?uri wdt:P31 wd:Q5 .
}
LIMIT 10"""
