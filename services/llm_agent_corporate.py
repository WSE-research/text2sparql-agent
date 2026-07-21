from services.llm_agent_base import LLMAgentBase
from services.llm_utils import el_corporate, rel_corporate
from prompts import corporate as corporate_prompts


class LLMAgentCorporate(LLMAgentBase):
    """
    LLM agent that converts natural language questions to SPARQL queries over
    the corporate Eccenca knowledge graph. The workflow is implemented in
    LLMAgentBase; this class only provides the corporate-specific configuration.
    """

    agent_name = "corporate"
    endpoint_env_var = "CORPORATE_SPARQL_ENDPOINT"
    default_sparql_endpoint = "http://141.57.8.18:40201/corporate/sparql"
    icl_dataset_template = "./data/datasets/corporate_{lang}.json"
    prompts = corporate_prompts
    default_tools = [el_corporate, rel_corporate]
    fallback_query = """PREFIX pv: <http://ld.company.org/prod-vocab/>
SELECT ?hardware
WHERE {
    ?hardware a pv:Hardware .
}
"""
