from services.llm_agent_base import LLMAgentBase
from services.llm_utils import dbpedia_el
from prompts import dbpedia as dbpedia_prompts


class LLMAgentDBpedia(LLMAgentBase):
    """
    LLM agent that converts natural language questions to SPARQL queries over
    DBpedia. The workflow is implemented in LLMAgentBase; this class only
    provides the DBpedia-specific configuration.
    """

    agent_name = "dbpedia"
    endpoint_env_var = "DBPEDIA_SPARQL_ENDPOINT"
    default_sparql_endpoint = "http://141.57.8.18:40201/dbpedia/sparql"
    icl_dataset_template = "./data/datasets/qald_9_plus_train_dbpedia_{lang}.json"
    prompts = dbpedia_prompts
    default_tools = [dbpedia_el]
    use_eat_step = True
