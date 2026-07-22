from dotenv import load_dotenv

load_dotenv()  # must run before service imports: agents read env at import/init time

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from services.llm_agent_dbpedia import LLMAgentDBpedia
from services.llm_agent_corporate import LLMAgentCorporate
from services.llm_agent_wikidata import LLMAgentWikidata


__version__ = "0.1.0"

# Dataset id -> agent class. To support a new knowledge graph, register its
# dataset id(s) here (see README "Adding Support for a New Knowledge Graph").
DATASET_AGENT_CLASSES = {
    "https://text2sparql.aksw.org/2025/dbpedia/": LLMAgentDBpedia,
    "https://text2sparql.aksw.org/2025/corporate/": LLMAgentCorporate,
    "https://text2sparql.aksw.org/2026/dbpedia/": LLMAgentDBpedia,
    "https://text2sparql.aksw.org/2026/corporate/": LLMAgentCorporate,
    "https://text2sparql.aksw.org/2026/wikidata/": LLMAgentWikidata,
    # pseudo ids for local benchmark runs (see experiments/prepare_datasets.py)
    "urn:kgqa:qald-9-plus-test-dbpedia": LLMAgentDBpedia,
    "urn:kgqa:lc-quad-1-test-dbpedia": LLMAgentDBpedia,
    "urn:kgqa:qald-9-plus-test-wikidata": LLMAgentWikidata,
}

KNOWN_DATASETS = list(DATASET_AGENT_CLASSES)

# One instance per agent class, shared by all dataset ids it serves.
_agent_instances = {}


def get_agent(dataset: str):
    """Return the agent instance serving the given dataset id, or None if the dataset is unknown."""
    agent_class = DATASET_AGENT_CLASSES.get(dataset)
    if agent_class is None:
        return None
    if agent_class not in _agent_instances:
        _agent_instances[agent_class] = agent_class()
    return _agent_instances[agent_class]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # instantiate every agent at startup so the first request does not pay
    # for model loading
    for dataset in KNOWN_DATASETS:
        get_agent(dataset)
    yield


app = FastAPI(
    title="KGQAgent Text2SPARQL API",
    description="API for converting natural language questions to SPARQL queries using LLMs.",
    version=__version__,
    lifespan=lifespan
)


@app.get("/api")
async def get_answer(question: str, dataset: str):
    """
    Process a natural language question and convert it to SPARQL query for the specified dataset.

    Args:
        question: The natural language question to process
        dataset: The dataset URL to query against

    Returns:
        JSON with the dataset, original question, and generated SPARQL query
    """
    agent = get_agent(dataset)
    if agent is None:
        raise HTTPException(status_code=404, detail="Unknown dataset. Please use one of the known datasets.")

    return {
        "dataset": dataset,
        "question": question,
        "query": agent.generate_sparql(question)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
