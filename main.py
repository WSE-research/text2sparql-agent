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

# One instance per (agent class, language): prompts and the ICL pool are
# language-bound, so different request languages need different instances.
_agent_instances = {}


def get_agent(dataset: str, lang: str = "en"):
    """Return the agent instance serving the given dataset id and language, or None if the dataset is unknown."""
    agent_class = DATASET_AGENT_CLASSES.get(dataset)
    if agent_class is None:
        return None
    key = (agent_class, lang)
    if key not in _agent_instances:
        _agent_instances[key] = agent_class(lang=lang)
    return _agent_instances[key]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # instantiate every agent for the default language at startup so the
    # first request does not pay for model loading; other languages are
    # instantiated lazily on first request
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
async def get_answer(question: str, dataset: str, lang: str = "en"):
    """
    Process a natural language question and convert it to SPARQL query for the specified dataset.

    Args:
        question: The natural language question to process
        dataset: The dataset URL to query against
        lang: Language code of the question (prompts and ICL pool fall back
              to English when no variant for this language exists)

    Returns:
        JSON with the dataset, original question, language, the generated
        SPARQL query, and a "fallback" flag that is true when generation
        failed and the static fallback query is returned instead
    """
    agent = get_agent(dataset, lang)
    if agent is None:
        raise HTTPException(status_code=404, detail="Unknown dataset. Please use one of the known datasets.")

    result = agent.generate(question)
    return {
        "dataset": dataset,
        "question": question,
        "lang": lang,
        "query": result["query"],
        "fallback": result["fallback"],
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
