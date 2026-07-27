from dotenv import load_dotenv

load_dotenv()  # must run before service imports: agents read env at import/init time

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from services.llm_agent_dbpedia import LLMAgentDBpedia
from services.llm_agent_corporate import LLMAgentCorporate
from services.llm_agent_wikidata import LLMAgentWikidata
from services.llm_agent_generic import LLMAgentGeneric
from services.registry import load_registry, resolve


__version__ = "0.1.0"

# Specialized agents. A knowledge graph only needs one of these when it has
# hand-written prompts or a dedicated linking service; everything else is
# served by LLMAgentGeneric, which derives its configuration from the
# endpoint (see data/datasets.yaml and services/kg_profile.py).
AGENT_CLASSES = {
    "dbpedia": LLMAgentDBpedia,
    "corporate": LLMAgentCorporate,
    "wikidata": LLMAgentWikidata,
}

DATASET_REGISTRY = load_registry()
KNOWN_DATASETS = list(DATASET_REGISTRY)

# One instance per (agent, endpoint, language): prompts and the ICL pool are
# language-bound, and the endpoint is what the agent is actually configured
# for -- which is why per-question endpoints (Spider4SPARQL) work here.
_agent_instances = {}


def get_agent(dataset: str, lang: str = "en", endpoint: str = None):
    """
    Return the agent serving this request, or None when the dataset is
    unknown and no endpoint was supplied.

    A registered dataset uses its configured agent; an unregistered one is
    served by the generic agent bound to the endpoint from the request.
    """
    info = resolve(dataset, endpoint, registry=DATASET_REGISTRY)
    if info is None:
        return None

    key = (info["agent"] or "generic", info["endpoint"], lang)
    if key not in _agent_instances:
        if info["agent"]:
            # endpoint stays None unless the caller injected one, so the
            # documented *_SPARQL_ENDPOINT env overrides keep working
            _agent_instances[key] = AGENT_CLASSES[info["agent"]](
                lang=lang, endpoint=endpoint)
        else:
            _agent_instances[key] = LLMAgentGeneric(
                endpoint=info["endpoint"], lang=lang,
                icl_dataset_template=info["icl"])
    return _agent_instances[key]


@asynccontextmanager
async def lifespan(app: FastAPI):
    # instantiate the specialized agents for the default language at startup
    # so the first request does not pay for model loading; generic agents are
    # profiled and built lazily on first contact
    for dataset, entry in DATASET_REGISTRY.items():
        if entry.get("agent"):
            get_agent(dataset)
    yield


app = FastAPI(
    title="KGQAgent Text2SPARQL API",
    description="API for converting natural language questions to SPARQL queries using LLMs.",
    version=__version__,
    lifespan=lifespan
)


@app.get("/api")
async def get_answer(question: str, dataset: str, lang: str = "en", endpoint: str = None):
    """
    Process a natural language question and convert it to SPARQL query for the specified dataset.

    Args:
        question: The natural language question to process
        dataset: The dataset URL to query against
        lang: Language code of the question (prompts and ICL pool fall back
              to English when no variant for this language exists)
        endpoint: SPARQL endpoint to answer over. Optional for registered
              datasets; supplying it serves any dataset id, including
              unregistered ones, by profiling that endpoint on first contact.

    Returns:
        JSON with the dataset, original question, language, endpoint, the
        generated SPARQL query, and a "fallback" flag that is true when
        generation failed and the static fallback query is returned instead
    """
    agent = get_agent(dataset, lang, endpoint)
    if agent is None:
        raise HTTPException(
            status_code=404,
            detail="Unknown dataset. Use one of the known datasets, or pass "
                   "endpoint=<SPARQL endpoint URL> to query an arbitrary knowledge graph.")

    result = agent.generate(question)
    return {
        "dataset": dataset,
        "question": question,
        "lang": lang,
        "endpoint": agent.sparql_endpoint,
        "query": result["query"],
        "fallback": result["fallback"],
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
