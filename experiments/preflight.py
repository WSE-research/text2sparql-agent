"""
Preflight checks for the experiment pipeline (tasks.md T1.4).

Run from the repository root:
    .venv/bin/python experiments/preflight.py

Exit code 0 = ready (corporate NEL failures only warn, see tasks.md).
"""
import os
import sys

import requests
from dotenv import load_dotenv


def check(name, fn, warn_only=False):
    try:
        detail = fn()
        print(f"[ OK ] {name}" + (f" — {detail}" if detail else ""))
        return True
    except Exception as e:
        level = "WARN" if warn_only else "FAIL"
        print(f"[{level}] {name} — {e}")
        return warn_only


def check_env():
    if not os.environ.get("OPENROUTER_API_KEY") and not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("neither OPENROUTER_API_KEY nor OPENAI_API_KEY set")
    return f"model={os.environ.get('LLM_MODEL_NAME', 'gpt-4o-2024-05-13')}, base_url={os.environ.get('LLM_BASE_URL', 'api.openai.com')}"


def check_llm():
    from services.llm_config import build_chat_llm
    reply = build_chat_llm(max_tokens=200).invoke("Reply with the single word: pong")
    return f"reply={(reply.content or '(empty content)')[:40]!r}"


def check_dbpedia_endpoint():
    endpoint = os.environ.get("DBPEDIA_SPARQL_ENDPOINT", "http://141.57.8.18:40201/dbpedia/sparql")
    r = requests.get(
        endpoint,
        params={"query": "SELECT * WHERE {?s ?p ?o} LIMIT 1", "format": "application/sparql-results+json"},
        timeout=15,
    )
    r.raise_for_status()
    r.json()
    return endpoint


def check_wikidata_endpoint():
    endpoint = os.environ.get("WIKIDATA_SPARQL_ENDPOINT", "https://query.wikidata.org/sparql")
    r = requests.get(
        endpoint,
        params={"query": "SELECT * WHERE {?s ?p ?o} LIMIT 1"},
        # WDQS ignores the ?format= parameter and honors the Accept header
        headers={
            "Accept": "application/sparql-results+json",
            "User-Agent": "mKGQAgent/0.1 (https://github.com/WSE-research/text2sparql-agent)",
        },
        timeout=15,
    )
    r.raise_for_status()
    r.json()
    return endpoint


def check_wikidata_nel():
    from services.llm_utils import search_wikidata
    candidates = search_wikidata("Angela Merkel", entity_type="item")
    if not candidates:
        raise RuntimeError("wbsearchentities returned no candidates for 'Angela Merkel'")
    return f"{len(candidates)} Wikidata entity candidates for 'Angela Merkel'"


def check_falcon():
    r = requests.post(
        "https://labs.tib.eu/falcon/falcon2/api",
        params={"mode": "long", "db": "1"},
        json={"text": "Angela Merkel"},
        timeout=15,
    )
    r.raise_for_status()
    n = len(r.json().get("entities_dbpedia", []))
    return f"{n} DBpedia entity candidates for 'Angela Merkel'"


def check_corporate_nel():
    base_url = os.environ.get("CORPORATE_SERVICE_BASE_URL", "http://141.57.8.18:9199")
    r = requests.get(f"{base_url}/corporate/entities/", params={"query": "test"}, timeout=8)
    r.raise_for_status()
    return base_url


if __name__ == "__main__":
    load_dotenv()
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    results = [
        check("env configuration", check_env),
        check("LLM smoke call", check_llm),
        check("DBpedia SPARQL endpoint", check_dbpedia_endpoint),
        check("Wikidata SPARQL endpoint", check_wikidata_endpoint),
        check("Wikidata entity search API", check_wikidata_nel),
        check("Falcon 2.0 entity linking API", check_falcon),
        check("corporate NEL service (optional, VPN)", check_corporate_nel, warn_only=True),
    ]

    sys.exit(0 if all(results) else 1)
