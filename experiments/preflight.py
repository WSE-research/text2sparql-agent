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
    if not (os.environ.get("LLM_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
            or os.environ.get("OPENAI_API_KEY")):
        raise RuntimeError("no LLM key: set LLM_API_KEY (any OpenAI-compatible "
                           "server, including the GPU-server vLLM manager), or "
                           "OPENROUTER_API_KEY / OPENAI_API_KEY")
    return f"model={os.environ.get('LLM_MODEL_NAME', 'gpt-4o-2024-05-13')}, base_url={os.environ.get('LLM_BASE_URL', 'api.openai.com')}"


def check_llm_endpoint():
    """
    The configured endpoint actually serves the configured model.

    Self-hosting is why this check exists: pointing at a vLLM manager that was
    never told about the model, or presenting the wrong token, otherwise shows
    up only as every question falling back.
    """
    base_url = os.environ.get("LLM_BASE_URL")
    if not base_url:
        return "hosted OpenAI (no LLM_BASE_URL set)"

    from services.llm_config import api_key_for, get_model_name
    headers = {}
    key = api_key_for(base_url)
    if key:
        headers["Authorization"] = f"Bearer {key}"
    r = requests.get(f"{base_url.rstrip('/')}/models", headers=headers, timeout=15)
    r.raise_for_status()
    served = {m.get("id") for m in r.json().get("data", [])}
    wanted = get_model_name()
    if served and wanted not in served:
        raise RuntimeError(
            f"{base_url} does not serve '{wanted}'. Available: "
            f"{', '.join(sorted(served)[:6])}{' ...' if len(served) > 6 else ''}")
    return f"{base_url} serves '{wanted}' ({len(served)} model(s) listed)"


def check_llm():
    from services.llm_config import build_chat_llm
    reply = build_chat_llm(max_tokens=200).invoke("Reply with the single word: pong")
    return f"reply={(reply.content or '(empty content)')[:40]!r}"


USER_AGENT = "mKGQAgent/0.1 (https://github.com/WSE-research/text2sparql-agent)"


def probe_endpoint(endpoint):
    """One reachability probe, usable for any endpoint in the registry."""
    r = requests.get(
        endpoint,
        params={"query": "SELECT * WHERE {?s ?p ?o} LIMIT 1"},
        # content negotiation via Accept only: WDQS gives ?format= precedence
        # over the header and answers unknown values with XML
        headers={"Accept": "application/sparql-results+json", "User-Agent": USER_AGENT},
        timeout=15,
    )
    r.raise_for_status()
    r.json()
    return endpoint


def registry_endpoint_checks():
    """
    One check per distinct endpoint in data/datasets.yaml.

    Data-driven rather than one hand-written check per knowledge graph, so a
    dataset added to the registry is covered without touching this file.
    """
    from services.registry import load_registry

    registry = load_registry()
    checks = []
    for endpoint in sorted({entry["endpoint"] for entry in registry.values()}):
        datasets = [d for d, e in registry.items() if e["endpoint"] == endpoint]
        # a specialized agent may be pointed elsewhere by its env override
        agents = {registry[d].get("agent") for d in datasets} - {None}
        for agent in agents:
            endpoint = os.environ.get(f"{agent.upper()}_SPARQL_ENDPOINT") or endpoint
        checks.append((f"SPARQL endpoint {endpoint} ({len(datasets)} dataset(s))",
                       lambda e=endpoint: probe_endpoint(e)))
    return checks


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
        check("LLM endpoint serves the model", check_llm_endpoint),
        check("LLM smoke call", check_llm),
    ]
    results += [check(name, fn) for name, fn in registry_endpoint_checks()]
    results += [
        # linking services used by the specialized agents; the generic agent
        # links through the endpoint itself and needs none of them
        check("Wikidata entity search API", check_wikidata_nel),
        check("Falcon 2.0 entity linking API", check_falcon),
        check("corporate NEL service (optional, VPN)", check_corporate_nel, warn_only=True),
    ]

    sys.exit(0 if all(results) else 1)
