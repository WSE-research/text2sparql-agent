"""
Evaluation (tasks.md T2.6): execute gold and generated queries against the
configured SPARQL endpoint and compute per-question precision/recall/F1 over
the result sets (TEXT2SPARQL challenge metric), macro-averaged per run.

Result rows are compared as bags of value-sets, ignoring variable names.
Gold results are cached per dataset+endpoint in data/evaluation/gold-cache/.

Usage (from the repository root):
    .venv/bin/python experiments/evaluate.py --run experiments/results/<run-id> [...]
"""
import argparse
import hashlib
import json
import os
import time

import requests
from dotenv import load_dotenv

GOLD_CACHE_DIR = "data/evaluation/gold-cache"
QUERY_TIMEOUT = 90
THROTTLE_S = 0.5

# the Wikimedia API policy asks clients to identify themselves
USER_AGENT = "mKGQAgent/0.1 (https://github.com/WSE-research/text2sparql-agent)"

# Legacy per-agent endpoint resolution, kept only for run directories and
# prepared datasets produced before datasets carried their own endpoint.
LEGACY_AGENT_ENDPOINTS = {
    "dbpedia": ("DBPEDIA_SPARQL_ENDPOINT", "https://dbpedia.org/sparql"),
    "corporate": ("CORPORATE_SPARQL_ENDPOINT", "http://141.57.8.18:40201/corporate/sparql"),
    "wikidata": ("WIKIDATA_SPARQL_ENDPOINT", "https://query.wikidata.org/sparql"),
}


def resolve_endpoint(args_endpoint, config, dataset):
    """
    Which endpoint the run is scored against.

    --endpoint flag > the endpoint recorded in the run config > the dataset's
    own endpoint. Scoring follows the dataset rather than the agent name, so a
    knowledge graph served by the generic agent needs no entry anywhere; the
    agent-keyed lookup remains only for runs recorded before that change.
    """
    if args_endpoint:
        return args_endpoint
    if config.get("endpoint"):
        return config["endpoint"]
    if dataset.get("endpoint"):
        return dataset["endpoint"]

    agent = config.get("agent") or dataset.get("agent")
    if agent not in LEGACY_AGENT_ENDPOINTS:
        raise SystemExit(
            f"cannot determine an endpoint for run '{config.get('run_id')}': the "
            f"dataset has no 'endpoint' field (re-run prepare_datasets.py) and "
            f"agent={agent!r} has no legacy default. Pass --endpoint explicitly.")
    env_var, default = LEGACY_AGENT_ENDPOINTS[agent]
    return config.get(f"{agent}_sparql_endpoint") or os.environ.get(env_var) or default


def execute_sparql(query, endpoint):
    """Returns ("ok", normalized_result) or ("error", message)."""
    try:
        # content negotiation via Accept only: WDQS gives a ?format= parameter
        # precedence over the header and answers unknown values with XML
        r = requests.get(
            endpoint,
            params={"query": query},
            headers={"Accept": "application/sparql-results+json", "User-Agent": USER_AGENT},
            timeout=QUERY_TIMEOUT,
        )
        if r.status_code != 200:
            return "error", f"HTTP {r.status_code}: {r.text[:200]}"
        data = r.json()
    except Exception as e:
        return "error", str(e)

    if "boolean" in data:  # ASK
        return "ok", {"type": "boolean", "value": data["boolean"]}
    rows = [
        sorted(str(b[var]["value"]) for var in b)
        for b in data.get("results", {}).get("bindings", [])
    ]
    return "ok", {"type": "select", "rows": rows}


def prf(pred, gold):
    """Precision/recall/F1 between two normalized results (challenge metric)."""
    if pred["type"] == "boolean" or gold["type"] == "boolean":
        if pred["type"] != gold["type"]:
            return 0.0, 0.0, 0.0
        hit = 1.0 if pred["value"] == gold["value"] else 0.0
        return hit, hit, hit

    pred_rows = [tuple(r) for r in pred["rows"]]
    gold_rows = [tuple(r) for r in gold["rows"]]
    if not pred_rows and not gold_rows:
        return 1.0, 1.0, 1.0
    if not pred_rows or not gold_rows:
        return 0.0, 0.0, 0.0

    # multiset intersection
    from collections import Counter
    inter = sum((Counter(pred_rows) & Counter(gold_rows)).values())
    p = inter / len(pred_rows)
    r = inter / len(gold_rows)
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


def gold_results(dataset, endpoint, needed_ids=None):
    """Execute (or load cached) gold queries for a prepared dataset."""
    os.makedirs(GOLD_CACHE_DIR, exist_ok=True)
    key = hashlib.sha1(f"{dataset['name']}|{endpoint}".encode()).hexdigest()[:12]
    cache_path = os.path.join(GOLD_CACHE_DIR, f"{dataset['name']}_{key}.json")
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}

    changed = False
    for q in dataset["questions"]:
        qid = str(q["id"])
        if qid in cache or (needed_ids is not None and qid not in needed_ids):
            continue
        status, result = execute_sparql(q["gold_sparql"], endpoint)
        cache[qid] = {"status": status, "result": result}
        changed = True
        time.sleep(THROTTLE_S)
    if changed:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache, f)
    return cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run directory, e.g. experiments/results/db26_en_...")
    ap.add_argument("--endpoint", default=None)
    args = ap.parse_args()

    load_dotenv()
    config = json.load(open(os.path.join(args.run, "config.json")))
    dataset = json.load(open(f"data/evaluation/prepared/{config['dataset']}.json", encoding="utf-8"))
    endpoint = resolve_endpoint(args.endpoint, config, dataset)

    answers = {}
    with open(os.path.join(args.run, "answers.jsonl"), encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            answers[str(rec["id"])] = rec  # last attempt wins

    gold = gold_results(dataset, endpoint, needed_ids=set(answers))

    per_question = []
    for qid, rec in answers.items():
        entry = {"id": qid, "fallback": rec.get("fallback", False),
                 "valid": False, "p": 0.0, "r": 0.0, "f1": 0.0, "error": rec.get("error")}
        gold_entry = gold.get(qid)
        if gold_entry is None or gold_entry["status"] != "ok":
            entry["error"] = entry["error"] or f"gold query failed: {gold_entry['result'] if gold_entry else 'missing'}"
            entry["gold_failed"] = True
            per_question.append(entry)
            continue
        if rec.get("query"):
            status, result = execute_sparql(rec["query"], endpoint)
            time.sleep(THROTTLE_S)
            if status == "ok":
                entry["valid"] = True
                entry["p"], entry["r"], entry["f1"] = prf(result, gold_entry["result"])
            else:
                entry["error"] = result
        per_question.append(entry)

    scored = [e for e in per_question if not e.get("gold_failed")]
    n = len(scored) or 1
    summary = {
        "run_id": config["run_id"],
        "dataset": config["dataset"],
        "lang": config["lang"],
        "model": config["model"],
        "endpoint": endpoint,
        "n_answered": len(per_question),
        "n_scored": len(scored),
        "n_gold_failed": len(per_question) - len(scored),
        "n_valid": sum(e["valid"] for e in scored),
        "n_fallback": sum(e["fallback"] for e in scored),
        "n_fallback_all": sum(e["fallback"] for e in per_question),   # incl. questions whose gold failed
        "macro_precision": round(sum(e["p"] for e in scored) / n, 4),
        "macro_recall": round(sum(e["r"] for e in scored) / n, 4),
        "macro_f1": round(sum(e["f1"] for e in scored) / n, 4),
    }

    out = {"summary": summary, "per_question": per_question}
    out_path = os.path.join(args.run, "evaluation.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, indent=1))
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
