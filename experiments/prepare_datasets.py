"""
Convert the raw question sets in data/evaluation/raw/ into a unified format
under data/evaluation/prepared/ (tasks.md T2.1/T2.2).

Unified schema per dataset:
    {
      "name": "...", "dataset_id": "<value of the ?dataset= API parameter>",
      "endpoint": "<SPARQL endpoint the gold queries are answered over>",
      "agent": "dbpedia" | "corporate" | "wikidata" | null,
      "questions": [{"id": ..., "texts": {"<lang>": "..."}, "gold_sparql": "..."}]
    }

`endpoint` makes a dataset self-describing: the runner injects it into the
request and the evaluator scores gold and generated queries against it, so a
new knowledge graph needs no entry in any agent-keyed table. `agent` names a
specialized agent where one exists; null means the generic, profile-driven
agent serves it.

LC-QuAD 1.0 is downsampled to 50 questions (seed 42, user decision 2026-07-08).

Run from the repository root:  .venv/bin/python experiments/prepare_datasets.py
"""
import json
import os
import random
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.text_utils import decode_escapes

RAW = "data/evaluation/raw"
OUT = "data/evaluation/prepared"

LCQUAD_SAMPLE_SIZE = 50
LCQUAD_SAMPLE_SEED = 42

DBPEDIA_ENDPOINT = "https://dbpedia.org/sparql"
WIKIDATA_ENDPOINT = "https://query.wikidata.org/sparql"
CORPORATE_ENDPOINT = "http://141.57.8.18:40201/corporate/sparql"
DBLP_ENDPOINT = "https://sparql.dblp.org/sparql"


def convert_text2sparql_yaml(path, name, agent, endpoint):
    data = yaml.safe_load(open(path, encoding="utf-8"))
    questions = []
    for q in data["questions"]:
        questions.append({
            "id": q["id"],
            "texts": dict(q["question"]),
            "gold_sparql": q["query"]["sparql"],
        })
    return {
        "name": name,
        "dataset_id": data["dataset"]["id"],
        "endpoint": endpoint,
        "agent": agent,
        "questions": questions,
    }


def convert_qald(path, name, dataset_id, agent, endpoint):
    data = json.load(open(path, encoding="utf-8"))
    questions = []
    for q in data["questions"]:
        texts = {e["language"]: e["string"] for e in q["question"] if e.get("string")}
        questions.append({
            "id": q["id"],
            "texts": texts,
            "gold_sparql": q["query"]["sparql"],
        })
    return {
        "name": name,
        # pseudo id registered in data/datasets.yaml
        "dataset_id": dataset_id,
        "endpoint": endpoint,
        "agent": agent,
        "questions": questions,
    }


def convert_lcquad(path, name):
    data = json.load(open(path, encoding="utf-8"))
    sample = random.Random(LCQUAD_SAMPLE_SEED).sample(data, LCQUAD_SAMPLE_SIZE)
    questions = []
    for q in sample:
        questions.append({
            "id": q["_id"],
            "texts": {"en": q["corrected_question"]},
            "gold_sparql": q["sparql_query"].strip(),
        })
    return {
        "name": name,
        "dataset_id": "urn:kgqa:lc-quad-1-test-dbpedia",
        "endpoint": DBPEDIA_ENDPOINT,
        "agent": "dbpedia",
        "questions": questions,
    }


def convert_dblp_quad(path, name, limit=None):
    """
    DBLP-QuAD (Zenodo 7643971): one JSON object per line, or a JSON file with
    a "questions" list. Served by the generic agent -- there is no
    DBLP-specific code in this repository, which is the point of running it.
    """
    with open(path, encoding="utf-8") as f:
        head = f.read(1).strip()
        f.seek(0)
        records = (json.load(f).get("questions", []) if head == "{"
                   else [json.loads(line) for line in f if line.strip()])

    questions = []
    for record in records:
        text = record.get("question")
        if isinstance(text, dict):
            text = text.get("string")
        query = record.get("query")
        if isinstance(query, dict):
            query = query.get("sparql")
        if not text or not query:
            continue
        questions.append({
            "id": record.get("id") or f"dblpquad-{len(questions)}",
            # the published files are double-escaped (see text_utils)
            "texts": {"en": decode_escapes(text)},
            "gold_sparql": decode_escapes(query.strip()),
        })
    if limit:
        questions = questions[:limit]
    return {
        "name": name,
        "dataset_id": "urn:kgqa:dblp",
        "endpoint": DBLP_ENDPOINT,
        "agent": None,  # generic agent: no DBLP-specific code exists
        "questions": questions,
    }


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    datasets = [
        convert_text2sparql_yaml(f"{RAW}/questions_db25.yaml", "db25", "dbpedia", DBPEDIA_ENDPOINT),
        convert_text2sparql_yaml(f"{RAW}/questions_ck25.yaml", "ck25", "corporate", CORPORATE_ENDPOINT),
        convert_text2sparql_yaml(f"{RAW}/questions_db26.yml", "db26", "dbpedia", DBPEDIA_ENDPOINT),
        convert_text2sparql_yaml(f"{RAW}/questions_ck26.yml", "ck26", "corporate", CORPORATE_ENDPOINT),
        convert_qald(f"{RAW}/qald_9_plus_test_dbpedia.json", "qald9plus",
                     "urn:kgqa:qald-9-plus-test-dbpedia", "dbpedia", DBPEDIA_ENDPOINT),
        convert_qald(f"{RAW}/qald_9_plus_test_wikidata.json", "qald9plus_wd",
                     "urn:kgqa:qald-9-plus-test-wikidata", "wikidata", WIKIDATA_ENDPOINT),
        convert_lcquad(f"{RAW}/lcquad1_test.json", "lcquad50"),
    ]
    # optional datasets: converted when their raw file has been fetched
    dblp_raw = f"{RAW}/dblp_quad_test.json"
    if os.path.exists(dblp_raw):
        datasets.append(convert_dblp_quad(dblp_raw, "dblpquad"))
    else:
        print(f"(skipping dblpquad: {dblp_raw} not present)")

    for ds in datasets:
        out_path = f"{OUT}/{ds['name']}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(ds, f, ensure_ascii=False, indent=1)
        langs = sorted({l for q in ds["questions"] for l in q["texts"]})
        print(f"{ds['name']}: {len(ds['questions'])} questions, langs={langs}, "
              f"agent={ds['agent'] or 'generic'} -> {out_path}")
