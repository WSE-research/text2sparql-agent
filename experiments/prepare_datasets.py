"""
Convert the raw question sets in data/evaluation/raw/ into a unified format
under data/evaluation/prepared/ (tasks.md T2.1/T2.2).

Unified schema per dataset:
    {
      "name": "...", "dataset_id": "<value of the ?dataset= API parameter>",
      "agent": "dbpedia" | "corporate" | "wikidata",
      "questions": [{"id": ..., "texts": {"<lang>": "..."}, "gold_sparql": "..."}]
    }

LC-QuAD 1.0 is downsampled to 50 questions (seed 42, user decision 2026-07-08).

Run from the repository root:  .venv/bin/python experiments/prepare_datasets.py
"""
import json
import os
import random

import yaml

RAW = "data/evaluation/raw"
OUT = "data/evaluation/prepared"

LCQUAD_SAMPLE_SIZE = 50
LCQUAD_SAMPLE_SEED = 42


def convert_text2sparql_yaml(path, name, agent):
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
        "agent": agent,
        "questions": questions,
    }


def convert_qald(path, name, dataset_id, agent):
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
        # pseudo id registered in main.py's DATASET_AGENT_CLASSES
        "dataset_id": dataset_id,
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
        "agent": "dbpedia",
        "questions": questions,
    }


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    datasets = [
        convert_text2sparql_yaml(f"{RAW}/questions_db25.yaml", "db25", "dbpedia"),
        convert_text2sparql_yaml(f"{RAW}/questions_ck25.yaml", "ck25", "corporate"),
        convert_text2sparql_yaml(f"{RAW}/questions_db26.yml", "db26", "dbpedia"),
        convert_text2sparql_yaml(f"{RAW}/questions_ck26.yml", "ck26", "corporate"),
        convert_qald(f"{RAW}/qald_9_plus_test_dbpedia.json", "qald9plus",
                     "urn:kgqa:qald-9-plus-test-dbpedia", "dbpedia"),
        convert_qald(f"{RAW}/qald_9_plus_test_wikidata.json", "qald9plus_wd",
                     "urn:kgqa:qald-9-plus-test-wikidata", "wikidata"),
        convert_lcquad(f"{RAW}/lcquad1_test.json", "lcquad50"),
    ]
    for ds in datasets:
        out_path = f"{OUT}/{ds['name']}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(ds, f, ensure_ascii=False, indent=1)
        langs = sorted({l for q in ds["questions"] for l in q["texts"]})
        print(f"{ds['name']}: {len(ds['questions'])} questions, langs={langs} -> {out_path}")
