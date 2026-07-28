"""
Build an in-context-learning dataset and its FAISS experience-pool index for
an agent (README "Adding Support for a New Knowledge Graph", offline phase).

The FAISS documents replicate the format of the prebuilt indexes: one document
per dataset entry with the question as page content and 1-based `seq_num`
metadata aligned with the dataset JSON, which the agents use to look up the
gold SPARQL query.

Usage:
  # build the index for an existing ICL dataset (list of {"question", "sparql"}):
  python experiments/build_experience_pool.py data/datasets/qald_9_plus_train_wikidata_en.json

  # convert a source file to an ICL dataset first, then build its index:
  python experiments/build_experience_pool.py --from-qald data/evaluation/raw/qald_9_plus_train_wikidata.json \
      --name qald_9_plus_train_wikidata --lang en
  python experiments/build_experience_pool.py --from-dblp-quad DBLP-QuAD/train/questions.json \
      --name dblp_quad_train --lang en
  python experiments/build_experience_pool.py --from-prepared data/evaluation/prepared/<train>.json \
      --name <kg>_train --lang en

Always build pools from a *train* split: a pool built from the split being
evaluated would leak the gold answers into the prompt.
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.text_utils import decode_escapes

DATASETS_DIR = os.path.join(ROOT, "data", "datasets")
POOL_DIR = os.path.join(ROOT, "data", "experience-pool")
DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-large"


def qald_to_icl(qald_data: dict, lang: str = "en") -> list:
    """Convert a QALD-format dict to the ICL dataset format (list of {"question", "sparql"})."""
    icl = []
    for q in qald_data["questions"]:
        texts = [t["string"] for t in q["question"] if t["language"] == lang]
        if not texts:
            continue
        icl.append({"question": texts[0], "sparql": q["query"]["sparql"]})
    return icl


def prepared_to_icl(prepared: dict, lang: str = "en") -> list:
    """
    Convert a prepared dataset (experiments/prepare_datasets.py) to ICL format.

    This is the one-command warm start for a knowledge graph that ships a
    train split: the agent works without a pool, but retrieving examples from
    a train split is a few minutes of offline work that costs nothing at
    answer time. Only ever build pools from *train* splits -- an ICL pool
    built from the split being evaluated would leak the answers.
    """
    icl = []
    for q in prepared["questions"]:
        question = q.get("texts", {}).get(lang)
        sparql = q.get("gold_sparql")
        if question and sparql:
            icl.append({"question": question, "sparql": sparql.strip()})
    return icl


def dblp_quad_to_icl(data: dict) -> list:
    """Convert a DBLP-QuAD questions.json (Zenodo 7643971) to ICL format."""
    icl = []
    for record in data.get("questions", data if isinstance(data, list) else []):
        question = (record.get("question") or {}).get("string")
        sparql = (record.get("query") or {}).get("sparql")
        if question and sparql:
            # the published files are double-escaped (see text_utils)
            icl.append({"question": decode_escapes(question),
                        "sparql": decode_escapes(sparql.strip())})
    return icl


def make_documents(icl_data: list, source: str) -> list:
    """
    One document per ICL entry: question as content (with the e5 task prefix
    the agents also use at retrieval time), 1-based seq_num metadata.
    """
    from langchain_core.documents import Document
    from services.llm_agent_base import E5_TEXT_PREFIX

    return [
        Document(page_content=E5_TEXT_PREFIX + entry["question"],
                 metadata={"source": source, "seq_num": i + 1})
        for i, entry in enumerate(icl_data)
    ]


def build_index(dataset_path: str, embeddings=None, out_dir: str = None) -> str:
    """Embed the dataset questions and save the FAISS index next to the prebuilt ones."""
    import datetime

    from langchain_community.vectorstores import FAISS
    from services.llm_agent_base import E5_TEXT_PREFIX

    if embeddings is None:
        from services.llm_agent_base import get_shared_embeddings
        embeddings = get_shared_embeddings(DEFAULT_EMBEDDING_MODEL)

    with open(dataset_path, "r", encoding="utf-8") as f:
        icl_data = json.load(f)

    documents = make_documents(icl_data, os.path.abspath(dataset_path))
    vdb = FAISS.from_documents(documents, embeddings)

    if out_dir is None:
        name = os.path.basename(dataset_path).replace(".json", "")
        out_dir = os.path.join(POOL_DIR, name)
    vdb.save_local(out_dir)

    # record the embedding contract so agents can detect stale indexes
    meta = {
        "embedding_model": getattr(embeddings, "model_name", DEFAULT_EMBEDDING_MODEL),
        "normalize_embeddings": getattr(embeddings, "encode_kwargs", {}).get("normalize_embeddings"),
        "text_prefix": E5_TEXT_PREFIX,
        "n_entries": len(icl_data),
        "dataset": os.path.abspath(dataset_path),
        "built": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    with open(os.path.join(out_dir, "pool_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    return out_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", nargs="?", help="ICL dataset JSON (list of {question, sparql})")
    ap.add_argument("--from-qald", help="QALD-format JSON to convert into an ICL dataset first")
    ap.add_argument("--from-prepared", help="prepared dataset JSON (a TRAIN split) to convert first")
    ap.add_argument("--from-dblp-quad", help="DBLP-QuAD questions.json (a TRAIN split) to convert first")
    ap.add_argument("--name", help="dataset name for the --from-* modes "
                                   "(file becomes data/datasets/<name>_<lang>.json)")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    args = ap.parse_args()

    sources = [s for s in (args.from_qald, args.from_prepared, args.from_dblp_quad) if s]
    if len(sources) > 1:
        ap.error("give at most one --from-* source")

    dataset_path = args.dataset
    if sources:
        if not args.name:
            ap.error("the --from-* modes require --name")
        with open(sources[0], "r", encoding="utf-8") as f:
            raw = json.load(f)
        if args.from_qald:
            icl = qald_to_icl(raw, lang=args.lang)
        elif args.from_prepared:
            icl = prepared_to_icl(raw, lang=args.lang)
        else:
            icl = dblp_quad_to_icl(raw)
        if not icl:
            ap.error(f"no (question, sparql) pairs found in {sources[0]} for lang={args.lang}")
        dataset_path = os.path.join(DATASETS_DIR, f"{args.name}_{args.lang}.json")
        with open(dataset_path, "w", encoding="utf-8") as f:
            json.dump(icl, f, ensure_ascii=False, indent=2)
        print(f"wrote {dataset_path} ({len(icl)} entries)")
    elif not dataset_path:
        ap.error("provide a dataset path or one of the --from-* modes")

    from services.llm_agent_base import get_shared_embeddings
    out_dir = build_index(dataset_path, embeddings=get_shared_embeddings(args.embedding_model))
    print(f"wrote FAISS index to {out_dir}")


if __name__ == "__main__":
    main()
