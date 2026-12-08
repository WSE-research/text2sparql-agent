"""
Draw the seeded question samples of the P1 main runs (experiment protocol,
Route A) and write them as prepared datasets next to the full sets:

  p1_qald10_150     150 of the 394 QALD-10 test questions, simple random sample
  p1_lcquad150      150 of the 1,000 LC-QuAD 1.0 test questions, simple random sample
  p1_dblpquad300    300 of the 2,000 DBLP-QuAD test questions, 30 per query type

Full sets (QALD-9-plus DBpedia 150 and Wikidata 136, DB25 100, DB26 50, CK25 50,
DBLP-QuAD 2.0 54) need no sample. One fixed seed; the draw is reproducible and
is frozen before any P1 result exists. Re-running with the same seed writes the
same files.
"""
import json
import random
from collections import defaultdict

SEED = 2027
# DBLP-QuAD runs on the dump it was built on (2022-08-01, Zenodo 7638511, md5
# 8194e6e98fef690ba3d24afe488fa2d8), served by QLever on a Zu229 lab PC.
DBLP_DUMP_ENDPOINT = "http://fim-zu229-05l.htwk-leipzig.de:7019/"
PREP = "data/evaluation/prepared"
RAW = "data/evaluation/raw"


def write(ds, name, questions, note):
    out = {k: v for k, v in ds.items() if k != "questions"}
    out.update(name=name, sample_seed=SEED, sample_note=note, questions=questions)
    with open(f"{PREP}/{name}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"{name}: {len(questions)} questions")


def main():
    rng = random.Random(SEED)

    qald10 = json.load(open(f"{PREP}/qald10.json", encoding="utf-8"))
    qs = sorted(qald10["questions"], key=lambda q: str(q["id"]))
    write(qald10, "p1_qald10_150", rng.sample(qs, 150),
          "simple random sample of 150 of the 394 QALD-10 test questions")

    raw = json.load(open(f"{RAW}/lcquad1_test.json", encoding="utf-8"))
    raw = sorted((q for q in raw if q.get("corrected_question")), key=lambda q: int(q["_id"]))
    lcq = json.load(open(f"{PREP}/lcquad50.json", encoding="utf-8"))
    sample = rng.sample(raw, 150)
    write(lcq, "p1_lcquad150",
          [{"id": q["_id"], "texts": {"en": q["corrected_question"]}, "gold_sparql": q["sparql_query"].strip()}
           for q in sample],
          f"simple random sample of 150 of the {len(raw)} LC-QuAD 1.0 test questions with a corrected question")

    dq_raw = json.load(open(f"{RAW}/dblp_quad_test.json", encoding="utf-8"))["questions"]
    dq = json.load(open(f"{PREP}/dblpquad.json", encoding="utf-8"))
    by_id = {q["id"]: q for q in dq["questions"]}
    by_type = defaultdict(list)
    for q in sorted(dq_raw, key=lambda q: q["id"]):
        by_type[q["query_type"]].append(q["id"])
    picked = []
    for t in sorted(by_type):
        picked += rng.sample(by_type[t], 30)
    dq = {**dq, "endpoint": DBLP_DUMP_ENDPOINT}
    write(dq, "p1_dblpquad300", [by_id[i] for i in sorted(picked)],
          f"stratified sample: 30 per query type, {len(by_type)} types, of the 2,000 DBLP-QuAD test questions")


if __name__ == "__main__":
    main()
