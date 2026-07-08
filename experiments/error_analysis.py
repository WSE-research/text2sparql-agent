"""
Error analysis (tasks.md T5): classify every imperfect question (F1 < 1) of the
evaluated runs into failure categories and write
experiments/results/error_analysis.md.

Categories (a question can belong to several):
  fallback          agent returned its hardcoded default query (internal error swallowed)
  invalid-sparql    generated query rejected by the endpoint
  empty-result      query executes but returns nothing (gold does not)
  wrong-entity      no gold URI appears in the generated query
  wrong-structure   entities overlap with gold but result sets still differ
  partial           0 < F1 < 1 (right direction, imprecise result set)
  gold-failed       the gold query itself fails on today's endpoint (excluded from scores)

Usage: .venv/bin/python experiments/error_analysis.py [--runs-glob "experiments/results/full_*"]
"""
import argparse
import datetime
import glob
import json
import os
import re
from collections import Counter, defaultdict

URI_RE = re.compile(r"<(http[^>\s]+)>|\b(?:dbr|res|dbo|dbp|onto|prop):([A-Za-z_0-9()',.%-]+)")


def uris_of(query):
    out = set()
    for m in URI_RE.finditer(query or ""):
        if m.group(1):
            out.add(m.group(1).rsplit("/", 1)[-1].lower())
        else:
            out.add(m.group(2).lower())
    return out


def classify(entry, answer, gold_sparql):
    cats = []
    if entry.get("gold_failed"):
        return ["gold-failed"]
    if answer.get("fallback"):
        cats.append("fallback")
    if not entry["valid"]:
        cats.append("invalid-sparql")
        return cats
    if entry["f1"] >= 1.0:
        return cats  # counted as correct
    gen_uris, gold_uris = uris_of(answer.get("query")), uris_of(gold_sparql)
    gold_entities = {u for u in gold_uris if u and not u.startswith(("select", "where"))}
    if entry["p"] == 0.0 and entry["r"] == 0.0:
        if gold_entities and not (gen_uris & gold_entities):
            cats.append("wrong-entity")
        else:
            cats.append("wrong-structure")
        cats.append("empty-or-disjoint-result")
    else:
        cats.append("partial")
    return cats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-glob", default="experiments/results/full_*")
    ap.add_argument("--out", default="experiments/results/error_analysis.md")
    args = ap.parse_args()

    per_run = {}
    examples = defaultdict(list)
    for run_dir in sorted(glob.glob(args.runs_glob)):
        eval_path = os.path.join(run_dir, "evaluation.json")
        if not os.path.exists(eval_path):
            continue
        ev = json.load(open(eval_path, encoding="utf-8"))
        config = json.load(open(os.path.join(run_dir, "config.json"), encoding="utf-8"))
        dataset = json.load(open(f"data/evaluation/prepared/{config['dataset']}.json", encoding="utf-8"))
        gold_by_id = {str(q["id"]): q["gold_sparql"] for q in dataset["questions"]}
        answers = {}
        with open(os.path.join(run_dir, "answers.jsonl"), encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                answers[str(rec["id"])] = rec

        counts = Counter()
        n_imperfect = 0
        for e in ev["per_question"]:
            ans = answers.get(e["id"], {})
            cats = classify(e, ans, gold_by_id.get(e["id"], ""))
            if not cats:
                continue
            n_imperfect += 1
            for c in cats:
                counts[c] += 1
                if len(examples[c]) < 3:
                    examples[c].append({
                        "run": os.path.basename(run_dir), "id": e["id"],
                        "question": (ans.get("question") or "")[:120],
                        "f1": e["f1"], "query": (ans.get("query") or "")[:300],
                    })
        per_run[os.path.basename(run_dir)] = {
            "n_scored": ev["summary"]["n_scored"], "n_imperfect": n_imperfect,
            "macro_f1": ev["summary"]["macro_f1"], "counts": dict(counts),
        }

    total = Counter()
    for r in per_run.values():
        total.update(r["counts"])

    lines = [
        "# Error analysis (T5)",
        "",
        f"Generated {datetime.datetime.now().isoformat(timespec='minutes')} over runs matching `{args.runs_glob}`.",
        "Every question with F1 < 1 is assigned at least one category (definitions in "
        "`experiments/error_analysis.py`).",
        "",
        "## Category distribution per run",
        "",
        "| run | scored | imperfect (F1<1) | macro F1 | " + " | ".join(sorted(total)) + " |",
        "|---" * (4 + len(total)) + "|",
    ]
    for name, r in per_run.items():
        cat_cells = " | ".join(str(r["counts"].get(c, 0)) for c in sorted(total))
        lines.append(f"| {name} | {r['n_scored']} | {r['n_imperfect']} | {r['macro_f1']:.3f} | {cat_cells} |")

    lines += ["", "## Ranked failure causes (all runs)", ""]
    for cat, n in total.most_common():
        lines.append(f"1. **{cat}** — {n} occurrences")

    lines += ["", "## Examples per category", ""]
    for cat in sorted(examples):
        lines.append(f"### {cat}\n")
        for ex in examples[cat]:
            lines.append(f"- `{ex['run']}` q{ex['id']} (F1 {ex['f1']:.2f}): “{ex['question']}”")
            lines.append(f"  ```sparql\n  {ex['query']}\n  ```")
        lines.append("")

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{len(per_run)} runs, {sum(total.values())} categorized failures -> {args.out}")


if __name__ == "__main__":
    main()
