"""
Report generator (tasks.md T3.5): collects every evaluation.json under
experiments/results/ and writes experiments/results/report.md.

Usage: .venv/bin/python experiments/make_report.py [--results-root experiments/results]
"""
import argparse
import datetime
import glob
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", default="experiments/results")
    args = ap.parse_args()

    rows = []
    for eval_path in sorted(glob.glob(os.path.join(args.results_root, "*", "evaluation.json"))):
        run_dir = os.path.dirname(eval_path)
        s = json.load(open(eval_path, encoding="utf-8"))["summary"]
        config = json.load(open(os.path.join(run_dir, "config.json"), encoding="utf-8"))
        rows.append({**s, "run_dir": os.path.basename(run_dir),
                     "n_questions": config.get("n_questions"), "limit": config.get("limit")})

    lines = [
        "# mKGQAgent experiment results",
        "",
        f"Generated {datetime.datetime.now().isoformat(timespec='minutes')} — "
        f"see `tasks.md` for the experiment design and locked decisions.",
        "",
        "Metric: macro-averaged precision/recall/F1 of result sets (TEXT2SPARQL challenge metric), "
        "computed against the endpoint listed per run. `fallback` counts answers where the agent "
        "returned its hardcoded default query after an internal error.",
        "",
        "| run | dataset | lang | model | questions | valid | fallback | gold-failed | P | R | F1 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        n = f"{r['n_scored']}" + (f" (limit {r['limit']})" if r.get("limit") else "")
        lines.append(
            f"| [{r['run_dir']}]({r['run_dir']}/evaluation.json) | {r['dataset']} | {r['lang']} "
            f"| {r['model']} | {n} | {r['n_valid']} | {r['n_fallback']} | {r['n_gold_failed']} "
            f"| {r['macro_precision']:.3f} | {r['macro_recall']:.3f} | {r['macro_f1']:.3f} |"
        )
    if not rows:
        lines.append("| _no evaluated runs yet_ | | | | | | | | | | |")

    lines += [
        "",
        "## Caveats",
        "",
        "- Queries are executed against the public `https://dbpedia.org/sparql` endpoint; "
        "gold answers may differ from those on the (unreachable) challenge endpoints due to "
        "data-version differences. `gold-failed` questions (gold query itself fails/times out) "
        "are excluded from the macro averages.",
        "- LC-QuAD 1.0 gold queries target DBpedia 2016-04; a substantial share returns empty "
        "results on today's endpoint.",
        "- Models are routed via OpenRouter; `openrouter/free` routes to arbitrary free models "
        "per request, so per-question quality varies by routing.",
        "",
        "Raw per-question data: `answers.jsonl` (final queries), `traces.jsonl` (plans, tool "
        "calls, intermediate steps, feedback, token counts) in each run directory / results root.",
    ]

    out_path = os.path.join(args.results_root, "report.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{len(rows)} runs -> {out_path}")


if __name__ == "__main__":
    main()
