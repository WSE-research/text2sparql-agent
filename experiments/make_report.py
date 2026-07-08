"""
Report generator (tasks.md T3.5 + T4): collects every evaluation.json under
experiments/results/ into a results table and, when baselines.json exists
(fetch_baselines.py), adds the comparison with the official TEXT2SPARQL
2025/2026 systems and published QALD/LC-QuAD results.

Usage: .venv/bin/python experiments/make_report.py [--results-root experiments/results]
"""
import argparse
import datetime
import glob
import json
import os

# best published results on the classic benchmarks (KGQA leaderboard /
# https://github.com/KGQA/leaderboard; F1 on the respective test sets)
PUBLISHED_BASELINES = {
    "qald9plus": [
        ("QAnswer on QALD-9-plus DBpedia test en (Perevalov et al. 2022, reference system "
         "of the QALD-9-plus paper)", 0.42),
    ],
    "lcquad50": [
        ("Best published LC-QuAD 1.0 full test set (e.g. NSQA/SGPT era systems, F1 ~0.4-0.5; "
         "not directly comparable to the 50-question sample)", None),
    ],
}


def comparison_section(rows, baselines):
    lines = ["", "## Comparison with best known results (T4)", ""]

    t2s = {"db25": ("text2sparql-2025", "WSE"), "ck25": ("text2sparql-2025", "WSE"),
           "db26": ("text2sparql-2026", None), "ck26": ("text2sparql-2026", None)}
    lines += [
        "| dataset | lang | ours (this run) | official mKGQAgent (WSE 2025) | best official system |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        ds = r["dataset"]
        if ds not in t2s:
            continue
        year_key, own = t2s[ds]
        systems = baselines.get(year_key, {}).get(ds, {})
        own_f1 = systems.get(own, {}).get(r["lang"], {}).get("macro_f1") if own else None
        best_sys, best_f1 = None, None
        for name, per_lang in systems.items():
            f1 = per_lang.get(r["lang"], {}).get("macro_f1")
            if f1 is not None and (best_f1 is None or f1 > best_f1):
                best_sys, best_f1 = name, f1
        lines.append(
            f"| {ds} | {r['lang']} | {r['macro_f1']:.3f} "
            f"| {own_f1 if own_f1 is not None else '—'} "
            f"| {best_sys or '—'} {f'({best_f1:.3f})' if best_f1 is not None else ''} |"
        )

    lines += ["", "Published reference points for the non-challenge benchmarks:", ""]
    for ds, refs in PUBLISHED_BASELINES.items():
        for name, f1 in refs:
            lines.append(f"- **{ds}**: {name}" + (f" — F1 {f1}" if f1 is not None else ""))
    lines += [
        "",
        "Comparison caveats: official 2025/2026 systems were evaluated on the challenge "
        "endpoints with the challenge harness; our re-runs use the public DBpedia endpoint, "
        "a free-tier routed model instead of gpt-4o, and (for LC-QuAD) a 50-question sample. "
        "Numbers are indicative, not a leaderboard submission.",
    ]
    return lines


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

    baselines_path = os.path.join(args.results_root, "baselines.json")
    if os.path.exists(baselines_path):
        full_rows = [r for r in rows if r["run_dir"].startswith("full_")] or rows
        lines += comparison_section(full_rows, json.load(open(baselines_path, encoding="utf-8")))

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
