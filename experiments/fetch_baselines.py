"""
Fetch the official per-system TEXT2SPARQL 2025/2026 evaluations from
github.com/AKSW/text2sparql.aksw.org and aggregate them into
experiments/results/baselines.json (tasks.md T4).

The per-question files use keys like "db26:12-en" with set-based
precision/recall/F1; macro averages are computed per system and language.
WSE (2025) is mKGQAgent itself — its official challenge scores are the
reference baseline for our re-runs.

Usage: .venv/bin/python experiments/fetch_baselines.py
"""
import json
import re
from collections import defaultdict

import requests

RAW = "https://raw.githubusercontent.com/AKSW/text2sparql.aksw.org"

SOURCES = {
    # (year, dataset): (branch path template, systems)
    ("2025", "db25"): (
        RAW + "/2025/docs/results/{sys}/db25_eval.json",
        ["AIFB", "DBPEDIA-CG", "DBPEDIA-CL", "DBPEDIA-SC", "FRANZ", "IIS-L",
         "IIS-Q", "INFAI", "LABIC", "LACODAM", "MIPT", "WSE"],
    ),
    ("2025", "ck25"): (
        RAW + "/2025/docs/results/{sys}/ck25_eval.json",
        ["AIFB", "DBPEDIA-CG", "DBPEDIA-CL", "DBPEDIA-SC", "FRANZ", "IIS-L",
         "IIS-Q", "INFAI", "LABIC", "LACODAM", "MIPT", "WSE"],
    ),
    ("2026", "db26"): (
        RAW + "/2026/docs/results/db26/{sys}/db26_results.json",
        ["ADFR", "INFAI-ETI-AND-FRIENDS-A", "INFAI-ETI-AND-FRIENDS-B",
         "INFAI-ETI-AND-FRIENDS-C", "IRIS", "LIBER-AI-CLAUDE",
         "LIBER-AI-QWEN", "SPARQL-LLM"],
    ),
    ("2026", "ck26"): (
        RAW + "/2026/docs/results/ck26/{sys}/ck26_results.json",
        ["ADFR", "INFAI-ETI-AND-FRIENDS-A", "INFAI-ETI-AND-FRIENDS-B",
         "INFAI-ETI-AND-FRIENDS-C", "IRIS", "LIBER-AI-CLAUDE",
         "LIBER-AI-QWEN", "SPARQL-LLM"],
    ),
}

F1_KEYS = ["set_F", "F1-score", "f1", "macro_f1"]
P_KEYS = ["set_P", "precison", "precision", "p"]
R_KEYS = ["set_recall", "recall", "r"]


def pick(d, keys):
    for k in keys:
        if k in d:
            return d[k]
    return None


def macro(entries):
    by_lang = defaultdict(list)
    for key, metrics in entries.items():
        m = re.match(r".*:\S+-([a-z]{2})$", key)
        lang = m.group(1) if m else "?"
        f1, p, r = pick(metrics, F1_KEYS), pick(metrics, P_KEYS), pick(metrics, R_KEYS)
        if f1 is None:
            continue
        by_lang[lang].append((p or 0.0, r or 0.0, f1))
        by_lang["overall"].append((p or 0.0, r or 0.0, f1))
    out = {}
    for lang, vals in by_lang.items():
        n = len(vals)
        out[lang] = {
            "n": n,
            "macro_precision": round(sum(v[0] for v in vals) / n, 4),
            "macro_recall": round(sum(v[1] for v in vals) / n, 4),
            "macro_f1": round(sum(v[2] for v in vals) / n, 4),
        }
    return out


if __name__ == "__main__":
    baselines = {}
    for (year, dataset), (template, systems) in SOURCES.items():
        for sys_name in systems:
            url = template.format(sys=sys_name)
            try:
                r = requests.get(url, timeout=30)
                if r.status_code != 200:
                    print(f"  skip {year}/{dataset}/{sys_name}: HTTP {r.status_code}")
                    continue
                entries = r.json()
            except Exception as e:
                print(f"  skip {year}/{dataset}/{sys_name}: {e}")
                continue
            baselines.setdefault(f"text2sparql-{year}", {}).setdefault(dataset, {})[sys_name] = macro(entries)
            print(f"  {year}/{dataset}/{sys_name}: ok")

    out_path = "experiments/results/baselines.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(baselines, f, indent=1)
    print(f"-> {out_path}")
