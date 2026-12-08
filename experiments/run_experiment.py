"""
Experiment runner (tasks.md T2.5): sends the questions of one dataset/language
to the running text2sparql-agent service via GET /api (the protocol used by the
official text2sparql-client) and checkpoints every answer.

Resumable: questions whose id already has a successful (non-fallback,
non-error) line in answers.jsonl are skipped on restart. Aborts after
--max-consecutive-fallbacks suspicious answers in a row (typical signature of
an exhausted free-model daily quota) so the run can be resumed the next day.

Usage (from the repository root, service running):
    .venv/bin/python experiments/run_experiment.py --dataset db26 --lang en [--limit 10]
"""
import socket
import subprocess
import argparse
import datetime
import json
import os
import re
import sys
import time

import requests
from dotenv import load_dotenv

# Legacy marker heuristic for services that do not report the structured
# "fallback" flag in their /api response (pre-WP0 deployments).
FALLBACK_MARKERS = [
    "SELECT ?s ?p ?o",
    "?hardware a pv:Hardware",
    "?uri wdt:P31 wd:Q5",
]



def _git(*args):
    """Output of a git command in this repository, or None (records the code version of a run)."""
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, timeout=10,
                              cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).stdout.strip() or ""
    except Exception:
        return None

def is_fallback(query: str) -> bool:
    return any(m in (query or "") for m in FALLBACK_MARKERS)


def load_done_ids(answers_path):
    done = set()
    if os.path.exists(answers_path):
        with open(answers_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                if not rec.get("error") and not rec.get("fallback"):
                    done.add(str(rec["id"]))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="name of a file in data/evaluation/prepared/, e.g. db26")
    ap.add_argument("--lang", required=True)
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions (pilot)")
    ap.add_argument("--service", default=os.environ.get("SERVICE_URL", "http://127.0.0.1:8001"))
    ap.add_argument("--results-root", default="experiments/results")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--sleep", type=float, default=1.0, help="pause between questions (seconds)")
    ap.add_argument("--timeout", type=int, default=600, help="per-question HTTP timeout (seconds)")
    ap.add_argument("--endpoint", default=None,
                    help="SPARQL endpoint to inject; defaults to the dataset's own endpoint")
    ap.add_argument("--max-consecutive-fallbacks", type=int, default=5)
    args = ap.parse_args()

    load_dotenv()
    model = os.environ.get("LLM_MODEL_NAME", "gpt-4o-2024-05-13")

    ds = json.load(open(f"data/evaluation/prepared/{args.dataset}.json", encoding="utf-8"))
    questions = [q for q in ds["questions"] if args.lang in q["texts"]]
    if args.limit:
        questions = questions[: args.limit]
    if not questions:
        print(f"No questions for lang={args.lang} in {args.dataset}", file=sys.stderr)
        sys.exit(2)

    run_id = args.run_id or "{}_{}_{}_{}{}".format(
        args.dataset, args.lang, re.sub(r"[^A-Za-z0-9.-]+", "-", model),
        datetime.date.today().isoformat(), f"_limit{args.limit}" if args.limit else "",
    )
    run_dir = os.path.join(args.results_root, run_id)
    os.makedirs(run_dir, exist_ok=True)
    answers_path = os.path.join(run_dir, "answers.jsonl")

    # The endpoint travels with the dataset: it is injected into every request
    # and recorded, so evaluate.py scores against exactly the same graph.
    endpoint = args.endpoint or ds.get("endpoint")
    if ds.get("agent") and not args.endpoint:
        # a specialized agent keeps its documented *_SPARQL_ENDPOINT override
        endpoint = os.environ.get(f"{ds['agent'].upper()}_SPARQL_ENDPOINT") or endpoint

    config = {
        "run_id": run_id,
        "dataset": args.dataset,
        "dataset_id": ds["dataset_id"],
        "agent": ds.get("agent"),
        "lang": args.lang,
        "limit": args.limit,
        "model": model,
        "llm_base_url": os.environ.get("LLM_BASE_URL"),
        "llm_temperature": float(os.environ.get("LLM_TEMPERATURE", "0")),
        "llm_extra_body": os.environ.get("LLM_EXTRA_BODY"),
        "llm_disable_thinking": os.environ.get("LLM_DISABLE_THINKING", "auto"),
        "code_commit": _git("rev-parse", "HEAD"),
        "code_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "host": socket.gethostname(),
        "endpoint": endpoint,
        "service": args.service,
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
        "n_questions": len(questions),
    }
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=1)

    done = load_done_ids(answers_path)
    print(f"[{run_id}] {len(questions)} questions, {len(done)} already done, service {args.service}")

    consecutive_bad = 0
    for i, q in enumerate(questions):
        qid = str(q["id"])
        if qid in done:
            continue
        text = q["texts"][args.lang]

        rec = {"id": qid, "lang": args.lang, "question": text, "query": None,
               "error": None, "fallback": False, "duration_s": None}
        api_fallback = None
        t0 = time.time()
        for attempt in range(6):
            try:
                params = {"question": text, "dataset": ds["dataset_id"], "lang": args.lang}
                if endpoint:
                    params["endpoint"] = endpoint
                r = requests.get(f"{args.service}/api", params=params, timeout=args.timeout)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"HTTP {r.status_code}")
                r.raise_for_status()
                body = r.json()
                rec["query"] = body["query"]
                api_fallback = body.get("fallback")
                break
            except Exception as e:
                rec["error"] = str(e)
                wait = min(10 * 2 ** attempt, 300)
                print(f"  {qid}: attempt {attempt + 1} failed ({e}), retrying in {wait}s")
                time.sleep(wait)
        rec["duration_s"] = round(time.time() - t0, 2)
        if rec["query"] is not None:
            rec["error"] = None
            # structured flag from the service when available, else the
            # legacy marker heuristic
            rec["fallback"] = api_fallback if api_fallback is not None else is_fallback(rec["query"])

        with open(answers_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        status = "ERR" if rec["error"] else ("FBK" if rec["fallback"] else "ok ")
        print(f"  [{i + 1}/{len(questions)}] {qid} {status} {rec['duration_s']}s")

        consecutive_bad = consecutive_bad + 1 if (rec["error"] or rec["fallback"]) else 0
        if consecutive_bad >= args.max_consecutive_fallbacks:
            print(f"[{run_id}] aborting: {consecutive_bad} consecutive fallback/error answers "
                  f"(likely exhausted quota). Re-run to resume.", file=sys.stderr)
            sys.exit(3)

        time.sleep(args.sleep)

    print(f"[{run_id}] finished -> {answers_path}")


if __name__ == "__main__":
    main()
