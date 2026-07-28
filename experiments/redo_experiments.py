"""
One-command experiment redo: walks the user interactively through every
option (datasets, languages, model, limits, service handling, evaluation),
prints the equivalent fully-parameterized non-interactive command before
starting and again at the end, then runs the whole pipeline:

    [preflight] -> ensure service on :8001 -> run_experiment.py per
    dataset/language (quota-aware resume, per-question checkpoints)
    -> evaluate.py per run -> make_report.py

Usage (from the repository root):
    .venv/bin/python experiments/redo_experiments.py                # interactive
    .venv/bin/python experiments/redo_experiments.py \
        --datasets qald9plus_wd --langs en --model openrouter/free \
        --timeout 2400 --run-prefix redo --yes                      # one command

Every option not given on the command line is asked interactively; --yes
answers all remaining questions with their defaults and skips the final
confirmation. Runs are resumable: re-running the same command skips questions
that already have a successful answer in answers.jsonl.
"""
import argparse
import datetime
import glob
import json
import os
import re
import shlex
import subprocess
import sys
import time

import requests
from dotenv import load_dotenv

PREPARED_DIR = "data/evaluation/prepared"
TRACE_FILE = "experiments/results/traces.jsonl"
SERVICE_READY_TIMEOUT_S = 420   # embeddings + FAISS loading takes ~100 s cold
QUOTA_EXIT_CODE = 3             # run_experiment.py: consecutive fallbacks/errors


def load_prepared_datasets():
    """
    name -> {agent, endpoint, langs, n} for every prepared dataset.

    A dataset without an `agent` is served by the generic, profile-driven
    agent; it is shown as "generic" rather than left empty.
    """
    datasets = {}
    for path in sorted(glob.glob(os.path.join(PREPARED_DIR, "*.json"))):
        ds = json.load(open(path, encoding="utf-8"))
        langs = sorted({l for q in ds["questions"] for l in q["texts"]})
        datasets[ds["name"]] = {
            "agent": ds.get("agent") or "generic",
            "endpoint": ds.get("endpoint"),
            "langs": langs,
            "n": len(ds["questions"]),
        }
    return datasets


def ask(prompt, default, assume_yes):
    """Free-text question with a default; --yes takes the default silently."""
    if assume_yes:
        return default
    raw = input(f"{prompt} [{default if default is not None else ''}]: ").strip()
    return raw or default


def ask_bool(prompt, default, assume_yes):
    if assume_yes:
        return default
    raw = input(f"{prompt} (y/n) [{'y' if default else 'n'}]: ").strip().lower()
    return default if not raw else raw.startswith("y")


def model_slug(model):
    return re.sub(r"[^A-Za-z0-9.-]+", "-", model)


def equivalent_command(args):
    """The non-interactive command line reproducing the current configuration."""
    cmd = [
        ".venv/bin/python", "experiments/redo_experiments.py",
        "--datasets", ",".join(args.datasets),
        "--langs", ",".join(args.langs),
        "--model", args.model,
        "--timeout", str(args.timeout),
        "--sleep", str(args.sleep),
        "--run-prefix", args.run_prefix,
        "--service", args.service,
        "--quota-wait", str(args.quota_wait),
        "--max-attempts", str(args.max_attempts),
    ]
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    cmd += ["--preflight" if args.preflight else "--no-preflight"]
    cmd += ["--evaluate" if args.evaluate else "--no-evaluate"]
    if args.keep_service:
        cmd += ["--keep-service"]
    cmd += ["--yes"]
    return " ".join(shlex.quote(c) for c in cmd)


def service_ready(service_url):
    try:
        return requests.get(f"{service_url}/openapi.json", timeout=5).status_code == 200
    except requests.RequestException:
        return False


def start_service(service_url, model, log_dir):
    """Launch uvicorn with the chosen model and wait until it answers."""
    port = service_url.rsplit(":", 1)[-1].rstrip("/")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(
        log_dir, f"service_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}.log")
    # trace every question: the plan, repair rounds and final status are how a
    # run is diagnosed afterwards, and they are lost if this is not set before
    # the service starts
    env = {**os.environ, "LLM_MODEL_NAME": model, "PYTHONUNBUFFERED": "1",
           "EXP_TRACE_FILE": os.environ.get("EXP_TRACE_FILE", TRACE_FILE)}
    log = open(log_path, "w")
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "main:app", "--host", "127.0.0.1", "--port", port],
        stdout=log, stderr=subprocess.STDOUT, env=env,
    )
    print(f"Starting service (pid {proc.pid}, log {log_path}); "
          f"model loading takes ~2 min on a cold start ...")
    t0 = time.time()
    while time.time() - t0 < SERVICE_READY_TIMEOUT_S:
        if proc.poll() is not None:
            sys.exit(f"Service exited during startup (code {proc.returncode}), see {log_path}")
        if service_ready(service_url):
            print(f"Service ready after {round(time.time() - t0)} s.")
            return proc
        time.sleep(5)
    proc.terminate()
    sys.exit(f"Service did not become ready within {SERVICE_READY_TIMEOUT_S} s, see {log_path}")


def run_one(dataset, lang, run_id, args):
    """run_experiment.py with the quota-aware resume loop of run_full.sh."""
    attempt = 0
    while True:
        attempt += 1
        cmd = [sys.executable, "experiments/run_experiment.py",
               "--dataset", dataset, "--lang", lang, "--run-id", run_id,
               "--service", args.service, "--timeout", str(args.timeout),
               "--sleep", str(args.sleep)]
        if args.limit:
            cmd += ["--limit", str(args.limit)]
        code = subprocess.call(cmd, env={**os.environ, "LLM_MODEL_NAME": args.model})
        if code == 0:
            print(f"RUN_DONE {run_id}")
            return True
        if code == QUOTA_EXIT_CODE:
            print(f"RUN_QUOTA_WAIT {run_id} (attempt {attempt}), "
                  f"sleeping {args.quota_wait} s")
            time.sleep(args.quota_wait)
        else:
            print(f"RUN_ERROR {run_id} exit={code} (attempt {attempt})")
            if attempt >= args.max_attempts:
                print(f"RUN_GIVEUP {run_id}")
                return False
            time.sleep(300)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", help="comma-separated prepared dataset names, or 'all'")
    ap.add_argument("--langs", help="comma-separated language codes; combos a dataset "
                                    "does not provide are skipped")
    ap.add_argument("--model", help="LLM_MODEL_NAME for the service and the run records")
    ap.add_argument("--limit", type=int, default=None, help="first N questions only (pilot)")
    ap.add_argument("--timeout", type=int, default=None,
                    help="per-question HTTP timeout in seconds (free-tier models need 2400)")
    ap.add_argument("--sleep", type=float, default=1.0, help="pause between questions")
    ap.add_argument("--run-prefix", default=None,
                    help="run ids become <prefix>_<dataset>_<lang>_<model-slug>")
    ap.add_argument("--service", default=os.environ.get("SERVICE_URL", "http://127.0.0.1:8001"))
    ap.add_argument("--preflight", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--evaluate", action=argparse.BooleanOptionalAction, default=None,
                    help="run evaluate.py + make_report.py after the runs")
    ap.add_argument("--keep-service", action="store_true",
                    help="leave a service started by this script running at the end")
    ap.add_argument("--quota-wait", type=int, default=3600,
                    help="seconds to wait after a quota abort before resuming")
    ap.add_argument("--max-attempts", type=int, default=50)
    ap.add_argument("--yes", action="store_true",
                    help="non-interactive: accept defaults for everything not given")
    args = ap.parse_args()

    if not os.path.isdir(PREPARED_DIR):
        sys.exit(f"{PREPARED_DIR} not found — run this from the repository root "
                 f"(and prepare_datasets.py first).")
    load_dotenv()
    available = load_prepared_datasets()

    # ---- interactive walkthrough for everything not given on the CLI --------
    print("=== redo_experiments: configuration ===")
    print(f"Available datasets ({PREPARED_DIR}):")
    for name, meta in available.items():
        print(f"  {name:14s} agent={meta['agent']:9s} {meta['n']:4d} questions, "
              f"langs: {','.join(meta['langs'])}")

    if args.datasets is None:
        args.datasets = ask("Datasets (comma-separated or 'all')", "qald9plus_wd", args.yes)
    args.datasets = (list(available) if args.datasets.strip() == "all"
                     else [d.strip() for d in args.datasets.split(",") if d.strip()])
    unknown = [d for d in args.datasets if d not in available]
    if unknown:
        sys.exit(f"Unknown dataset(s): {', '.join(unknown)} — choose from: {', '.join(available)}")

    if args.langs is None:
        offered = sorted({l for d in args.datasets for l in available[d]["langs"]})
        args.langs = ask(f"Languages (comma-separated, available: {','.join(offered)})",
                         "en", args.yes)
    args.langs = [l.strip() for l in args.langs.split(",") if l.strip()]

    if args.model is None:
        args.model = ask("LLM model (LLM_MODEL_NAME)",
                         os.environ.get("LLM_MODEL_NAME", "gpt-4o-2024-05-13"), args.yes)
    if args.timeout is None:
        default_timeout = 2400 if "free" in args.model else 600
        args.timeout = int(ask("Per-question timeout in seconds (free-tier models can "
                               "take 20-30 min/question at night)", default_timeout, args.yes))
    if args.limit is None and not args.yes:
        raw = ask("Question limit per run (empty = full dataset)", "", False)
        args.limit = int(raw) if raw else None
    if args.run_prefix is None:
        args.run_prefix = ask("Run-id prefix", "redo", args.yes)
    if args.preflight is None:
        args.preflight = ask_bool("Run preflight checks first?", True, args.yes)
    if args.evaluate is None:
        args.evaluate = ask_bool("Evaluate and regenerate the report afterwards?", True, args.yes)

    combos = [(d, l) for d in args.datasets for l in args.langs
              if l in available[d]["langs"]]
    skipped = [(d, l) for d in args.datasets for l in args.langs
               if l not in available[d]["langs"]]
    if not combos:
        sys.exit("No dataset provides any of the requested languages — nothing to do.")

    # ---- show the equivalent one-shot command, confirm, run -----------------
    print("\n=== plan ===")
    for d, l in combos:
        n = min(args.limit, available[d]["n"]) if args.limit else available[d]["n"]
        print(f"  {args.run_prefix}_{d}_{l}_{model_slug(args.model)}  ({n} questions)")
    for d, l in skipped:
        print(f"  (skipped: {d} has no '{l}' questions)")
    print("\nThe same run without the interactive walkthrough:\n")
    print(f"  {equivalent_command(args)}\n")
    if not args.yes and not ask_bool("Start now?", True, False):
        sys.exit("Aborted.")

    if args.preflight:
        if subprocess.call([sys.executable, "experiments/preflight.py"],
                           env={**os.environ, "LLM_MODEL_NAME": args.model}) != 0:
            if args.yes or not ask_bool("Preflight failed — continue anyway?", False, False):
                sys.exit("Aborted after failed preflight.")

    started_proc = None
    if service_ready(args.service):
        print(f"\n!! Service already running at {args.service} — reusing it.\n"
              f"!! It keeps the model, the AGENT CODE it was started with, and its\n"
              f"!! tracing setting. --model has no effect, edits made since it started\n"
              f"!! are NOT measured, and traces are missing unless it was started with\n"
              f"!! EXP_TRACE_FILE. Restart it to measure current code:\n"
              f"!!     pkill -f 'uvicorn main:app' && re-run this command\n")
        if not args.yes and not ask_bool("Reuse it anyway?", True, False):
            sys.exit("Aborted: stop the running service and re-run to measure current code.")
    else:
        started_proc = start_service(args.service, args.model, log_dir="experiments/results/logs")

    results = {}
    try:
        for d, l in combos:
            run_id = f"{args.run_prefix}_{d}_{l}_{model_slug(args.model)}"
            results[run_id] = run_one(d, l, run_id, args)

        if args.evaluate:
            for run_id, ok in results.items():
                if ok:
                    subprocess.call([sys.executable, "experiments/evaluate.py",
                                     "--run", os.path.join("experiments/results", run_id)])
            subprocess.call([sys.executable, "experiments/make_report.py"])
    finally:
        if started_proc is not None and not args.keep_service:
            started_proc.terminate()
            started_proc.wait(timeout=30)
            print("Stopped the service started by this script (use --keep-service to keep it).")

    print("\n=== summary ===")
    for run_id, ok in results.items():
        print(f"  {'DONE ' if ok else 'GAVE UP'} {run_id} -> experiments/results/{run_id}/")
    if args.evaluate:
        print("  report: experiments/results/report.md")
    print("\nTo redo exactly this experiment again (resumes finished runs without "
          "re-asking questions):\n")
    print(f"  {equivalent_command(args)}\n")
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
