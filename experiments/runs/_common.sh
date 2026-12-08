#!/usr/bin/env bash
# Shared setup for the per-dataset run scripts. Not meant to be run directly.
#
# Every guard here exists because its absence once produced a wrong number:
# a stale service measured old code, a second concurrent run exhausted the
# quota mid-experiment, and a run without tracing left nothing to diagnose.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PY="${PY:-$REPO_ROOT/.venv/bin/python}"
SERVICE_URL="${SERVICE_URL:-http://127.0.0.1:8001}"
RUN_PREFIX="${RUN_PREFIX:-run}"
TRACE_FILE="${EXP_TRACE_FILE:-experiments/results/traces.jsonl}"
TIMEOUT="${TIMEOUT:-2400}"
LOCK_FILE="/tmp/text2sparql-experiment.lock"

# --- configuration -----------------------------------------------------------
# Secrets live outside the repo; the workspace .env is where the GPU-server
# token is kept. An already-exported value always wins, so a caller can point a
# single run at another endpoint without editing any file -- `source`ing the
# files would silently overwrite exactly those overrides.
load_env_file() {
  local file="$1" key value
  [[ -f "$file" ]] || return 0
  while IFS='=' read -r key value; do
    [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    [[ -n "${!key:-}" ]] && continue          # already set: the caller wins
    value="${value%\"}"; value="${value#\"}"
    export "$key=$value"
  done < <(grep -vE '^[[:space:]]*#' "$file" | grep -E '^[A-Za-z_][A-Za-z0-9_]*=')
}

load_env_file "$HOME/Dropbox/Claude-workspaces/ideas/text2sparql-wikidata/.env"
load_env_file "$REPO_ROOT/.env"

# MODEL= is a convenience alias for overriding the model on one run.
[[ -n "${MODEL:-}" ]] && export LLM_MODEL_NAME="$MODEL"
export EXP_TRACE_FILE="$TRACE_FILE"

die() { echo "ERROR: $*" >&2; exit 1; }

require_backend() {
  [[ -n "${LLM_BASE_URL:-}" ]] || die "LLM_BASE_URL is not set. Point it at an
  OpenAI-compatible endpoint, e.g. the GPU-server proxy:
      export LLM_BASE_URL='<proxy>/gpu01/v1'
      export LLM_MODEL_NAME='Qwen/Qwen2.5-14B-Instruct'
  and put the matching token in LLM_API_KEY (see docs/experiments.md)."
  [[ -n "${LLM_MODEL_NAME:-}" ]] || die "LLM_MODEL_NAME is not set."
}

# --- one experiment at a time -------------------------------------------------
# Two LLM jobs sharing one backend exhaust its quota (or one GPU) and silently
# corrupt both runs: the second arm of an ablation once fallback-answered its
# last five questions and reported a delta that measured nothing.
take_lock() {
  if [[ -e "$LOCK_FILE" ]] && kill -0 "$(cat "$LOCK_FILE" 2>/dev/null)" 2>/dev/null; then
    die "another experiment is running (pid $(cat "$LOCK_FILE")).
  Experiments must run one at a time. Wait for it, or stop it first."
  fi
  echo $$ > "$LOCK_FILE"
  trap 'release_all' EXIT
}

# --- model lease --------------------------------------------------------------
# The vLLM manager evicts by LRU; without a lease another user's model load can
# evict ours mid-run.
MANAGER_BASE="${LLM_BASE_URL%/v1}"
LEASE_ID=""

acquire_lease() {
  [[ "$MANAGER_BASE" == http* && -n "${LLM_API_KEY:-}" ]] || return 0
  local ttl="${LEASE_TTL:-5400}"
  LEASE_ID=$(curl -s -X POST -H "Authorization: Bearer $LLM_API_KEY" \
      -H 'Content-Type: application/json' -d "{\"ttl_seconds\": $ttl}" \
      "$MANAGER_BASE/lock/acquire" 2>/dev/null \
      | "$PY" -c 'import json,sys;print(json.load(sys.stdin).get("lease_id",""))' 2>/dev/null || true)
  if [[ -n "$LEASE_ID" ]]; then
    echo "[lease] held for ${ttl}s (${LEASE_ID:0:8}...)"
  else
    echo "[lease] none (endpoint has no lease API, or it refused) - continuing"
  fi
  # an explicit success: a bare test as the last statement would return 1 and,
  # under `set -e`, abort the run before it started
  return 0
}

release_lease() {
  [[ -n "$LEASE_ID" ]] || return 0
  curl -s -X POST -H "Authorization: Bearer $LLM_API_KEY" -H 'Content-Type: application/json' \
      -d "{\"lease_id\": \"$LEASE_ID\"}" "$MANAGER_BASE/lock/release" >/dev/null 2>&1 || true
  echo "[lease] released"
  LEASE_ID=""
}

release_all() {
  release_lease
  rm -f "$LOCK_FILE"
}

# --- service ------------------------------------------------------------------
# A running service keeps the code it was started with. Reusing one after an
# edit measures the old code, which is indistinguishable from a real result.
ensure_fresh_service() {
  [[ "${KEEP_SERVICE:-0}" == "1" ]] && return 0
  if curl -s -o /dev/null --max-time 5 "$SERVICE_URL/openapi.json" 2>/dev/null; then
    echo "[service] stopping the running service so current code is measured"
    pkill -f "uvicorn main:app" 2>/dev/null || true
    sleep 3
  fi
}

# --- the actual run -----------------------------------------------------------
# run_dataset <dataset> <langs>
run_dataset() {
  local dataset="$1" langs="$2"
  require_backend
  take_lock
  if [[ "${DRY_RUN:-0}" != "1" ]]; then
    ensure_fresh_service
    acquire_lease        # close to the first model load, never on a dry run
  fi

  local args=(--datasets "$dataset" --langs "$langs"
              --model "$LLM_MODEL_NAME" --timeout "$TIMEOUT"
              --run-prefix "$RUN_PREFIX" --service "$SERVICE_URL"
              --keep-service --evaluate --yes)
  [[ -n "${LIMIT:-}" ]] && args+=(--limit "$LIMIT")
  [[ "${SKIP_PREFLIGHT:-0}" == "1" ]] && args+=(--no-preflight)

  echo "[run] $dataset ($langs) on $LLM_MODEL_NAME via $LLM_BASE_URL"
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "DRY RUN: $PY experiments/redo_experiments.py ${args[*]}"
    return 0
  fi
  "$PY" experiments/redo_experiments.py "${args[@]}"
}
