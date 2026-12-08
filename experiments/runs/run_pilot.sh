#!/usr/bin/env bash
# P0 pilot (experiment protocol, Route A): one run per model on 20 questions,
# 10 of DB26 (first 10, specialized DBpedia agent) and 10 of DBLP-QuAD (the
# first question of each of the ten query types, self-configured agent).
#
# Usage:  MODEL='Qwen/Qwen3.8-27B:tools' experiments/runs/run_pilot.sh
#
# The manager token is read from ~/.config/htwk-gpu/h200.token at run time and
# never written anywhere else. Each dataset runs as its own process because
# _common.sh holds one lock per process.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

: "${MODEL:?set MODEL to the manager model id, e.g. Qwen/Qwen3.8-27B:tools}"
TOKEN_FILE="${TOKEN_FILE:-$HOME/.config/htwk-gpu/h200.token}"
if [[ "${BACKEND:-h200}" == "openrouter" ]]; then
  # Same open-weight models through OpenRouter (decision of 2026-12-05, while
  # the h200 lease is taken). The key comes from OPENROUTER_API_KEY in .env;
  # the provider is pinned without fallbacks and reasoning is switched off.
  export LLM_BASE_URL="https://openrouter.ai/api/v1"
  unset LLM_API_KEY
  export LLM_DISABLE_THINKING=0     # chat_template_kwargs is a vLLM field; OpenRouter uses "reasoning"
  default_body=$(printf '{"provider": {"order": ["%s"], "allow_fallbacks": false}, "reasoning": {"enabled": false}}' "${PROVIDER:-deepinfra/fp8}")
  export LLM_EXTRA_BODY="${LLM_EXTRA_BODY:-$default_body}"
else
  [[ -r "$TOKEN_FILE" ]] || { echo "ERROR: no token in $TOKEN_FILE" >&2; exit 1; }
  export LLM_BASE_URL="${LLM_BASE_URL:-http://h200.imn.htwk-leipzig.de:8081/v1}"
  LLM_API_KEY="$(cat "$TOKEN_FILE")"; export LLM_API_KEY
fi
export MODEL
export LEASE_TTL="${LEASE_TTL:-5400}"

tag="$(echo "$MODEL" | tr '/:' '__')"
outdir="experiments/results/${RUN_PREFIX:-p0}-$(date +%F)"
mkdir -p "$outdir"
export EXP_TRACE_FILE="$outdir/traces-$tag.jsonl"
export RUN_PREFIX="${RUN_PREFIX:-p0}"
export LANGS="${LANGS:-en}"   # English only, so each dataset contributes 10 questions

echo "[pilot] $MODEL via $LLM_BASE_URL ${LLM_EXTRA_BODY:-} -> $outdir (traces: $EXP_TRACE_FILE)"
[[ "${SKIP_DB26:-0}" == "1" ]] || LIMIT=10 bash experiments/runs/run_db26.sh   # SKIP_DB26=1 while Falcon 2.0 is down
bash -c 'source experiments/runs/_common.sh; run_dataset dblpquad_pilot10 "${LANGS:-en}"'
echo "[pilot] done: $MODEL"
