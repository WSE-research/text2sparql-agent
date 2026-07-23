#!/bin/bash
# T3.2 orchestrator: full runs in the order defined in tasks.md.
# Quota-aware: when run_experiment.py aborts with exit 3 (consecutive
# fallbacks/errors, the signature of an exhausted free-model daily quota)
# the same run is resumed after an hour; runs are checkpointed per question.
# Usage: bash experiments/run_full.sh  (from the repository root, service on :8001)
set -u
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."

RUNS=(
  "db26 en" "db26 es"
  "db25 en" "db25 es"
  "qald9plus en" "qald9plus de" "qald9plus ru"
  "qald9plus_wd en" "qald9plus_wd de" "qald9plus_wd ru"
  "lcquad50 en"
)

for run in "${RUNS[@]}"; do
  read -r ds lang <<< "$run"
  run_id="full_${ds}_${lang}_openrouter-free"
  # seed English runs with the successful pilot answers (same model/config)
  pilot="experiments/results/pilot_${ds}_openrouter-free/answers.jsonl"
  if [ "$lang" = "en" ] && [ -f "$pilot" ] && [ ! -d "experiments/results/$run_id" ]; then
    mkdir -p "experiments/results/$run_id"
    cp "$pilot" "experiments/results/$run_id/answers.jsonl"
  fi
  attempt=0
  while true; do
    attempt=$((attempt + 1))
    .venv/bin/python experiments/run_experiment.py \
      --dataset "$ds" --lang "$lang" --run-id "$run_id"
    code=$?
    if [ $code -eq 0 ]; then
      echo "RUN_DONE $run_id"
      break
    elif [ $code -eq 3 ]; then
      echo "RUN_QUOTA_WAIT $run_id (attempt $attempt), sleeping 1h"
      sleep 3600
    else
      echo "RUN_ERROR $run_id exit=$code (attempt $attempt)"
      [ $attempt -ge 50 ] && { echo "RUN_GIVEUP $run_id"; break; }
      sleep 300
    fi
  done
done
echo "FULL_BATCH_DONE"
