#!/usr/bin/env bash
# Every dataset, one after another, into a single run prefix.
#
# Strictly sequential: two runs sharing one backend exhaust it and corrupt each
# other's numbers. The service is restarted once at the start (so current code
# is measured) and then reused, because a restart costs ~2 min of model loading.
#
# Usage:
#   experiments/runs/run_all.sh                 # everything
#   LIMIT=10 experiments/runs/run_all.sh        # a quick pass over all of them
#   SKIP='ck25 ck26' experiments/runs/run_all.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export RUN_PREFIX="${RUN_PREFIX:-all}"

# corporate sets need the HTWK VPN; skip them by default when it is not up
DEFAULT_ORDER="db26 db25 lcquad50 qald9plus qald9plus_wd dblpquad ck26 ck25"
ORDER="${ORDER:-$DEFAULT_ORDER}"
SKIP="${SKIP:-}"

first=1
failed=()
for name in $ORDER; do
  [[ " $SKIP " == *" $name "* ]] && { echo "== skipping $name"; continue; }
  echo
  echo "===================== $name ====================="
  # restart the service once, then keep it for the remaining datasets
  if [[ $first -eq 1 ]]; then unset KEEP_SERVICE; first=0; else export KEEP_SERVICE=1; fi
  if ! "$HERE/run_$name.sh"; then
    echo "!! $name failed; continuing with the rest" >&2
    failed+=("$name")
  fi
done

echo
echo "===================== summary ====================="
"${PY:-$HERE/../../.venv/bin/python}" "$HERE/../make_report.py" >/dev/null 2>&1 || true
echo "report: experiments/results/report.md"
if [[ ${#failed[@]} -gt 0 ]]; then
  echo "failed: ${failed[*]}" >&2
  exit 1
fi
