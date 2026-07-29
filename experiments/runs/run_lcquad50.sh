#!/usr/bin/env bash
# LC-QuAD 1.0 sample over DBpedia (50 questions, seed 42).
# Usage: experiments/runs/run_lcquad50.sh          (LANGS=... LIMIT=... to narrow)
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
run_dataset "lcquad50" "${LANGS:-en}"
