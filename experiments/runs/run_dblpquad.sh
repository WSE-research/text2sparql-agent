#!/usr/bin/env bash
# DBLP-QuAD over the live DBLP endpoint, served by the generic agent (2000 questions - set LIMIT).
# Usage: experiments/runs/run_dblpquad.sh          (LANGS=... LIMIT=... to narrow)
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
run_dataset "dblpquad" "${LANGS:-en}"
