#!/usr/bin/env bash
# TEXT2SPARQL 2026 DBpedia challenge set (50 questions).
# Usage: experiments/runs/run_db26.sh          (LANGS=... LIMIT=... to narrow)
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
run_dataset "db26" "${LANGS:-en,es}"
