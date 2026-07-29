#!/usr/bin/env bash
# TEXT2SPARQL 2025 DBpedia challenge set (100 questions).
# Usage: experiments/runs/run_db25.sh          (LANGS=... LIMIT=... to narrow)
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
run_dataset "db25" "${LANGS:-en,es}"
