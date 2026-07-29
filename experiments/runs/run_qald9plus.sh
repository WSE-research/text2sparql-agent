#!/usr/bin/env bash
# QALD-9-plus over DBpedia (150 questions; 10 languages available).
# Usage: experiments/runs/run_qald9plus.sh          (LANGS=... LIMIT=... to narrow)
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
run_dataset "qald9plus" "${LANGS:-en,de}"
