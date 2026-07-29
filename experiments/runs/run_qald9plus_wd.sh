#!/usr/bin/env bash
# QALD-9-plus over Wikidata (136 questions; 10 languages available).
# Usage: experiments/runs/run_qald9plus_wd.sh          (LANGS=... LIMIT=... to narrow)
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
run_dataset "qald9plus_wd" "${LANGS:-en,de}"
