#!/usr/bin/env bash
# TEXT2SPARQL 2025 corporate set (50 questions). Needs the HTWK VPN.
# Usage: experiments/runs/run_ck25.sh          (LANGS=... LIMIT=... to narrow)
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
run_dataset "ck25" "${LANGS:-en}"
