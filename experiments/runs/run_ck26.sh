#!/usr/bin/env bash
# TEXT2SPARQL 2026 corporate set (50 questions). Needs the HTWK VPN.
# Usage: experiments/runs/run_ck26.sh          (LANGS=... LIMIT=... to narrow)
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
run_dataset "ck26" "${LANGS:-de,en}"
