#!/bin/bash
# Nightly preflight (runbook §2.1). Abort the night on any failure.
# ALLOW_UNFROZEN=1 permits calibration nights before docs/PREREGISTRATION.md is frozen.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${PY:-$HOME/.venvs/maps-resub/bin/python}"
cd "$REPO"

[ "$(git rev-parse --abbrev-ref HEAD)" = "resubmission" ] || { echo "WRONG BRANCH"; exit 10; }
git diff --quiet && git diff --cached --quiet || { echo "DIRTY TREE (commit code before a night)"; exit 11; }
if git ls-files | grep -q 'token.json'; then echo "SECRET IN TREE"; exit 12; fi
"$PY" -c "import highway_env, gymnasium, stable_baselines3, torch, yaml, statsmodels" || { echo "ENV BROKEN"; exit 13; }
"$PY" -m pytest -q -x tests/ >/dev/null || { echo "TESTS FAILED"; exit 14; }
free_gb=$(df -g . | awk 'NR==2{print $4}')
[ "$free_gb" -ge 20 ] || { echo "LOW DISK (${free_gb} GB)"; exit 15; }
if ! grep -q "protocol_version: v1" docs/PREREGISTRATION.md 2>/dev/null || ! grep -q "^status: frozen" docs/PREREGISTRATION.md; then
  if [ "${ALLOW_UNFROZEN:-0}" = "1" ]; then echo "WARNING: protocol not frozen (calibration night)"; else echo "PROTOCOL NOT FROZEN"; exit 16; fi
fi
echo "NCORES=${NCORES:-$(( $(sysctl -n hw.ncpu) - 2 ))}"
echo "PREFLIGHT OK $(git rev-parse --short HEAD)"
