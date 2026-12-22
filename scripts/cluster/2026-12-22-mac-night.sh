#!/usr/bin/env bash
# Mac night of 2026-12-22: timing on the idle machine, then MR10 (docs/reports/2026-12-22/2026-12-22-preregistration-mac.md).
#   MAPS_PY=<python of an existing RL venv> bash scripts/cluster/2026-12-22-mac-night.sh
# Starts a detached process that survives the terminal and keeps the Mac awake. Run it again to resume after a stop.
set -euo pipefail
cd "$(dirname "$0")/../.."
export BRANCH=${BRANCH:-claude/project-thread-4nupb4} MAPS_PY=${MAPS_PY:-$PWD/.venv/bin/python}
"$MAPS_PY" - <<'PY'
import sys, torch, numpy
from importlib.metadata import version
have = (sys.version[:4], torch.__version__.split("+")[0], numpy.__version__, version("gymnasium"), version("highway-env"))
want = ("3.12", "2.9.1", "2.4.6", "1.2.3", "1.10.2")
print(have)
sys.exit(0 if have == want else f"version mismatch, expected {want}")
PY
[ "${1:-}" = "--check" ] && exit 0
mkdir -p results/SS/_mac results/SS/TIMING
cat > results/SS/_mac/night.sh <<'N'
[ -f results/SS/TIMING/DONE ] || { "$MAPS_PY" scripts/analysis/2026-12-22-timing.py > results/SS/TIMING/timing.log 2>&1 && touch results/SS/TIMING/DONE; }
exec "$MAPS_PY" scripts/nightly/mac_queue.py --ncores 9 "docs/reports/2026-12-22/2026-12-22-MR10.json:0-9"
N
nohup caffeinate -dims bash results/SS/_mac/night.sh > results/SS/_mac/night.out 2>&1 &
echo "started, pid $!"
