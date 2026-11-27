#!/bin/bash
# One night: preflight → scheduler → morning report.  Run inside tmux:
#   tmux new -d -s nightly 'bash scripts/nightly/run_night.sh'
# Env: NCORES (default ncpu-2), WINDOW_HOURS (default 10), ALLOW_UNFROZEN=1 for calibration nights.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${PY:-$HOME/.venvs/maps-resub/bin/python}"
NCORES="${NCORES:-$(( $(sysctl -n hw.ncpu) - 2 ))}"
WINDOW_HOURS="${WINDOW_HOURS:-10}"
DATE="$(date +%F)"
mkdir -p "$REPO/logs/nightly"
LOG="$REPO/logs/nightly/$DATE.log"
cd "$REPO"
caffeinate -dimsu -t $(( (${WINDOW_HOURS%.*} + 1) * 3600 )) &
CAF=$!
{
  if bash scripts/nightly/preflight.sh; then
    "$PY" scripts/nightly/scheduler.py --queue docs/nightly_queue.yaml --ncores "$NCORES" --window-hours "$WINDOW_HOURS"
  else
    echo "PREFLIGHT FAILED — no jobs launched"
  fi
  "$PY" scripts/nightly/morning_report.py --date "$DATE"
} >> "$LOG" 2>&1
kill "$CAF" 2>/dev/null || true
