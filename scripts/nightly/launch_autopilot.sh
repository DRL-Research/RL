#!/bin/bash
# Launch the overnight autopilot fully detached (survives the terminal / Claude session).
#   bash scripts/nightly/launch_autopilot.sh
# Inspect:  screen -r night   (detach again with Ctrl-a d)
#           tail -f results/autopilot/autopilot.log
set -euo pipefail
NIGHT="$(cd "$(dirname "$0")/../.." && pwd)"
MAIN=/Users/gil/PycharmProjects/RL
PY="$HOME/.venvs/maps-resub/bin/python"
DEADLINE="${DEADLINE:-2026-11-28T10:15}"
NCORES="${NCORES:-8}"
mkdir -p "$NIGHT/results/autopilot" "$MAIN/docs/reports/2026-11-28"
CMD="cd '$NIGHT' && caffeinate -ims '$PY' scripts/nightly/autopilot.py \
  --sweep-dir '$MAIN/results/WP0_reproduce' --sweep-log '$MAIN/logs/WP0_reproduce.log' --deadline '$DEADLINE' --ncores '$NCORES' \
  --report-dirs '$MAIN/docs/reports/2026-11-28' >> results/autopilot/stdout.log 2>&1"
screen -dmS night bash -c "$CMD"
sleep 2
screen -ls | grep night && echo "launched; deadline $DEADLINE, $NCORES cores"
