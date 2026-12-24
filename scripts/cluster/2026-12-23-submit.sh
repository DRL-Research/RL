#!/usr/bin/env bash
# Submit the order-label runs (OL). Run once on the BGU login node, from a fresh clone of this branch:
#   bash scripts/cluster/2026-12-23-submit.sh --check                 preflight only, submits nothing
#   bash scripts/cluster/2026-12-23-submit.sh OL8 OL10 OL12               submit these rounds, in this order
set -euo pipefail
cd "$(dirname "$0")/../.."
DATE=${DATE:-2026-12-23}   # folder and prefix of the plans
export BRANCH=${BRANCH:-claude/project-thread-4nupb4}
export MAPS_PY=${MAPS_PY:-$HOME/projects/RL-seq/.venv/bin/python}
"$MAPS_PY" - <<'PY'
import sys, torch, numpy
from importlib.metadata import version
have = (sys.version[:4], torch.__version__.split("+")[0], numpy.__version__, version("gymnasium"), version("highway-env"))
want = ("3.12", "2.9.1", "2.4.6", "1.2.3", "1.10.2")   # versions of the C7-C9 cluster runs
print(sys.executable, have)
sys.exit(0 if have == want else f"version mismatch, expected {want}")
PY
git fetch -q origin "$BRANCH"
[ "$(git rev-parse HEAD)" = "$(git rev-parse FETCH_HEAD)" ] || { echo "HEAD is not the tip of $BRANCH"; exit 1; }
git diff --quiet HEAD || { echo "tracked files are modified"; exit 1; }
git push -q --dry-run origin "HEAD:$BRANCH" || { echo "cannot push to $BRANCH from here"; exit 1; }
mkdir -p cluster_logs
[ "${1:-}" = "--check" ] && { echo "preflight ok, nothing submitted"; exit 0; }
[ $# -gt 0 ] || { echo "name the rounds to submit"; exit 1; }
for r in "$@"; do
  p=docs/reports/$DATE/$DATE-$r.json
  [ -f "$p" ] || { echo "no plan for $r"; exit 1; }
  grep -qs "^$r " .submitted && { echo "$r already submitted"; exit 1; }
done
for r in "$@"; do
  export PLAN=docs/reports/$DATE/$DATE-$r.json
  last=$("$MAPS_PY" -c "import json,sys; print(len(json.load(open(sys.argv[1]))['shards']) - 1)" "$PLAN")
  j=$(sbatch --parsable --job-name="$r" --array="0-$last" --export=ALL scripts/cluster/2026-12-22-shard.sbatch)
  echo "$r array $j" | tee -a .submitted
  c=$(TRY=1 sbatch --parsable --job-name="ctl-$r" --dependency="afterany:$j" --export=ALL scripts/cluster/2026-12-22-controller-wave2.sbatch)
  echo "$r controller $c" | tee -a .submitted
done
squeue --me -o "%.18i %.10j %.8T %.12l %.6C %f %R"
