#!/usr/bin/env bash
# Submit both 2026-12-22 runs. Run once on the BGU login node, from a fresh clone of this branch:
#   bash scripts/cluster/2026-12-22-submit.sh [--check]     (--check: preflight only, submits nothing)
# First wave: 39 shards / 75 jobs (run 1 look n = 10, all of run 2). The controllers submit the other 20 jobs if needed.
set -euo pipefail
cd "$(dirname "$0")/../.."
export BRANCH=${BRANCH:-claude/project-thread-2gzujz}
D=docs/reports/2026-12-22/2026-12-22
if [ -z "${MAPS_PY:-}" ]; then
  for p in .venv/bin/python ~/projects/RL-seq/.venv/bin/python ~/.venvs/maps-resub/bin/python ~/.conda/envs/maps-resub/bin/python; do
    [ -x "$p" ] && { MAPS_PY=$(cd "$(dirname "$p")" && pwd)/python; break; }
  done
fi
[ -n "${MAPS_PY:-}" ] || { echo "No Python found: set MAPS_PY to the interpreter used for C7-C9"; exit 1; }
export MAPS_PY
"$MAPS_PY" - <<'PY'
import sys, torch, numpy, gymnasium, highway_env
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
scontrol show partition main | grep -oE '(DefaultTime|MaxTime)=\S+'
mkdir -p cluster_logs
[ "${1:-}" = "--check" ] && { echo "preflight ok, nothing submitted"; exit 0; }
[ ! -e .submitted ] || { echo "already submitted:"; cat .submitted; exit 1; }

shard() { sbatch --parsable --job-name="$1" --array="$3" --export=ALL,PLAN="$2" scripts/cluster/2026-12-22-shard.sbatch; }
ctl() { PLANS=$2 LOOK=$3 TRY=1 sbatch --parsable --job-name="$1" --dependency="$4" --export=ALL scripts/cluster/2026-12-22-controller.sbatch; }
note() { echo "$*" | tee -a .submitted; }
for r in CZ10 CZ12 CZ8; do
  j=$(shard "$r" "$D-$r-zero-control.json" 0-4); note "$r look 10: array $j"
  c=$(ctl "ctl-$r" "$D-$r-zero-control.json" 10 "afterany:$j"); note "$r controller: $c"
done
dep=afterany; plans=
for k in 0 1 2; do
  p=$D-HT$k-template-holdout.json
  j=$(shard "HT$k" "$p" 0-7); note "HT$k: array $j"
  dep="$dep:$j"; plans="${plans:+$plans }$p"
done
c=$(ctl ctl-HT "$plans" "" "$dep"); note "HT controller: $c"
squeue --me -o "%.18i %.10j %.8T %.12l %.6C %f %R"
