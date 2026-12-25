#!/usr/bin/env bash
# Round DT (evaluation only): uncontrolled cars, roadside failure, safety measures, car order, computation time.
# Submit once on the BGU login node, from a fresh clone of the branch:
#   bash scripts/cluster/2026-12-25-disturbances.sh --check     preflight, submits nothing
#   bash scripts/cluster/2026-12-25-disturbances.sh             submits everything
# Inside jobs it is called with a step name: dt K | timing N | dt-read
set -euo pipefail
if [ -n "${SLURM_JOB_ID:-}" ] && [ -n "${1:-}" ]; then cd "$SLURM_SUBMIT_DIR"; else cd "$(dirname "$0")/../.."; fi
export BRANCH=${BRANCH:-claude/project-thread-4nupb4}
export MAPS_PY=${MAPS_PY:-$HOME/projects/RL-seq/.venv/bin/python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
DT=scripts/cluster/2026-12-25-disturbances.py
S=scripts/cluster/2026-12-25-disturbances.sh
O=results/SS/DT

push() {   # push MESSAGE PATH...
  local m=$1; shift
  exec 9>.push.lock; flock 9
  git add -f "$@"
  git diff --cached --quiet && { echo "nothing to commit"; return 0; }
  git -c user.name=Claude -c user.email=noreply@anthropic.com commit -qm "cluster: $m"
  for i in 1 2 3 4 5; do
    git -c user.name=Claude -c user.email=noreply@anthropic.com pull -q --rebase --autostash origin "$BRANCH" && git push -q origin "HEAD:$BRANCH" && return 0
    sleep $((i * 20))
  done
  echo "PUSH FAILED"; return 1
}

case "${1:-}" in
dt) exec "$MAPS_PY" $DT --task "$2" --workers 2 ;;
timing) exec "$MAPS_PY" scripts/evaluation/2026-12-25-master-timing.py --cars "$2" --run "$("$MAPS_PY" $DT --first-model "$2")" --out "$O/timing_$2.json" ;;
dt-read) "$MAPS_PY" scripts/analysis/2026-12-25-disturbances-analyse.py; push "DT results" $O/DT.json $O/DT.md $O/timing_*.json ;;
""|--check)
  if "$MAPS_PY" $DT --list 2>&1 >/dev/null | grep .; then echo "models are missing, nothing submitted"; exit 1; fi
  N=$("$MAPS_PY" $DT --list)
  git fetch -q origin "$BRANCH"
  [ "$(git rev-parse HEAD)" = "$(git rev-parse FETCH_HEAD)" ] || { echo "HEAD is not the tip of $BRANCH"; exit 1; }
  git diff --quiet HEAD || { echo "tracked files are modified"; exit 1; }
  git push -q --dry-run origin "HEAD:$BRANCH" || { echo "cannot push to $BRANCH from here"; exit 1; }
  mkdir -p cluster_logs
  [ "${1:-}" = "--check" ] && { echo "preflight ok, $N DT tasks and 3 timing tasks, nothing submitted"; exit 0; }
  grep -qs "^DT " .submitted && { echo "already submitted"; exit 1; }
  sub() {   # sub NAME CPUS MEM EXTRA... -- STEP...
    local name=$1 cpus=$2 mem=$3 x=(); shift 3
    while [ "$1" != "--" ]; do x+=("$1"); shift; done; shift
    local id; id=$(sbatch --parsable --partition=main --gpus=0 --requeue --job-name="$name" --cpus-per-task="$cpus" --mem="$mem" \
      --output=cluster_logs/%x-%A_%a.out --export=ALL "${x[@]}" --wrap "bash $S $*")
    echo "$name $id" >> .submitted; echo "$id"
  }
  dt=$(sub DT 2 6G --constraint=cpu128 --array="0-$((N - 1))" -- dt '$SLURM_ARRAY_TASK_ID')
  tm=$(sub DT-timing 1 4G --constraint=cpu128 --array=8,10,12 -- timing '$SLURM_ARRAY_TASK_ID')
  sub DT-read 1 8G --dependency="afterok:$dt:$tm" -- dt-read > /dev/null
  cat .submitted ;;
*) echo "unknown step $1"; exit 1 ;;
esac
