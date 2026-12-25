#!/usr/bin/env bash
# Rounds SD and NP, the curve data, and the 14 / 16-car scenario pools. No training.
# Submit once on the BGU login node, from a fresh clone of the branch:
#   bash scripts/cluster/2026-12-25-evals.sh --check     preflight, submits nothing
#   bash scripts/cluster/2026-12-25-evals.sh             submits everything, chained by dependencies
# Inside jobs it is called with a step name: pool K | assemble K... | gate K | sd K | sd-read | np K | np-read | curves
set -euo pipefail
if [ -n "${SLURM_JOB_ID:-}" ] && [ -n "${1:-}" ]; then cd "$SLURM_SUBMIT_DIR"; else cd "$(dirname "$0")/../.."; fi
export BRANCH=${BRANCH:-claude/project-thread-4nupb4}
export MAPS_PY=${MAPS_PY:-$HOME/projects/RL-seq/.venv/bin/python}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
NP=scripts/cluster/2026-12-25-new-patterns.py
SD=scripts/evaluation/2026-12-25-scheduler-under-disturbance.py
LAYOUTS=(SC8N SC10N SC12N SC14 SC16); CARS=(8 10 12 14 16)
S=scripts/cluster/2026-12-25-evals.sh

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
pool)
  L=${LAYOUTS[$2]}; N=${CARS[$2]}; X=(); T=16
  if [[ $L == *N ]]; then X=(--exclude-layout "${L%N}"); T=24; fi
  MAPS_N_CTRL=$N MAPS_N_SLOTS=$N exec "$MAPS_PY" scripts/build_conflict_pool_n.py --layout "$L" --seed 20261225 --workers "${WORKERS:-8}" \
    --n-candidates "${CAND:-300}" --n-plans "${PLANS:-100}" --max-search 48 --per-combo-search 2 --n-templates "$T" --max-success-frac 0.75 "${X[@]}" ;;
assemble)
  F=(src/experiment/scenarios.py); shift
  for k in "$@"; do
    L=${LAYOUTS[$k]}; export MAPS_N_CTRL=${CARS[$k]} MAPS_N_SLOTS=${CARS[$k]}
    [ -f "eval_manifests/$L/pool_build.json" ] || { echo "$L was not built"; exit 1; }
    "$MAPS_PY" scripts/build_conflict_pool_n.py --layout "$L" --from-json
    "$MAPS_PY" scripts/make_splits.py --reps 10 --layouts "$L,${L}RW" > /dev/null
    "$MAPS_PY" scripts/build_conflict_pool_n.py --layout "$L" --workers "${WORKERS:-8}" --verify
    F+=("eval_manifests/$L" "eval_manifests/${L}RW")
  done
  push "scenario pools, layouts ${F[*]:1}" "${F[@]}" ;;
gate)
  N=${CARS[$2]}; O=results/SS/GATE/$N
  export MAPS_N_CTRL=$N MAPS_N_SLOTS=$N MAPS_POS_RANGE=200 MAPS_VEL_RANGE=30
  for r in "fcfs --param margin=0.25 --param box=11" "idm"; do
    # shellcheck disable=SC2086
    "$MAPS_PY" scripts/evaluation/eval_rules.py --rule $r --layout "SC${N}RW" --manifest "eval_manifests/SC${N}RW/eval_all.csv" --out "$O/${r%% *}"
  done
  push "scheduler and IDM at $N cars" "$O"/*/eval.csv ;;
sd) exec "$MAPS_PY" $SD --run --cars "$2" --workers 8 ;;
sd-read) "$MAPS_PY" $SD --read; push "SD results" results/SS/SD/SD.json results/SS/SD/SD.md ;;
np) exec "$MAPS_PY" $NP --task "$2" --workers 2 ;;
np-read) "$MAPS_PY" $NP --read; push "NP results" results/SS/NP/NP.json results/SS/NP/NP.md $(find results/SS/NP -name eval.csv) ;;
curves) "$MAPS_PY" scripts/figures/2026-12-25-collect-curves.py; push "learning curves of the main comparison" results/SS/CURVES/checkpoints.csv results/SS/CURVES/training.csv ;;
""|--check)
  if "$MAPS_PY" $NP --list 2>&1 >/dev/null | grep .; then echo "models are missing, nothing submitted"; exit 1; fi
  N=$("$MAPS_PY" $NP --list)
  git fetch -q origin "$BRANCH"
  [ "$(git rev-parse HEAD)" = "$(git rev-parse FETCH_HEAD)" ] || { echo "HEAD is not the tip of $BRANCH"; exit 1; }
  git diff --quiet HEAD || { echo "tracked files are modified"; exit 1; }
  git push -q --dry-run origin "HEAD:$BRANCH" || { echo "cannot push to $BRANCH from here"; exit 1; }
  mkdir -p cluster_logs
  [ "${1:-}" = "--check" ] && { echo "preflight ok, $N NP tasks, nothing submitted"; exit 0; }
  grep -qs "^NP " .submitted && { echo "already submitted"; exit 1; }
  sub() {   # sub NAME CPUS MEM EXTRA... -- STEP...
    local name=$1 cpus=$2 mem=$3 x=(); shift 3
    while [ "$1" != "--" ]; do x+=("$1"); shift; done; shift
    local id; id=$(sbatch --parsable --partition=main --gpus=0 --requeue --job-name="$name" --cpus-per-task="$cpus" --mem="$mem" \
      --output=cluster_logs/%x-%A_%a.out --export=ALL "${x[@]}" --wrap "bash $S $*")
    echo "$name $id" >> .submitted; echo "$id"
  }
  sub CURVES 1 4G -- curves > /dev/null
  sd=$(sub SD 8 8G --constraint=cpu128 --array=8,10,12 -- sd '$SLURM_ARRAY_TASK_ID')
  sub SD-read 1 4G --dependency="afterok:$sd" -- sd-read > /dev/null
  pool=$(sub POOL 8 8G --constraint=cpu128 --array=0-2 -- pool '$SLURM_ARRAY_TASK_ID')
  asm=$(sub ASSEMBLE 8 8G --constraint=cpu128 --dependency="afterok:$pool,afterany:$sd" -- assemble 0 1 2)
  np=$(sub NP 2 6G --constraint=cpu128 --array="0-$((N - 1))" --dependency="afterok:$asm" -- np '$SLURM_ARRAY_TASK_ID')
  sub NP-read 1 4G --dependency="afterok:$np" -- np-read > /dev/null
  # The larger fleets come after NP, so that a failure there cannot hold up the unseen patterns or change a file under them.
  big=$(sub POOL-large 8 8G --constraint=cpu128 --array=3-4 -- pool '$SLURM_ARRAY_TASK_ID')
  for k in 3 4; do
    big=$(sub "ASSEMBLE-large" 8 8G --constraint=cpu128 --dependency="afterany:$big:$np" -- assemble $k)
    sub GATE 1 4G --constraint=cpu128 --dependency="afterok:$big" -- gate $k > /dev/null
  done
  cat .submitted ;;
*) echo "unknown step $1"; exit 1 ;;
esac
