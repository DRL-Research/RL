#!/usr/bin/env bash
# R11h C2 eval-time interventions: evaluate the q_both reruns (R11h shard 0, same session:
# checkpoints are not committed) with z zeroed and with random z on eval_val, then push
# eval.csv / DONE / summary.json only.
#   bash scripts/nightly/r11h_interventions.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
BRANCH=${BRANCH:-scenario-search}
export $(.venv/bin/python -c "from src.experiment.scenario_registry import layout_env_vars as f;print(' '.join(f'{k}={v}' for k,v in f('SC10RW').items()))")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
FILES=""
for s in 0 1 2; do
  d=results/SS/R11h/q_both/seed_$s
  [ -f $d/JOB_DONE ] || { echo "skip $d (no JOB_DONE)"; continue; }
  for pp in zero random; do
    o=$d/eval_val_$pp
    .venv/bin/python scripts/eval_job.py --run $d --manifest eval_manifests/SC10RW/eval_val.csv --out $o --proto-plan $pp > /tmp/r11h_${s}_$pp.log 2>&1 &
  done
done
wait
for f in results/SS/R11h/q_both/seed_*/eval_val_{zero,random}/{eval.csv,DONE,summary.json}; do [ -f "$f" ] && FILES="$FILES $f"; done
[ -n "$FILES" ] || { echo "no intervention files"; exit 1; }
git fetch -q origin "$BRANCH"; git add -f $FILES
git commit -q -m "R11h: eval-time z interventions (zero, random) on q_both reruns" || true
for i in 1 2 3 4 5; do git pull -q --rebase origin "$BRANCH" && git push -q origin "HEAD:$BRANCH" && { echo pushed; exit 0; }; sleep $((i*10)); done
echo "push failed"; exit 1
