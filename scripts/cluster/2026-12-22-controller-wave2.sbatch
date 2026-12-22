#!/bin/bash
#SBATCH --partition=main
#SBATCH --gpus=0
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --requeue
#SBATCH --output=cluster_logs/%x-%j.out
# Runs after one wave-2 array: resubmits unfinished shards (twice at most), then runs the plan's fixed-n analysis once and
# pushes the conclusion files. No training or evaluation, so no CPU pin. Env: PLAN, TRY, MAPS_PY, BRANCH.
set -u
cd "$SLURM_SUBMIT_DIR"
export MAPS_PY BRANCH PLAN
read -r RND SCRIPT <<<"$("$MAPS_PY" -c "import json,sys; p=json.load(open(sys.argv[1])); print(p['round'], p['analyse'])" "$PLAN")"
M=$("$MAPS_PY" - "$PLAN" <<'PY'
import json, os, sys
p = json.load(open(sys.argv[1]))
print(",".join(str(i) for i, s in enumerate(p["shards"]) if not all(
    os.path.exists(f"results/SS/{p['round']}/{a}/seed_{x}/sr.json") for a, x in s)))
PY
)
if [ -n "$M" ]; then
  echo "$RND: unfinished shards $M (try $TRY)"
  [ "$TRY" -ge 3 ] && { echo "GIVING UP: needs a person"; exit 1; }
  J=$(sbatch --parsable --job-name="$RND" --array="$M" --export=ALL scripts/cluster/2026-12-22-shard.sbatch) || exit 1
  TRY=$((TRY + 1)) sbatch --job-name="$SLURM_JOB_NAME" --dependency="afterany:$J" --export=ALL scripts/cluster/2026-12-22-controller-wave2.sbatch
  exit
fi
"$MAPS_PY" "$SCRIPT" --plan "$PLAN" || exit 1
exec 9>.push.lock; flock 9
D=results/SS/$RND
find "$D" -path '*/snap_*' -prune -o -type f \( -name sr.json -o -name summary.json -o -name config.json -o -name job.json \
  -o -name JOB_DONE -o -name DONE -o -name eval.csv -o -name '*_look*' \) -print0 | xargs -0r git add -f
G="git -c user.name=Claude -c user.email=noreply@anthropic.com"
$G commit -qm "cluster: $RND results" || echo "nothing to commit"
for i in 1 2 3 4 5; do
  $G pull -q --rebase origin "$BRANCH" && git push -q origin "HEAD:$BRANCH" && { echo pushed; exit 0; }
  sleep $((i * 20))
done
echo "PUSH FAILED"; exit 1
