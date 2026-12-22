#!/bin/bash
#SBATCH --partition=main
#SBATCH --gpus=0
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --requeue
#SBATCH --output=cluster_logs/%x-%j.out
# Runs after the arrays of a look: resubmits unfinished shards (twice at most), analyses the look, pushes the conclusion
# files and submits the next look if the plan's stopping rule asks for it. No training or evaluation, so no CPU pin.
# Env: PLANS (space-separated), LOOK (empty = template holdout), TRY, MAPS_PY, BRANCH.
set -u
cd "$SLURM_SUBMIT_DIR"
export MAPS_PY BRANCH
HERE=scripts/cluster/2026-12-22

unfinished() {  # plan -> comma list of shards without results
  "$MAPS_PY" - "$1" "$LOOK" <<'PY'
import json, os, sys
p = json.load(open(sys.argv[1])); look = sys.argv[2]
last = p["batches"][look][1] if look else len(p["shards"]) - 1
print(",".join(str(i) for i, s in enumerate(p["shards"][:last + 1]) if not all(
    os.path.exists(f"results/SS/{p['round']}/{a}/seed_{x}/sr.json") for a, x in s)))
PY
}
submit() {  # plan, shards -> array job id
  sbatch --parsable --job-name="$(basename "$1" .json | cut -d- -f4)" --array="$2" --export=ALL,PLAN="$1" $HERE-shard.sbatch
}
push() {
  exec 9>.push.lock; flock 9
  for P in $PLANS; do
    D=results/SS/$("$MAPS_PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['round'])" "$P")
    find "$D" -path '*/snap_*' -prune -o -type f \( -name sr.json -o -name summary.json -o -name config.json -o -name job.json \
      -o -name JOB_DONE -o -name DONE -o -name eval.csv -o -name '*_look*' \) -print0 | xargs -0r git add -f
  done
  [ -d results/SS/HT ] && git add -f results/SS/HT
  git -c user.name=Claude -c user.email=noreply@anthropic.com commit -qm "cluster: $1" || echo "nothing to commit"
  for i in 1 2 3 4 5; do
    git -c user.name=Claude -c user.email=noreply@anthropic.com pull -q --rebase origin "$BRANCH" \
      && git push -q origin "HEAD:$BRANCH" && { echo pushed; return 0; }
    sleep $((i * 20))
  done
  echo "PUSH FAILED"; return 1
}

IDS=
for P in $PLANS; do
  M=$(unfinished "$P")
  [ -z "$M" ] && continue
  echo "$P: unfinished shards $M (try $TRY)"
  if [ "$TRY" -ge 3 ]; then echo "GIVING UP: needs a person"; exit 1; fi
  J=$(submit "$P" "$M") || exit 1
  IDS="$IDS:$J"
done
if [ -n "$IDS" ]; then
  TRY=$((TRY + 1)) sbatch --job-name="$SLURM_JOB_NAME" --dependency="afterany$IDS" --export=ALL $HERE-controller.sbatch
  exit
fi

if [ -z "$LOOK" ]; then
  "$MAPS_PY" scripts/analysis/2026-12-22-template-holdout-analyse.py || exit 1
  push "template holdout results"; exit
fi
"$MAPS_PY" scripts/analysis/2026-12-22-zero-control-analyse.py --plan "$PLANS" --look "$LOOK" || exit 1
NEXT=$("$MAPS_PY" - "$PLANS" "$LOOK" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))["round"]
d = json.load(open(f"results/SS/{r}/{r}_look{sys.argv[2]}.json"))
print(d["next_look"] or "", ",".join(map(str, d["next_shards"])))
PY
)
read -r NL NS <<<"$NEXT" || true
if [ -n "${NL:-}" ]; then
  J=$(submit "$PLANS" "$NS") || exit 1
  LOOK=$NL TRY=1 sbatch --job-name="$SLURM_JOB_NAME" --dependency="afterany:$J" --export=ALL $HERE-controller.sbatch
fi
push "zero control $(basename "$PLANS" .json) look $LOOK"
