#!/usr/bin/env bash
# Run one shard of a confirmatory round in a cloud session and push only its
# conclusion files (per-job summary.json, config.json, sr.json, job.json,
# JOB_DONE and eval_<split>_trained/{eval.csv,DONE,summary.json}; never logs or checkpoints) to scenario-search.
#
#   bash scripts/cloud_shard.sh docs/reports/2026-12-04/ss/C5.json 3
#
# Each job writes to results/SS/<round>/<arm>/seed_<s>/, so shards never touch
# the same files; the push rebases on whatever other shards pushed meanwhile.
#
# Restarts: training checkpoints every MAPS_CKPT_EVERY episodes (default 500) to
# <job>/ckpt.pt on local disk; if the session dies, run the same command again and
# every unfinished job resumes from its last checkpoint (bit-identical to an
# uninterrupted run, tests/test_ckpt_resume.py); finished jobs are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
PLAN=$1
K=$2
BRANCH=${BRANCH:-scenario-search}
ROUND=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['round'])" "$PLAN")

[ -x .venv/bin/python ] || SMOKE=0 bash scripts/cloud_setup.sh
export MAPS_CKPT_EVERY=${MAPS_CKPT_EVERY:-500}
.venv/bin/python scripts/nightly/ss_confirm.py --plan "$PLAN" --shard "$K" --ncores 4
RC=$?

FILES=$(python3 - "$PLAN" "$K" <<'EOF'
import json, os, sys
p = json.load(open(sys.argv[1])); k = int(sys.argv[2])
for arm, s in p["shards"][k]:
    d = f"results/SS/{p['round']}/{arm}/seed_{s}"
    for f in ("summary.json", "config.json", "sr.json", "job.json", "JOB_DONE"):
        if os.path.exists(os.path.join(d, f)):
            print(os.path.join(d, f))
    for e in sorted(os.listdir(d)) if os.path.isdir(d) else []:   # eval_<split>_trained/{eval.csv,DONE}
        for f in ("eval.csv", "DONE", "summary.json"):
            if e.startswith("eval_") and os.path.isfile(os.path.join(d, e, f)):
                print(os.path.join(d, e, f))
EOF
)
[ -n "$FILES" ] || { echo "shard $K: no conclusion files (rc $RC)"; exit 1; }

git fetch origin "$BRANCH" && git checkout -q "$BRANCH" 2>/dev/null || git checkout -q -B "$BRANCH" "origin/$BRANCH"
git add -f $FILES
git commit -q -m "$ROUND shard $K: conclusion files ($(echo "$FILES" | grep -c sr.json) jobs, rc $RC)" || true
for i in 1 2 3 4 5; do
  git pull -q --rebase origin "$BRANCH" && git push -q origin "HEAD:$BRANCH" && { echo "shard $K pushed (rc $RC)"; exit $RC; }
  sleep $((i * 10))
done
echo "shard $K: push failed"; exit 1
