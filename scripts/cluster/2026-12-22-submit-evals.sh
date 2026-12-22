#!/usr/bin/env bash
# Submit round ER (evaluation only). Run on the BGU login node from the wave-2 clone, after 2026-12-22-submit-wave2.sh:
#   bash scripts/cluster/2026-12-22-submit-evals.sh [--check]
set -euo pipefail
cd "$(dirname "$0")/../.."
export BRANCH=${BRANCH:-claude/project-thread-4nupb4}
export MAPS_PY=${MAPS_PY:-$HOME/projects/RL-seq/.venv/bin/python}
S=scripts/cluster/2026-12-22-evals.py
if "$MAPS_PY" $S --list 2>&1 >/dev/null | grep .; then echo "models are missing, nothing submitted"; exit 1; fi
N=$("$MAPS_PY" $S --list)
mkdir -p cluster_logs
[ "${1:-}" = "--check" ] && { echo "$N tasks, all models found, nothing submitted"; exit 0; }
grep -qs "^ER " .submitted && { echo "ER already submitted"; exit 1; }
j=$(sbatch --parsable --job-name=ER --array="0-$((N - 1))" --export=ALL scripts/cluster/2026-12-22-evals.sbatch)
c=$(sbatch --parsable --job-name=ctl-ER --dependency="afterany:$j" --partition=main --cpus-per-task=1 --mem=4G \
  --output=cluster_logs/%x-%j.out --export=ALL --wrap 'set -e
"$MAPS_PY" scripts/cluster/2026-12-22-evals.py --read
exec 9>.push.lock; flock 9
git add -f results/SS/ER/ER.json results/SS/ER/ER.md
git -c user.name=Claude -c user.email=noreply@anthropic.com commit -qm "cluster: ER evaluation-only results"
for i in 1 2 3 4 5; do git -c user.name=Claude -c user.email=noreply@anthropic.com pull -q --rebase origin "$BRANCH" && git push -q origin "HEAD:$BRANCH" && exit 0; sleep $((i * 20)); done
echo "PUSH FAILED"; exit 1')
printf 'ER array %s\nER controller %s\n' "$j" "$c" | tee -a .submitted
