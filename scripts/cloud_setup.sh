#!/usr/bin/env bash
# Set up the resubmission environment on a fresh Linux machine (e.g. the
# Claude Code cloud environment "RL"). Safe to run more than once.
#
#   bash scripts/cloud_setup.sh            # install + quick smoke test
#   SMOKE=full bash scripts/cloud_setup.sh # install + full test suite (~5 min)
#   SMOKE=0 bash scripts/cloud_setup.sh    # install only
#
# Creates .venv/ in the repo root (gitignored). Activate with:
#   source .venv/bin/activate
set -euo pipefail
cd "$(dirname "$0")/.."

VENV=.venv
PY_VER=3.12
SMOKE=${SMOKE:-quick}
# CPU wheels for torch on Linux (the default index pulls ~2 GB of CUDA libs).
TORCH_INDEX=https://download.pytorch.org/whl/cpu

if [ ! -x "$VENV/bin/python" ]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv --python "$PY_VER" "$VENV" || uv venv "$VENV"
  else
    PY=$(command -v "python$PY_VER" || command -v python3)
    "$PY" -m venv "$VENV"
  fi
fi

if command -v uv >/dev/null 2>&1; then
  PIP=(uv pip install --python "$VENV/bin/python")
else
  "$VENV/bin/python" -m pip install -q --upgrade pip
  PIP=("$VENV/bin/python" -m pip install -q)
fi

EXTRA=()
if [ "$(uname -s)" = "Linux" ]; then
  EXTRA=(--extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match)
  # plain pip does not know --index-strategy
  command -v uv >/dev/null 2>&1 || EXTRA=(--extra-index-url "$TORCH_INDEX")
fi

"${PIP[@]}" ${EXTRA[@]+"${EXTRA[@]}"} -r requirements-resub.lock.txt
"${PIP[@]}" --no-deps -e .

"$VENV/bin/python" -c "import torch, gymnasium, highway_env, stable_baselines3, src, highwayenv; print('imports ok; torch', torch.__version__, 'python', __import__('sys').version.split()[0])"

case "$SMOKE" in
  0) ;;
  full) "$VENV/bin/python" -m pytest -q tests ;;
  job)  # end-to-end: 3-episode train + eval on SC10RW (~1.5 min on one core)
    "$VENV/bin/python" -m pytest -q tests/test_ego_obs.py tests/test_aux_sched.py
    OUT=$(mktemp -d)/smoke
    # layouts need env vars (scenario_registry.layout_env_vars); the nightly runners set them
    env $("$VENV/bin/python" -c "from src.experiment.scenario_registry import layout_env_vars as f; print(' '.join(f'{k}={v}' for k,v in f('SC10RW').items()))") \
      "$VENV/bin/python" scripts/run_job.py --out "$OUT" --seed 0 --episodes 3 --layout SC10RW \
        --train-split id --eval id --eval-arms trained -- \
        --method maps_q --own-obs egof --master-canon --master-arch attn --per-agent-z \
        --embedding-size 8 --mixer qmix --master-aux 1.0 --aux-target both
    test -f "$OUT/DONE" && echo "smoke job ok: $OUT" ;;
  *) "$VENV/bin/python" -m pytest -q tests/test_ego_obs.py tests/test_aux_sched.py ;;
esac
# In a Claude Code session hook, put the venv on PATH for the rest of the session.
if [ -n "${CLAUDE_ENV_FILE:-}" ]; then
  echo "export VIRTUAL_ENV=$PWD/$VENV" >> "$CLAUDE_ENV_FILE"
  echo "export PATH=$PWD/$VENV/bin:\$PATH" >> "$CLAUDE_ENV_FILE"
fi
echo "cloud_setup: done"
