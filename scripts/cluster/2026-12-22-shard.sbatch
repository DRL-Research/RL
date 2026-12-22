#!/bin/bash
#SBATCH --partition=main
#SBATCH --constraint=cpu128
#SBATCH --gpus=0
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --requeue
#SBATCH --output=cluster_logs/%x-%A_%a.out
# One shard (two jobs) of a 2026-12-22 plan. Env: PLAN, MAPS_PY. Resumes from ckpt.pt after a requeue.
set -u
cd "$SLURM_SUBMIT_DIR"
echo "node $(hostname) $(lscpu | grep 'Model name') plan $PLAN shard $SLURM_ARRAY_TASK_ID"
export MAPS_PY MAPS_CKPT_EVERY=500
# --ncores 1000 switches off ss_confirm's per-machine process gate; SLURM allocates the CPUs here.
exec "$MAPS_PY" scripts/nightly/ss_confirm.py --plan "$PLAN" --shard "$SLURM_ARRAY_TASK_ID" --ncores 1000
