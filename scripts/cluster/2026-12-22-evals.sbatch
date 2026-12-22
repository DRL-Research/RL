#!/bin/bash
#SBATCH --partition=main
#SBATCH --constraint=cpu128
#SBATCH --gpus=0
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --requeue
#SBATCH --output=cluster_logs/%x-%A_%a.out
# Evaluation-only round ER on finished C7 / C8 / C9 models (docs/reports/2026-12-22/2026-12-22-preregistration-evals.md).
# Env: MAPS_PY. The model folders of the earlier clones are only read; everything is written under results/SS/ER.
set -u
cd "$SLURM_SUBMIT_DIR"
exec "$MAPS_PY" scripts/cluster/2026-12-22-evals.py --task "$SLURM_ARRAY_TASK_ID" --workers 2
