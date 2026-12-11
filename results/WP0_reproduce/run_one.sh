#!/bin/bash
# usage: run_one.sh <rel_dir> <train args...>
set -u
R=/Users/gil/PycharmProjects/RL; PY=~/.venvs/maps-resub/bin/python
d=$R/results/WP0_reproduce/$1; shift
mkdir -p "$d"
OMP_NUM_THREADS=1 $PY $R/scripts/training/train_single_master.py --episodes 1800 --out "$d" "$@" > "$d/train.log" 2>&1 || { echo "FAIL train $d"; exit 1; }
OMP_NUM_THREADS=1 $PY $R/scripts/eval_job.py --run "$d" --manifest $R/eval_manifests/S/eval_all.csv --out "$d/eval_all" > "$d/eval.log" 2>&1 || { echo "FAIL eval $d"; exit 1; }
echo "OK $d"
