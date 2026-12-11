#!/bin/bash
# Build the SC8 / SC10 / SC12 conflict pools sequentially (1 worker: cores are busy).
cd /Users/gil/PycharmProjects/RL-ss
PY=~/.venvs/maps-resub/bin/python
for N in ${@:-8 10 12}; do
  L=SC$N
  echo "=== $L $(date)"
  MAPS_N_CTRL=$N MAPS_N_SLOTS=$N $PY scripts/build_conflict_pool_n.py --layout $L --workers 1 \
      --n-candidates 300 --n-plans 100 --max-search 36 --per-combo-search 2 --n-templates 16 \
      --max-success-frac 0.75 --write-scenarios 2>&1 | grep -v "patched\|reward_speed_range"
  echo "=== $L done $(date)"
done
