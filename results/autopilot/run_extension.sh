#!/bin/bash
# Waits for the autopilot to finish, then runs queue_X.yaml (stop by 10:05).
cd /Users/gil/PycharmProjects/RL-night
L=results/autopilot/autopilot.log
until grep -q "autopilot finished" $L || ! screen -ls | grep -q "\.night"; do sleep 60; done
echo "[$(date +%T)] extension start" >> results/autopilot/extension.log
now=$(date +%s); end=$(date -j -f "%Y-%m-%dT%H:%M" "2026-11-28T10:05" +%s)
hrs=$(python3 -c "print(max(0.1,($end-$now)/3600))")
caffeinate -ims ~/.venvs/maps-resub/bin/python scripts/nightly/scheduler.py --queue results/autopilot/queue_X.yaml --ncores 8 --window-hours $hrs >> results/autopilot/extension.log 2>&1
echo "[$(date +%T)] extension finished rc=$?" >> results/autopilot/extension.log
