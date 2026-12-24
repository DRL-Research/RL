"""Mac night of 2026-12-23: DS10 (docs/reports/2026-12-23/2026-12-23-preregistration-mac.md), with a fixed stop time.

  <venv python> scripts/cluster/2026-12-23-mac-night.py --check
  <venv python> scripts/cluster/2026-12-23-mac-night.py --until 2026-12-24T06:50 [--specs <plan>:<first shard>-<last shard>]

Starts a detached process that keeps the Mac awake. At the stop time (Israel time) it ends the queue and every run of this
round; nothing else is touched. Unfinished runs continue from their last checkpoint (every 500 episodes) when it is started
again with a later --until.
"""
import argparse
import datetime as dt
import json
import os
import signal
import subprocess
import sys
import time
from importlib.metadata import version
from zoneinfo import ZoneInfo

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
STATE = os.path.join(R, "results/SS/_mac")
PLAN = "docs/reports/2026-12-23/2026-12-23-DS10.json"
WANT = ("3.12", "2.9.1", "2.4.6", "1.2.3", "1.10.2")


def now():
    return dt.datetime.now(ZoneInfo("Asia/Jerusalem"))


def night(until, specs):
    env = {**os.environ, "MAPS_PY": sys.executable, "BRANCH": os.environ.get("BRANCH", "claude/project-thread-4nupb4")}
    q = subprocess.Popen([sys.executable, "scripts/nightly/mac_queue.py", "--ncores", "9", *specs], cwd=R, env=env,
                         start_new_session=True)
    while q.poll() is None and now() < until:
        time.sleep(15)
    if q.poll() is None:
        print(f"{now():%H:%M} stop time reached, ending the runs", flush=True)
        for s in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(q.pid, s)
            except ProcessLookupError:
                pass
            for spec in specs:
                rnd = json.load(open(os.path.join(R, spec.split(":")[0])))["round"]
                subprocess.run(["pkill", f"-{int(s)}", "-f", os.path.join(R, "results/SS", rnd) + "/"])
            time.sleep(10)
    print(f"{now():%H:%M} finished", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--until", default="2026-12-24T06:50", help="Israel time")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--run", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--specs", nargs="*", default=[f"{PLAN}:0-8"])
    a = ap.parse_args()
    until = dt.datetime.fromisoformat(a.until).replace(tzinfo=ZoneInfo("Asia/Jerusalem"))
    if a.run:
        return night(until, a.specs)
    import numpy
    import torch
    have = (sys.version[:4], torch.__version__.split("+")[0], numpy.__version__, version("gymnasium"), version("highway-env"))
    print(have)
    if have != WANT:
        sys.exit(f"version mismatch, expected {WANT}")
    if now() >= until:
        sys.exit(f"stop time {until} has passed, nothing started")
    if a.check:
        return
    os.makedirs(STATE, exist_ok=True)
    p = subprocess.Popen(["caffeinate", "-dims", sys.executable, os.path.abspath(__file__), "--run", "--until", a.until,
                          "--specs", *a.specs], cwd=R, stdin=subprocess.DEVNULL, start_new_session=True,
                         stdout=open(os.path.join(STATE, "night.out"), "a"), stderr=subprocess.STDOUT)
    print(f"started, pid {p.pid}, stops at {until:%d %b %H:%M} Israel time")


if __name__ == "__main__":
    main()
