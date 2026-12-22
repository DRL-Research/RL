"""Run sharded rounds on one machine (the Mac) in priority order, resumably, and push conclusion files.

    nohup caffeinate -dims python scripts/nightly/mac_queue.py --ncores 9 \
        C6:0-9 C5_ext:0-6 R11h:0-2 R10cm:0-17 > results/SS/_mac/queue.out 2>&1 &

SPEC = <plan>:<K>[-<L>][,...]; <plan> is docs/reports/2026-12-04/ss/<plan>.json (or a path to a plan JSON).
Each shard runs as `ss_confirm.py --plan P --shard K --ncores N`. pipeline5's gate counts trainers
machine-wide (pgrep), so all launched shards share N slots. Priority: the next shard is launched only
when every job of the shards already launched has started (or finished), so earlier specs get slots first
and later ones backfill.

Resume: the queue is stored in results/SS/_mac/queue.txt and re-read every loop. Re-running the script
with no SPEC continues it; finished shards (all jobs have sr.json) are skipped, and unfinished jobs resume
from <job>/ckpt.pt (MAPS_CKPT_EVERY=500). To put work first, edit queue.txt (e.g. add `C6:10-13` as the
first line). Running with SPECs replaces queue.txt.

After a shard exits: its conclusion files (same list as cloud_shard.sh) are committed and pushed to
$BRANCH (default scenario-search), one push at a time, and ckpt.pt is deleted for jobs with JOB_DONE.
After R11h shard 0 finishes, scripts/nightly/r11h_interventions.sh runs (it pushes its own files).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PLANS = os.path.join(R, "docs", "reports", "2026-12-04", "ss")
STATE = os.path.join(R, "results", "SS", "_mac")
QUEUE, LOG, PID = (os.path.join(STATE, f) for f in ("queue.txt", "queue.log", "queue.pid"))
BRANCH = os.environ.get("BRANCH", "scenario-search")
PY = os.environ.get("MAPS_PY") or sys.executable
CONCLUSION = ("summary.json", "config.json", "sr.json", "job.json", "JOB_DONE")


def log(msg):
    line = f"[{dt.datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def plan_path(name):
    return name if name.endswith(".json") else os.path.join(PLANS, f"{name}.json")


def parse(spec):
    name, ks = spec.split(":")
    out = []
    for part in ks.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return [(name, k) for k in out]


def read_queue():
    if not os.path.exists(QUEUE):
        return []
    return [s for line in open(QUEUE) for s in parse(line.split("#")[0].strip()) if line.split("#")[0].strip()]


def jobs(name, k):
    p = json.load(open(plan_path(name)))
    return [os.path.join(R, "results", "SS", p["round"], a, f"seed_{s}") for a, s in p["shards"][k]]


def done(d):
    return os.path.exists(os.path.join(d, "sr.json"))


def running_dirs():
    """Job dirs that have a run_job / trainer / eval process (the --out or --run argument)."""
    ps = subprocess.run(["ps", "axww", "-o", "command"], capture_output=True, text=True).stdout.splitlines()
    dirs = set()
    for line in ps:
        t = line.split()
        for i, x in enumerate(t[:-1]):
            if x in ("--out", "--run"):
                dirs.add(os.path.normpath(t[i + 1]))
    return dirs


def files_for(d):
    fs = [os.path.join(d, f) for f in CONCLUSION if os.path.exists(os.path.join(d, f))]
    for e in sorted(os.listdir(d)) if os.path.isdir(d) else []:
        if e.startswith("eval_"):
            fs += [os.path.join(d, e, f) for f in ("eval.csv", "DONE", "summary.json")
                   if os.path.isfile(os.path.join(d, e, f))]
    return fs


def git(*a):
    return subprocess.run(["git", *a], cwd=R, capture_output=True, text=True)


def push(name, k, rc):
    ds = jobs(name, k)
    for d in ds:   # checkpoints are never committed; free the disk once the job is complete
        if os.path.exists(os.path.join(d, "JOB_DONE")) and os.path.exists(os.path.join(d, "ckpt.pt")):
            os.remove(os.path.join(d, "ckpt.pt"))
    fs = [os.path.relpath(f, R) for d in ds for f in files_for(d)]
    if not fs:
        log(f"{name} shard {k}: no conclusion files (rc {rc})")
        return
    git("add", "-f", *fs)
    n = sum(done(d) for d in ds)
    git("commit", "-q", "-m", f"{json.load(open(plan_path(name)))['round']} ({name}) shard {k} [Mac]: "
                              f"conclusion files ({n} jobs, rc {rc})")
    for i in range(5):
        if git("pull", "-q", "--rebase", "--autostash", "origin", BRANCH).returncode == 0 and \
                git("push", "-q", "origin", f"HEAD:{BRANCH}").returncode == 0:
            log(f"{name} shard {k}: pushed {n}/{len(ds)} jobs (rc {rc})")
            return
        time.sleep(10 * (i + 1))
    log(f"{name} shard {k}: PUSH FAILED (commit kept locally; next push retries)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="*")
    ap.add_argument("--ncores", type=int, default=9)
    ap.add_argument("--poll", type=int, default=30)
    ap.add_argument("--dry", action="store_true", help="print the queue state and exit")
    a = ap.parse_args()
    os.makedirs(STATE, exist_ok=True)
    if a.specs:
        for s in a.specs:
            parse(s)
        open(QUEUE, "w").write("\n".join(a.specs) + "\n")
    q = read_queue()
    if a.dry:
        run = running_dirs()
        for name, k in q:
            ds = jobs(name, k)
            print(f"{name}:{k}  done {sum(map(done, ds))}/{len(ds)}  running {sum(os.path.normpath(d) in run for d in ds)}")
        return
    if os.path.exists(PID):
        old = int(open(PID).read() or 0)
        try:
            os.kill(old, 0)
            sys.exit(f"mac_queue already running (pid {old})")
        except (ProcessLookupError, ValueError):
            pass
    open(PID, "w").write(str(os.getpid()))
    env = {**os.environ, "MAPS_CKPT_EVERY": os.environ.get("MAPS_CKPT_EVERY", "500"), "MAPS_PY": PY}
    procs, side = {}, None          # (name, k) -> Popen; side = r11h_interventions process
    pending_push, fails = [], {}
    log(f"start: {len(q)} shards, ncores {a.ncores}, python {PY}")
    while True:
        q = read_queue()
        for key, p in list(procs.items()):
            if p.poll() is not None:
                pending_push.append((key, p.returncode))
                if not all(map(done, jobs(*key))):
                    fails[key] = fails.get(key, 0) + 1
                    log(f"{key[0]} shard {key[1]} exited rc {p.returncode} with unfinished jobs "
                        f"(attempt {fails[key]}/2){'; giving up on it until restart' if fails[key] >= 2 else ''}")
                del procs[key]
        if side is not None and side.poll() is not None:
            log(f"r11h_interventions.sh exited rc {side.returncode}")
            side = None
        if side is None:            # pushes are serial and never overlap the interventions script's own push
            for (name, k), rc in pending_push:
                push(name, k, rc)
                if name == "R11h" and k == 0 and all(map(done, jobs(name, k))) and \
                        not os.path.exists(os.path.join(STATE, "r11h_interventions.done")):
                    log("R11h shard 0 done: running r11h_interventions.sh")
                    side = subprocess.Popen(["bash", "scripts/nightly/r11h_interventions.sh"], cwd=R, env=env,
                                            stdout=open(os.path.join(STATE, "r11h_interventions.out"), "a"),
                                            stderr=subprocess.STDOUT)
                    open(os.path.join(STATE, "r11h_interventions.done"), "w").write(dt.datetime.now().isoformat())
            pending_push = []
        run = running_dirs()
        waiting = sum(1 for key in procs for d in jobs(*key) if not done(d) and os.path.normpath(d) not in run)
        todo = [key for key in q if key not in procs and fails.get(key, 0) < 2 and not all(map(done, jobs(*key)))]
        if waiting == 0 and todo:
            name, k = todo[0]
            out = open(os.path.join(STATE, f"{os.path.basename(name)}_shard{k:02d}.out"), "a")
            procs[(name, k)] = subprocess.Popen(
                [PY, "scripts/nightly/ss_confirm.py", "--plan", plan_path(name), "--shard", str(k),
                 "--ncores", str(a.ncores)], cwd=R, env=env, stdout=out, stderr=subprocess.STDOUT)
            log(f"launch {name} shard {k} ({len(jobs(name, k))} jobs)")
            time.sleep(5)
            continue
        if not procs and not todo and side is None and not pending_push:
            log("queue empty: all shards done")
            os.remove(PID)
            return
        time.sleep(a.poll)


if __name__ == "__main__":
    main()
