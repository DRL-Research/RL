"""
Nightly job scheduler (runbook §2.2–2.6).

  python scripts/nightly/scheduler.py --queue docs/nightly_queue.yaml --ncores 8 --window-hours 10

Queue format (docs/nightly_queue.yaml):

  protocol_version: v1
  defaults: {episodes: 1800, retries: 2, expected_hours: 0.15, layout: S, eval: all, eval_arms: trained}
  jobs:
    - id: WPF-return_min            # run dir = results/<exp>/<id>/seed_<s>
      exp: WPF
      priority: 10                  # lower runs first
      seeds: [0, 1, 2]              # expanded into one job per seed
      args: "--master-reward return_min"
      depends_on: []                # job ids (all their seeds must be done)
      status: pending

Status of each expanded job lives in results/<exp>/<id>/seed_<s>/status.json
(the queue file itself is never rewritten), so the scheduler is restartable:
done jobs are skipped by run_job.py's idempotency check.

Stop rules: a job is retried up to `retries` times; a job running longer than
2 × expected_hours is killed; the night stops when >25% of finished jobs failed
or ≥3 distinct jobs failed with the same last-line signature.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from collections import Counter

import yaml

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
PY = sys.executable


def expand(queue: dict) -> list[dict]:
    d = queue.get("defaults", {})
    jobs = []
    for j in queue.get("jobs", []):
        if j.get("status", "pending") in ("skipped", "disabled"):
            continue
        for s in j.get("seeds", [0]):
            job = {**d, **j, "seed": int(s)}
            job["key"] = f"{j['id']}/seed_{s}"
            job["out"] = os.path.join(_REPO, "results", j.get("exp", "misc"), j["id"], f"seed_{s}")
            jobs.append(job)
    return jobs


def write_status(job: dict, **fields) -> None:
    os.makedirs(job["out"], exist_ok=True)
    path = os.path.join(job["out"], "status.json")
    cur = json.load(open(path)) if os.path.exists(path) else {}
    cur.update(fields, key=job["key"], updated=time.strftime("%Y-%m-%dT%H:%M:%S"))
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cur, f, indent=2)
    os.replace(tmp, path)  # atomic


def read_status(job: dict) -> dict:
    path = os.path.join(job["out"], "status.json")
    return json.load(open(path)) if os.path.exists(path) else {}


def command(job: dict) -> list[str]:
    cmd = [PY, os.path.join(_REPO, "scripts/run_job.py"), "--out", job["out"], "--seed", str(job["seed"]),
           "--episodes", str(job.get("episodes", 1800)), "--layout", job.get("layout", "S"),
           "--eval", job.get("eval", "all"), "--eval-arms", job.get("eval_arms", "trained")]
    if job.get("train_split"):
        cmd += ["--train-split", job["train_split"]]
    return cmd + ["--"] + shlex.split(job.get("args", ""))


def last_line(job: dict) -> str:
    try:
        lines = [l.strip() for l in open(os.path.join(job["out"], "stdout.log")) if l.strip()]
        return lines[-1][:200] if lines else ""
    except OSError:
        return ""


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--queue", default=os.path.join(_REPO, "docs/nightly_queue.yaml"))
    p.add_argument("--ncores", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--window-hours", type=float, default=10.0)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    queue = yaml.safe_load(open(a.queue))
    jobs = sorted(expand(queue), key=lambda j: (j.get("priority", 100), -j.get("expected_hours", 0.15), j["key"]))
    if a.dry_run:
        for j in jobs:
            print(j["key"], read_status(j).get("status", "pending"), " ".join(command(j)[2:]))
        return 0

    t_end = time.time() + a.window_hours * 3600
    running: dict[str, tuple[subprocess.Popen, float, dict]] = {}
    finished_ok, finished_bad = set(), set()
    signatures = Counter()
    stop_reason = ""

    def done_ids() -> set[str]:
        ids = {}
        for j in jobs:
            ids.setdefault(j["id"], []).append(read_status(j).get("status") == "done")
        return {k for k, v in ids.items() if all(v)}

    while True:
        # reap
        for key, (proc, t0, job) in list(running.items()):
            rc = proc.poll()
            limit = 2 * float(job.get("expected_hours", 0.15)) * 3600
            if rc is None and time.time() - t0 > limit:
                proc.kill()
                rc = -9
            if rc is None:
                continue
            del running[key]
            st = read_status(job)
            attempts = int(st.get("attempts", 0))
            if rc == 0:
                write_status(job, status="done", rc=0, hours=round((time.time() - t0) / 3600, 3))
                finished_ok.add(key)
            else:
                permanent = rc in (3, 4) or attempts >= int(job.get("retries", 2)) + 1
                sig = last_line(job)
                write_status(job, status="failed_permanent" if permanent else "failed", rc=rc,
                             last_line=sig, hours=round((time.time() - t0) / 3600, 3))
                if permanent:
                    finished_bad.add(key)
                    signatures[sig] += 1
        n_fin = len(finished_ok) + len(finished_bad)
        if not stop_reason and n_fin >= 4 and len(finished_bad) / n_fin > 0.25:
            stop_reason = f">25% of finished jobs failed ({len(finished_bad)}/{n_fin})"
        if not stop_reason and signatures and signatures.most_common(1)[0][1] >= 3:
            stop_reason = f"≥3 jobs failed with the same signature: {signatures.most_common(1)[0][0]}"

        # launch
        if not stop_reason and time.time() < t_end:
            ok_ids = done_ids()
            for job in jobs:
                if len(running) >= a.ncores:
                    break
                if job["key"] in running:
                    continue
                st = read_status(job)
                if st.get("status") in ("done", "failed_permanent"):
                    continue
                if any(dep not in ok_ids for dep in job.get("depends_on", []) or []):
                    continue
                if time.time() + float(job.get("expected_hours", 0.15)) * 3600 > t_end + 3600:
                    continue
                write_status(job, status="running", attempts=int(st.get("attempts", 0)) + 1)
                proc = subprocess.Popen(command(job), cwd=_REPO, stdout=subprocess.DEVNULL,
                                        stderr=subprocess.DEVNULL,
                                        env=dict(os.environ, OMP_NUM_THREADS="1"))
                running[job["key"]] = (proc, time.time(), job)
                print(f"[launch] {job['key']}", flush=True)

        if not running:
            pending = [j for j in jobs if read_status(j).get("status") not in ("done", "failed_permanent")]
            if stop_reason or not pending or time.time() >= t_end:
                break
            # pending jobs exist but none can launch (blocked deps) → stop
            if all(any(dep not in done_ids() for dep in (j.get("depends_on") or [])) for j in pending):
                stop_reason = stop_reason or "remaining jobs blocked on dependencies"
                break
        time.sleep(5)

    summary = {"ok": len(finished_ok), "failed_permanent": len(finished_bad), "stop_reason": stop_reason}
    print(json.dumps(summary), flush=True)
    os.makedirs(os.path.join(_REPO, "logs", "nightly"), exist_ok=True)
    with open(os.path.join(_REPO, "logs", "nightly", time.strftime("%Y-%m-%d") + "_scheduler.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return 1 if stop_reason and "blocked" not in stop_reason else 0


if __name__ == "__main__":
    sys.exit(main())
