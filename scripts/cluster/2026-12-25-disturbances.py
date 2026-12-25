"""Round DT: finished MAPS and QMIX models and the scheduler with uncontrolled cars, a failing roadside unit, reordered cars,
and safety measures (evaluation only).

  python scripts/cluster/2026-12-25-disturbances.py --list        number of tasks, and any missing model
  python scripts/cluster/2026-12-25-disturbances.py --task K      one task (skips finished evaluations)
  python scripts/cluster/2026-12-25-disturbances.py --all --workers W      every evaluation on one machine, primary question first
  python scripts/cluster/2026-12-25-disturbances.py --missing     evaluations without a DONE file
  python scripts/cluster/2026-12-25-disturbances.py --train-rows N OUT.csv    training scenarios of N cars as a manifest, for debugging
  python scripts/cluster/2026-12-25-disturbances.py --typical     episode length of the scheduler on training scenarios (sets TYPICAL)
  python scripts/cluster/2026-12-25-disturbances.py --one-scheduler N COND MANIFEST OUT      (needs the variables of car_env)

Plan: docs/reports/2026-12-25/2026-12-25-preregistration-disturbances.md. Models: those of round NP (2026-12-25-new-patterns.py).
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
OUT = os.path.join(R, "results/SS/DT")
_spec = importlib.util.spec_from_file_location("np_round", os.path.join(R, "scripts/cluster/2026-12-25-new-patterns.py"))
np_round = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(np_round)

CARS = (8, 10, 12)
# Mean number of decision steps of the scheduler's successful episodes on the training scenarios (--typical), rounded.
TYPICAL = {8: 17, 10: 22, 12: 28}
QUARTER, HALF = {8: 4, 10: 6, 12: 7}, {8: 8, 10: 11, 12: 14}     # 25% and 50% of it, in whole steps
PER_TASK = 2          # models per task


def outage(n, mode):
    return {f"out25_{mode}": ["--outage-at", str(QUARTER[n]), "--outage-mode", mode],
            f"out50_{mode}": ["--outage-at", str(HALF[n]), "--outage-mode", mode],
            f"outrand_{mode}": ["--outage-at", "random", "--outage-typical", str(TYPICAL[n]), "--outage-mode", mode]}


def conditions(n, method):
    """Condition -> flags of scripts/eval_job.py. --safety is always on: it only reads."""
    c = {"none": [], **{f"k{k}": ["--uncontrolled", str(k)] for k in (1, 2, 4)}}
    if method == "q_both":
        c.update({**outage(n, "zero"), **outage(n, "hold")})
        c.update({f"order{s}": ["--slot-perm", str(s)] for s in (1, 2, 3)})
        c.update({f"netorder{s}": ["--slot-perm-net", str(s)] for s in (1, 2, 3)})
    if method == "scheduler":
        c.update({f"k{k}_informed": ["--uncontrolled", str(k), "--informed"] for k in (1, 2, 4)})
        c.update({**outage(n, "hold"), **outage(n, "idm")})
        c.update({f"order{s}": ["--slot-perm", str(s)] for s in (1, 2, 3)})
        c["all_idm"] = ["--uncontrolled", str(n)]
    return {k: v + ["--safety"] for k, v in c.items()}


def models():
    return [t for t in np_round.models() if t[1] in ("q_both", "qmix")]


def tasks():
    """Groups of models of one car count and method, then one task per car count for the scheduler."""
    groups = {}
    for t in models():
        groups.setdefault(t[:2], []).append(t)
    out = [g[i:i + PER_TASK] for g in groups.values() for i in range(0, len(g), PER_TASK)]
    return out + [[(n, "scheduler", 0, None)] for n in CARS]


def folder(n, m, s, cond):
    return os.path.join(OUT, str(n), m, f"seed_{s}", cond)


def evaluations():
    return [(*t, c) for task in tasks() for t in task for c in conditions(t[0], t[1])]


def in_order():
    """The primary question first (2 uncontrolled cars, and undisturbed), then the rest; within a condition by seed, so all car counts advance."""
    first = ["k2", "none", "k4", "k1", "outrand_zero", "outrand_hold", "outrand_idm"]
    rank = lambda c: first.index(c) if c in first else len(first)  # noqa: E731
    return sorted(evaluations(), key=lambda t: (rank(t[4]), t[1] == "qmix", t[4], t[1] != "scheduler", t[2], t[0]))


def car_env(n):
    return {**os.environ, "MAPS_N_CTRL": str(n), "MAPS_N_SLOTS": str(n), "MAPS_POS_RANGE": "200", "MAPS_VEL_RANGE": "30",
            "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def evaluate(n, m, s, run, cond, manifest="", out=""):
    out = out or folder(n, m, s, cond)
    if os.path.exists(os.path.join(out, "DONE")):
        return 0
    manifest = manifest or os.path.join(R, f"eval_manifests/SC{n}RW/eval_id.csv")
    if m == "scheduler":
        cmd = [sys.executable, os.path.abspath(__file__), "--one-scheduler", str(n), cond, manifest, out]
    else:
        cmd = [sys.executable, os.path.join(R, "scripts/eval_job.py"), "--run", run, "--manifest", manifest, "--out", out,
               *conditions(n, m)[cond]]
    return subprocess.call(cmd, env=car_env(n), cwd=R, stdout=subprocess.DEVNULL)


def one_scheduler(n, cond, manifest, out):
    """The scheduler with the settings that make MAPS's labels, through the same evaluation loop as the models."""
    sys.path[:0] = [R, os.path.join(R, "scripts")]
    import eval_job
    import src.baseline.common as common
    from src.baseline.fcfs import FCFSReservationPolicy
    ap = argparse.ArgumentParser()
    ap.add_argument("--uncontrolled", type=int, default=0)
    ap.add_argument("--outage-at", default="")
    ap.add_argument("--outage-typical", type=int, default=0)
    ap.add_argument("--outage-mode", default="hold")
    ap.add_argument("--slot-perm", type=int, default=0)
    ap.add_argument("--informed", action="store_true")
    ap.add_argument("--safety", action="store_true")
    args = ap.parse_args(conditions(n, "scheduler")[cond])
    policy = FCFSReservationPolicy(margin=0.25, box=11.0)
    common.load_policy = lambda run_dir, cfg: policy.greedy_act
    os.makedirs(out, exist_ok=True)
    cfg = {"method": "fcfs", "args": {"seed": 0, "method": "fcfs"}, "env_id": "RELintersection-v0", "git_sha": eval_job._git_head()}
    vars(args).update(run=out, manifest=manifest, out=out, proto_plan="auto", method="fcfs", obs_noise_pos=0.0, obs_noise_vel=0.0,
                      z_latency=0, z_loss_p=0.0, master_sampled=False, reps=10, limit=0, force=True)
    eval_job.run_baseline(args, cfg, out, out)


def train_rows(n, path, reps=4):
    """Training scenarios with arrival draws of their own; no scenario of an evaluation split."""
    import zlib
    import pandas as pd
    t = pd.read_csv(os.path.join(R, f"eval_manifests/SC{n}RW/id_train.csv")).to_dict("records")
    pd.DataFrame([{**r, "rep": k, "env_seed": (zlib.crc32(r["scenario_id"].encode()) % 10_000_000) * 10 + k}
                  for r in t for k in range(reps)]).to_csv(path, index=False)


def typical():
    import pandas as pd
    for n in CARS:
        with tempfile.TemporaryDirectory() as d:
            train_rows(n, f"{d}/train.csv")
            if evaluate(n, "scheduler", 0, None, "none", f"{d}/train.csv", f"{d}/out"):
                sys.exit("evaluation failed")
            e = pd.read_csv(f"{d}/out/episodes.csv")
            print(json.dumps({"cars": n, "episodes": len(e), "success": round(e.success.mean(), 3),
                              "mean_steps_of_successes": round(e[e.success == 1].steps.mean(), 2)}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--missing", action="store_true")
    ap.add_argument("--typical", action="store_true")
    ap.add_argument("--first-model", type=int, help="folder of the first MAPS model with this many cars")
    ap.add_argument("--train-rows", nargs=2)
    ap.add_argument("--one-scheduler", nargs=4)
    a = ap.parse_args()
    if a.one_scheduler:
        n, cond, manifest, out = a.one_scheduler
        one_scheduler(int(n), cond, manifest, out)
    elif a.train_rows:
        train_rows(int(a.train_rows[0]), a.train_rows[1])
    elif a.first_model:
        print(next(t[3] for t in models() if t[:2] == (a.first_model, "q_both")))
    elif a.typical:
        typical()
    elif a.list:
        for t in models():
            if not os.path.exists(os.path.join(t[3], "model.pt")):
                print("missing", t[3], file=sys.stderr)
        print(len(tasks()))
    elif a.all:
        with ThreadPoolExecutor(a.workers) as ex:
            sys.exit(max(ex.map(lambda j: evaluate(*j), in_order())))
    elif a.missing:
        miss = [folder(n, m, s, c) for n, m, s, _, c in evaluations() if not os.path.exists(os.path.join(folder(n, m, s, c), "DONE"))]
        print("\n".join(miss))
        sys.exit(bool(miss))
    else:
        jobs = [(*t, c) for t in tasks()[a.task] for c in conditions(t[0], t[1])]
        with ThreadPoolExecutor(a.workers) as ex:
            sys.exit(max(ex.map(lambda j: evaluate(*j), jobs)))


if __name__ == "__main__":
    main()
