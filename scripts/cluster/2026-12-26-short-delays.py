"""Rounds DL (delays under one second) and RB12 (every finished baseline in the realistic conditions of RW12). Evaluation only.

  python scripts/cluster/2026-12-26-short-delays.py --test DL --workers W    (or RB12; skips finished evaluations)
  python scripts/cluster/2026-12-26-short-delays.py --missing DL
  python scripts/cluster/2026-12-26-short-delays.py --read DL                (refuses while evaluations are missing)

Plan: docs/reports/2026-12-26/2026-12-26-preregistration-short-delays.md. Trained models: MAPS_CLONES, as in round NP.
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
spec = importlib.util.spec_from_file_location("realistic", os.path.join(R, "scripts/cluster/2026-12-26-realistic.py"))
rw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rw)
FRAMES = (3, 6, 9, 12)          # simulation frames of 1/15 s: 0.2, 0.4, 0.6 and 0.8 s
DRAWS = 5                       # of the realistic conditions, as in RW12


def evaluations(rnd):
    """(cars, method, seed, run folder, condition, flags of eval_job.py)"""
    models = rw.load("2026-12-25-new-patterns").models()
    if rnd == "RB12":
        return [(n, m, s, run, f"mix_{d}", ["--world", "mix", "--world-draw", str(d)])
                for d in range(DRAWS) for n, m, s, run in models if n == 12 and m not in ("q_both", "qmix")]
    out = [(n, "scheduler", 0, None, f"act_{f}", ["--action-delay", str(f)]) for n in (8, 10, 12) for f in FRAMES]
    maps = [t for t in models if t[1] == "q_both"]
    out += [(n, "maps", s, run, "message_late", ["--z-latency", "1"]) for n, _, s, run in maps]
    return out + [(n, "maps", s, run, f"act_{f}", ["--action-delay", str(f)]) for f in (6, 12) for n, _, s, run in maps]


def folder(rnd, t):
    return os.path.join(R, "results/SS", rnd, str(t[0]), t[1], f"seed_{t[2]}", t[4])


def done(rnd, t):
    return os.path.exists(os.path.join(folder(rnd, t), "DONE"))


def evaluate(rnd, t):
    if done(rnd, t):
        return 0
    n, m, _, run, _, flags = t
    man, out = os.path.join(R, f"eval_manifests/SC{n}RW/eval_id.csv"), folder(rnd, t)
    env = {**os.environ, "MAPS_N_CTRL": str(n), "MAPS_N_SLOTS": str(n), "MAPS_POS_RANGE": "200", "MAPS_VEL_RANGE": "30",
           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    if m == "scheduler":
        cmd = [sys.executable, os.path.abspath(__file__), "--one-scheduler", flags[1], man, out]
    else:
        cmd = [sys.executable, os.path.join(R, "scripts/eval_job.py"), "--run", run, "--manifest", man, "--out", out, *flags]
    return subprocess.call(cmd, env=env, cwd=R, stdout=subprocess.DEVNULL)


def one_scheduler(frames, manifest, out):
    sys.path[:0] = [R, os.path.join(R, "scripts")]
    import eval_job
    import src.baseline.common as common
    from src.baseline.fcfs import FCFSReservationPolicy
    policy = FCFSReservationPolicy(margin=0.25, box=11.0)
    common.load_policy = lambda run_dir, cfg: policy.greedy_act
    os.makedirs(out, exist_ok=True)
    cfg = {"method": "fcfs", "args": {"seed": 0, "method": "fcfs"}, "env_id": "RELintersection-v0", "git_sha": eval_job._git_head()}
    args = argparse.Namespace(run=out, manifest=manifest, out=out, proto_plan="auto", method="fcfs", obs_noise_pos=0.0, obs_noise_vel=0.0,
                              z_latency=0, z_loss_p=0.0, master_sampled=False, reps=10, limit=0, force=True, action_delay=int(frames))
    eval_job.run_baseline(args, cfg, out, out)


def read(rnd):
    ev = evaluations(rnd)
    left = [t for t in ev if not done(rnd, t)]
    if left:
        sys.exit(f"{len(left)} of {len(ev)} evaluations are missing; nothing is read")
    table = lambda t: pd.read_csv(os.path.join(folder(rnd, t), "episodes.csv"))  # noqa: E731
    root = os.path.join(R, "results/SS", rnd)
    if rnd == "RB12":
        rows = [dict(method=t[1], seed=t[2], success=table(t).success.mean(), collision=table(t).collision.mean()) for t in ev]
        d = pd.DataFrame(rows).groupby(["method", "seed"]).mean().groupby("method").agg(["mean", "std", "count"])
        lines = ["# RB12: baselines trained in ideal conditions, tested in realistic ones (12 cars, described only)", "",
                 "| method | seeds | success % | sd | collision % |", "|---|---:|---:|---:|---:|"]
        lines += [f"| {m} | {int(r[('success', 'count')])} | {100 * r[('success', 'mean')]:.1f} | {100 * r[('success', 'std')]:.1f} | "
                  f"{100 * r[('collision', 'mean')]:.1f} |" for m, r in d.iterrows()]
        out = {m: 100 * r[("success", "mean")] for m, r in d.iterrows()}
    else:
        rng = np.random.default_rng(0)
        cond = lambda n, m, c: [t for t in ev if (t[0], t[1], t[4]) == (n, m, c)]  # noqa: E731

        def compare(n, maps_cond, f):
            ts = {"maps": cond(n, "maps", maps_cond), "scheduler": cond(n, "scheduler", f"act_{f}")}
            rw.scores = lambda m, c: np.array([table(t).success.to_numpy() for t in ts[m]], float)
            rw.templates = lambda c: pd.factorize(table(ts["scheduler"][0]).scenario_id.astype(str).str.split(":").str[1])[0]
            return {**rw.compare(f"{n} cars, {f / 15:.1f} s, " + ("message one step old" if maps_cond == "message_late" else "MAPS waits too"),
                                 "maps", "scheduler", rng)}
        prim = [compare(n, "message_late", f) for n in (10, 12) for f in FRAMES]
        for r, hb, ht in zip(prim, rw.holm([r["p_boot"] for r in prim]), rw.holm([r["p_t"] for r in prim])):
            r.update(h_boot=hb, h_t=ht, significant=bool(hb < rw.ALPHA and ht < rw.ALPHA))
        rest = [compare(8, "message_late", f) for f in FRAMES] + [compare(n, f"act_{f}", f) for n in (8, 10, 12) for f in (6, 12)]
        out = {"primary": prim, "described": rest}
        lines = ["# DL: delays under one second", "", f"## Tested (one-sided, alpha {rw.ALPHA}, Holm over {len(prim)})", "", *rw.table(prim, True), "",
                 "## Described, no tests", "", *rw.table(rest, False)]
    json.dump(out, open(os.path.join(root, f"{rnd}.json"), "w"), indent=1)
    open(os.path.join(root, f"{rnd}.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for x in ("test", "missing", "read"):
        ap.add_argument("--" + x, choices=("DL", "RB12"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--one-scheduler", nargs=3)
    a = ap.parse_args()
    if a.one_scheduler:
        one_scheduler(*a.one_scheduler)
    elif a.test:
        absent = [t[3] for t in evaluations(a.test) if t[3] and not os.path.exists(os.path.join(t[3], "model.pt"))]
        if absent:
            sys.exit(f"{len(absent)} models are missing, e.g. {absent[0]}")
        with ThreadPoolExecutor(a.workers) as ex:
            sys.exit(max(ex.map(lambda t: evaluate(a.test, t), evaluations(a.test)), default=0))
    elif a.missing:
        ev = evaluations(a.missing)
        print(sum(not done(a.missing, t) for t in ev), "of", len(ev), "missing")
    elif a.read:
        read(a.read)
