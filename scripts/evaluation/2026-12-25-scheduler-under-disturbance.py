"""Round SD: the hand-built scheduler driving every car itself, under the disturbances MAPS was tested with (no training).

  python scripts/evaluation/2026-12-25-scheduler-under-disturbance.py --run [--workers 4] [--cars 8,10,12]
  python scripts/evaluation/2026-12-25-scheduler-under-disturbance.py --read

Plan: docs/reports/2026-12-25/2026-12-25-preregistration-scheduler-new-patterns.md
Noise acts on the state the scheduler reads, as for the Master. A late command is the one computed k steps earlier (the first
one until k exist); a lost command leaves the car on its last delivered one; the first command always arrives. These are the
rules MAPS's messages follow in src/baseline/qmix.py (_z_channel): there too a loss hits all cars at once (one broadcast),
as it does here. Noise and loss are random, so they are repeated with 10 independent draws.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
OUT = os.path.join(R, "results/SS/SD")
# condition: (eval_job noise pos, vel), latency, loss, extra environment, draws
COND = {"none": ((0, 0), 0, 0, {}, 1), "noise2": ((2, 1), 0, 0, {}, 10), "noise5": ((5, 2), 0, 0, {}, 10),
        "jit60": ((0, 0), 0, 0, {"MAPS_JITTER_LO": "-60"}, 1), "dyn50": ((0, 0), 0, 0, {"MAPS_DYN_SPREAD": "0.5"}, 1),
        "lat1": ((0, 0), 1, 0, {}, 1), "lat2": ((0, 0), 2, 0, {}, 1),
        "loss25": ((0, 0), 0, .25, {}, 10), "loss50": ((0, 0), 0, .5, {}, 10)}
MAPS = {8: "C9", 10: "C7", 12: "C8"}   # rounds that hold MAPS's final models
TESTED = ("noise2", "noise5", "lat1", "lat2", "loss25", "loss50")


class Channel:
    """The scheduler behind a channel that delays or drops its commands."""

    def __init__(self, policy, latency, loss, draw):
        self.p, self.k, self.loss, self.draw, self.episode = policy, latency, loss, draw, 0

    def episode_reset(self):
        self.p.episode_reset()
        self.sent, self.last = [], None
        self.rng = np.random.default_rng((self.draw, self.episode))
        np.random.seed(1_000_003 * self.draw + self.episode)   # independent sensor noise per draw
        self.episode += 1

    def greedy_act(self, gs, ctrl, active):
        self.sent.append(list(self.p.greedy_act(gs, ctrl, active)))
        cmd = self.sent[max(0, len(self.sent) - 1 - self.k)]
        if self.last is None or not self.loss or self.rng.random() >= self.loss:
            self.last = cmd
        return self.last


def one(n, cond, draw):
    """Runs inside a process whose environment variables fit n cars."""
    sys.path[:0] = [R, os.path.join(R, "scripts"), os.path.join(R, "scripts/evaluation")]
    import eval_job
    import src.baseline.common as common
    from src.baseline.fcfs import FCFSReservationPolicy
    noise, lat, loss, _, _ = COND[cond]
    out = os.path.join(OUT, str(n), f"{cond}_{draw}")
    os.makedirs(out, exist_ok=True)
    ch = Channel(FCFSReservationPolicy(margin=0.25, box=11.0), lat, loss, draw)   # the settings that make MAPS's labels
    common.load_policy = lambda run_dir, cfg: ch.greedy_act
    cfg = {"method": "fcfs", "args": {"seed": draw, "method": "fcfs"}, "env_id": "RELintersection-v0", "git_sha": eval_job._git_head()}
    args = argparse.Namespace(run=out, manifest=os.path.join(R, f"eval_manifests/SC{n}RW/eval_id.csv"), out=out, proto_plan="auto",
                              method="fcfs", obs_noise_pos=float(noise[0]), obs_noise_vel=float(noise[1]), z_latency=0, z_loss_p=0.0,
                              master_sampled=False, reps=10, limit=0, force=True)
    eval_job.run_baseline(args, cfg, out, out)


def run(cars, workers):
    todo = [(n, c, d) for n in cars for c in COND for d in range(COND[c][4])
            if not os.path.exists(os.path.join(OUT, str(n), f"{c}_{d}", "DONE"))]

    def go(t):
        n, c, d = t
        env = {**os.environ, "MAPS_N_CTRL": str(n), "MAPS_N_SLOTS": str(n), "MAPS_POS_RANGE": "200", "MAPS_VEL_RANGE": "30",
               "OMP_NUM_THREADS": "1", **COND[c][3]}
        return subprocess.call([sys.executable, __file__, "--one", f"{n},{c},{d}"], env=env, stdout=subprocess.DEVNULL)
    with ThreadPoolExecutor(workers) as ex:
        sys.exit(max(ex.map(go, todo), default=0))


def maps(n, cond):
    """MAPS's success per training seed under the same condition."""
    er = json.load(open(os.path.join(R, "results/SS/ER/ER.json")))
    if f"{n}/q_both/{cond}" in er:
        return np.array(er[f"{n}/q_both/{cond}"])
    k = "id" if cond == "none" else cond
    fs = sorted(glob.glob(os.path.join(R, f"results/SS/{MAPS[n]}/q_both/seed_*/sr.json")))
    return np.array([json.load(open(f))[k] for f in fs])


def read():
    import pandas as pd
    lines = ["# SD: the hand-built scheduler under disturbances, against MAPS (final models)", "",
             "Success %. Difference in points, 95% seed-bootstrap interval; one-sided p, Holm over the six tested rows per car count.", "",
             "| cars | condition | scheduler | MAPS (seeds) | MAPS - scheduler | p Holm | significant? |", "|---|---|---:|---:|---|---:|---|"]
    res = {}
    for n in MAPS:
        rows = {}
        for c in COND:
            s = np.mean([float(pd.read_csv(os.path.join(OUT, str(n), f"{c}_{d}", "eval.csv")).success_rate[0]) for d in range(COND[c][4])])
            v = maps(n, c)
            b = np.random.default_rng(0).choice(v, (100000, len(v))).mean(1) - s
            rows[c] = dict(scheduler=float(s), maps=float(v.mean()), n=len(v), lo=float(np.quantile(b, .025)), hi=float(np.quantile(b, .975)),
                           p=float((b <= 0).mean()))
        done = 0.0
        for i, c in enumerate(sorted(TESTED, key=lambda c: rows[c]["p"])):
            done = max(done, min(1.0, rows[c]["p"] * (len(TESTED) - i)))
            rows[c]["p_holm"] = done
        for c, r in rows.items():
            h = r.get("p_holm")
            lines.append(f"| {n} | {c} | {100 * r['scheduler']:.1f} | {100 * r['maps']:.1f} ({r['n']}) | {100 * (r['maps'] - r['scheduler']):+.1f} "
                         f"[{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}] | " + (f"{h:.4f} | {'yes' if h < .025 else 'no'} |" if h is not None else "- | descriptive |"))
        res[n] = rows
    json.dump(res, open(os.path.join(OUT, "SD.json"), "w"), indent=1)
    open(os.path.join(OUT, "SD.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--one")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--read", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cars", default="8,10,12")
    a = ap.parse_args()
    if a.one:
        n, c, d = a.one.split(",")
        one(int(n), c, int(d))
    elif a.run:
        run([int(x) for x in a.cars.split(",")], a.workers)
    else:
        read()
