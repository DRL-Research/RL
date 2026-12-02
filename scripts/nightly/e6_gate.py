"""E6 gate: is announced turn intention usable information on the hidden-intention layouts?

Prereg: docs/reports/2026-12-02/e6/E6_PREREG.md (written before any E6 job ran).

Runs on spare cores next to a night pipeline (P10), so it keeps its own fixed-width pool and calls the
trainer / evaluator through name aliases (RUNJOB_ALIAS=1, see scripts/run_job.py) that the night's
`pgrep` slot count does not see. Same code, other file names.

  python scripts/nightly/e6_gate.py --width 2 --deadline 2026-12-03T07:30        # stage G then D
  python scripts/nightly/e6_gate.py --stages D                                     # decision only

Arms (P9 settings: own-frame Workers, tune_train -> eval_val, 3600 episodes, 5 seeds):
  vdn         own-state VDN (--own-obs egof)
  vdn_full    VDN whose Workers see the full global state (positions / speeds only)
  vdn_full_I  the same plus every car's announced turn (--intent)
Gates per layout (fixed before the run):
  G3  vdn_full_I - vdn       >= 0.15                                       (usable global information)
  G4  vdn                    <= 0.80                                       (headroom)
  G5  vdn_full_I - vdn_full  >= 0.05 and seed-bootstrap 95% CI low > 0      (the *intention* is usable)
Primary layout = first of CANDIDATES that passes all three; none passes -> stop rule (no MAPS screen).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline2 as P2  # noqa: E402
import pipeline5 as P5  # noqa: E402

R = P2.R
sys.path.insert(0, R)
from src.experiment.scenario_registry import layout_env_vars  # noqa: E402

OUT = os.path.join(R, "results", "E6")
DEC = os.path.join(OUT, "gate_decisions.json")
P2.OUT, P2.LOG = OUT, os.path.join(OUT, "pipeline.log")
P5.OUT = OUT
log = P2.log

EPISODES = 3600
SEEDS = [0, 1, 2, 3, 4]
CANDIDATES = ["SCI", "SCIS"]          # pre-registered priority order
G3_GAIN, G4_OWN_MAX, G5_GAIN = 0.15, 0.80, 0.05
EGOF = " --own-obs egof"
VDN = "--method vdn --lr 0.001 --eps-decay-episodes 450" + EGOF
VDN_FULL = "--method vdn_full --lr 0.001 --eps-decay-episodes 450" + EGOF
ARMS = {"vdn": VDN, "vdn_full": VDN_FULL, "vdn_full_I": VDN_FULL + " --intent"}
DEADLINE = None


def layout_env(layout):
    return {**layout_env_vars(layout), "RUNJOB_ALIAS": "1"}


def run(job):
    out, seed, layout, args = job
    if DEADLINE and dt.datetime.now() > DEADLINE:
        log(f"skip (deadline) {os.path.relpath(out, OUT)}")
        return -9
    P5.PILOT_LAYOUTS = {layout: layout_env(layout)}
    return P5.run_job(out, seed, EPISODES, "tune", "val", args, layout=layout)


def stage_g(a):
    # layout-major, then seed-major: each layout's gate completes as early as possible
    jobs = [(os.path.join(OUT, "G", L, arm, f"seed_{s}"), s, L, ARMS[arm])
            for L in CANDIDATES for s in SEEDS for arm in ARMS]
    log(f"G start: {len(jobs)} jobs, width {a.width}")
    if a.dry_run:
        for j in jobs:
            print("would run", os.path.relpath(j[0], OUT), j[3])
        return
    with cf.ThreadPoolExecutor(a.width) as ex:
        list(ex.map(run, jobs))
    log("G done")


def per_seed(L, arm):
    d = os.path.join(OUT, "G", L, arm)
    if not os.path.isdir(d):
        return []
    return [v for s in sorted(os.listdir(d)) if (v := P5.sr(os.path.join(d, s, "eval_val_trained"))) is not None]


def stage_d(a):
    dec = {"gates": {"G3": G3_GAIN, "G4": G4_OWN_MAX, "G5": G5_GAIN}, "layouts": {}}
    primary = None
    for L in CANDIDATES:
        v = {arm: per_seed(L, arm) for arm in ARMS}
        r = {f"{arm}_val": vals for arm, vals in v.items()}
        if all(len(x) >= 2 for x in v.values()):
            g3 = P5.boot_diff_ci(v["vdn_full_I"], v["vdn"])
            g5 = P5.boot_diff_ci(v["vdn_full_I"], v["vdn_full"])
            gf = P5.boot_diff_ci(v["vdn_full"], v["vdn"])
            own = sum(v["vdn"]) / len(v["vdn"])
            r.update(G3_gain=g3[0], G3_ci=g3[1:], G4_own=own, G5_gain=g5[0], G5_ci=g5[1:],
                     full_minus_own=gf[0], full_minus_own_ci=gf[1:],
                     G3=g3[0] >= G3_GAIN, G4=own <= G4_OWN_MAX, G5=bool(g5[0] >= G5_GAIN and g5[1] > 0),
                     n_seeds={arm: len(x) for arm, x in v.items()})
            r["pass"] = bool(r["G3"] and r["G4"] and r["G5"])
            if r["pass"] and primary is None:
                primary = L
        dec["layouts"][L] = r
    dec["primary"] = primary
    dec["stop_rule"] = primary is None
    os.makedirs(OUT, exist_ok=True)
    json.dump(dec, open(DEC, "w"), indent=2, default=float)
    log(f"D: primary={primary} " + json.dumps({L: {k: r.get(k) for k in ('G3_gain', 'G4_own', 'G5_gain', 'pass')}
                                               for L, r in dec['layouts'].items()}, default=float))


def main():
    global DEADLINE
    p = argparse.ArgumentParser()
    p.add_argument("--width", type=int, default=2)
    p.add_argument("--deadline", default="")
    p.add_argument("--stages", default="G,D")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    DEADLINE = dt.datetime.fromisoformat(a.deadline) if a.deadline else None
    os.makedirs(OUT, exist_ok=True)
    log(f"e6_gate start stages={a.stages} width={a.width} deadline={a.deadline} dry={a.dry_run}")
    st = a.stages.split(",")
    if "G" in st:
        stage_g(a)
    if "D" in st and not a.dry_run:
        stage_d(a)
    log("e6_gate finished")


if __name__ == "__main__":
    main()
