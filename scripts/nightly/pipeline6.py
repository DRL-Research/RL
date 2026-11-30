"""Unattended pipeline 6 (night 2026-11-30 -> 12-01): hidden-traffic layouts SCH / SC4H.

  python scripts/nightly/pipeline6.py --ncores 8 --deadline 2026-12-01T07:50

Rules: docs/reports/2026-12-01/PIPELINE6_PREREG.md. Results: results/P6.

SCH = SC's 72 configs and splits plus one hidden background-traffic value h per episode
(scenario_registry.HIDDEN_BG). Controlled cars observe only their own state, so h is in
the global state only: the Master (and full-observation baselines) can see it, own-state
Workers / actors cannot. SC4H = the same on SC4 (4 controlled + 2 background).
No method is re-tuned: every arm uses the hyper-parameters selected on SC (P2 / P3 / P5).

  H    SCH  : ARMS x seeds 0-4, id_train -> eval_id + eval_all; z probes on the MAPS arms.
  H4   SC4H : the same arms and probes.
  E    escalation (standing permission, once, <= 20 jobs) on SCH, see stage_e.
  G    SCH loto_f0..3 x seeds 0-4 for maps_q3, vdn, qmix, vdn_full (fills the remaining night).
  R    compare.py per layout (reference maps_q3) + pipeline6_report.py.
A job only starts while fewer than --ncores training/eval processes run, never after --deadline.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline2 as P2  # noqa: E402
import pipeline5 as P5  # noqa: E402

R = P2.R
PY = P2.PY
OUT = os.path.join(R, "results", "P6")
DEC = os.path.join(OUT, "decisions.json")
REP = os.path.join(R, "docs", "reports", "2026-12-01")
P2.OUT, P2.LOG = OUT, os.path.join(OUT, "pipeline.log")
log = P2.log
EPISODES = 3600
F_SEEDS = [0, 1, 2, 3, 4]
ESC_SEEDS = [5, 6, 7, 8, 9]
G_FOLDS = ["loto_f0", "loto_f1", "loto_f2", "loto_f3"]
LAYOUT_ENV = {"SCH": {"MAPS_N_CTRL": "3", "MAPS_N_SLOTS": "5"}, "SC4H": {"MAPS_N_CTRL": "4", "MAPS_N_SLOTS": "6"}}

# MAPS-Q v3 = P5 C1 winner (config A); mixz = P5 runner-up AB_qmix_mixz (tied on val).
Q3 = P5.W_VDN + P5.A_VDN
Q3_MIXZ = P5.W_QMIX + P5.A_QMIX + " --per-agent-z --mixer-z"
ARMS = {
    # own-state execution (decentralised)
    "vdn": "--method vdn --lr 0.001 --eps-decay-episodes 450",
    "qmix": "--method qmix --lr 0.0001 --eps-decay-episodes 900",
    "mappo": "--method mappo --lr 0.001 --ent-coef 0.01",
    "ippo": "--method ippo --lr 0.001 --ent-coef 0.05",
    # full global state at execution (uncompressed / centralised)
    "vdn_full": "--method vdn_full --lr 0.001 --eps-decay-episodes 450",
    "qmix_full": "--method qmix_full --lr 0.0001 --eps-decay-episodes 900",
    "uncompressed": "--method uncompressed --lr 0.001 --ent-coef 0.01",
    "central_ppo": "--method central_ppo --lr 0.003 --ent-coef 0.01",
    # MAPS-Q v3 and its controls
    "maps_q3": Q3,
    "maps_q3_mixz": Q3_MIXZ,
    "maps_q3_zero_z": Q3 + " --z-override zero",          # no channel (trained and run with z = 0)
    "maps_q3_blind": Q3 + " --hide-background",           # Master cannot see the background cars (h)
}
PROBE_ARMS = ["maps_q3", "maps_q3_mixz", "maps_q3_blind"]
G_ARMS = ["maps_q3", "vdn", "qmix", "vdn_full"]
ESC_ARMS_MAX = 20


def man(layout, name):
    return os.path.join(R, "eval_manifests", layout, name)


def run_job(out, seed, episodes, train_split, evals, extra, layout):
    P5.PILOT_LAYOUTS = LAYOUT_ENV            # P5.run_job takes the car-count env vars from here
    P5.OUT = OUT
    return P5.run_job(out, seed, episodes, train_split, evals, extra, layout=layout)


def eval_probe(run_dir, manifest, ev_out, args, layout):
    P5.PILOT_LAYOUTS = LAYOUT_ENV
    P5.OUT = OUT
    return P5.eval_probe(run_dir, manifest, ev_out, args, layout=layout)


def gated(fn, *a):
    P5.DEADLINE, P5.NCORES = DEADLINE, NCORES
    return P5.gated(fn, *a)


def pmap(fn, jobs, dry):
    if dry:
        for j in jobs:
            print("  would run", fn.__name__, os.path.relpath(j[0], OUT), j[-2] if fn is run_job else "")
        return []
    import concurrent.futures as cf
    with cf.ThreadPoolExecutor(NCORES) as ex:
        return list(ex.map(lambda j: gated(fn, *j), jobs))


def load_dec():
    return json.load(open(DEC)) if os.path.exists(DEC) else {}


def save_dec(d):
    os.makedirs(OUT, exist_ok=True)
    json.dump(d, open(DEC, "w"), indent=2)


def sr(d):
    return P5.sr(d)


def per_seed(layout, arm, ev="eval_id_trained"):
    d = os.path.join(OUT, layout, arm)
    if not os.path.isdir(d):
        return []
    return [v for s in sorted(os.listdir(d)) if (v := sr(os.path.join(d, s, ev))) is not None]


def main_jobs(layout, seeds, arms):
    return [(os.path.join(OUT, layout, arm, f"seed_{s}"), s, EPISODES, "id", "id,all", ARMS[arm], layout)
            for s in seeds for arm in arms]          # seed-major: every arm gets seeds early


def probe_jobs(layout, seeds):
    ev = man(layout, "eval_id.csv")
    out = []
    for arm in PROBE_ARMS:
        for s in seeds:
            run = os.path.join(OUT, layout, arm, f"seed_{s}")
            out += [(run, ev, os.path.join(run, "probe_id_zero"), ["--proto-plan", "zero"], layout),
                    (run, ev, os.path.join(run, "probe_id_random"), ["--proto-plan", "random", "--reps", "3"], layout)]   # rep r = hidden value r
    return out


def stage_main(a, dec):
    """H and H4 in one queue (SCH first) so the cores stay busy; probes after each layout's jobs."""
    jobs = []
    st = a.stages.split(",")
    layouts = [L for L, name in (("SCH", "H"), ("SC4H", "H4")) if name in st]
    for L in layouts:
        jobs += main_jobs(L, F_SEEDS, list(ARMS))
    log(f"main start: {len(jobs)} jobs on {layouts}")
    pmap(run_job, jobs, a.dry_run)
    pj = []
    for L in layouts:
        pj += probe_jobs(L, F_SEEDS)
    log(f"probes start: {len(pj)} evals")
    pmap(eval_probe, pj, a.dry_run)


def boot_diff_ci(a, b, B=10000, seed=0):
    return P5.boot_diff_ci(a, b, B, seed)


def stage_e(a, dec):
    """Escalation on SCH (pre-registered): for each of maps_q3 vs {vdn, qmix, maps_q3_zero_z,
    maps_q3_blind}, if the seed-bootstrap 95% CI of the eval_id difference crosses 0 and
    |delta| >= 0.05, add seeds 5-9 for maps_q3 and that arm. At most 20 jobs, once."""
    if a.dry_run or "escalation" in dec:
        return
    q = per_seed("SCH", "maps_q3")
    esc = []
    for other in ("vdn", "qmix", "maps_q3_zero_z", "maps_q3_blind"):
        o = per_seed("SCH", other)
        if len(q) >= 2 and len(o) >= 2:
            d, lo, hi = boot_diff_ci(q, o)
            if lo < 0 < hi and abs(d) >= 0.05:
                esc.append({"vs": other, "delta": d, "ci": [lo, hi]})
    dec["escalation"] = {"triggered": esc}
    save_dec(dec)
    if not esc:
        log("escalation: not triggered")
        return
    arms = ["maps_q3"] + [e["vs"] for e in esc]
    jobs = main_jobs("SCH", ESC_SEEDS, arms)[:ESC_ARMS_MAX]
    log(f"escalation triggered ({[e['vs'] for e in esc]}): {len(jobs)} jobs")
    pmap(run_job, jobs, a.dry_run)
    if "maps_q3" in arms:
        pmap(eval_probe, [j for j in probe_jobs("SCH", ESC_SEEDS) if "/maps_q3/" in j[0]], a.dry_run)


def stage_g(a, dec):
    jobs = [(os.path.join(OUT, "G", fold, arm, f"seed_{s}"), s, EPISODES, fold, fold, ARMS[arm], "SCH")
            for s in F_SEEDS for fold in G_FOLDS for arm in G_ARMS]
    log(f"G start: {len(jobs)} jobs")
    pmap(run_job, jobs, a.dry_run)


def stage_r(a, dec):
    if a.dry_run:
        return
    os.makedirs(REP, exist_ok=True)
    cmp = os.path.join(R, "scripts/analysis/compare.py")
    for L in LAYOUT_ENV:
        d = os.path.join(OUT, L)
        if not os.path.isdir(d):
            continue
        for ev in ("eval_id_trained", "eval_all_trained"):
            subprocess.call([PY, cmp, "--results", d, "--eval", ev, "--reference", "maps_q3",
                             "--out", os.path.join(REP, f"{L}_{ev}_stats.md")], cwd=R,
                            env={**os.environ, **LAYOUT_ENV[L]})
    subprocess.call([PY, os.path.join(R, "scripts/nightly/pipeline6_report.py")], cwd=R)
    log("R done")


DEADLINE = None
NCORES = 8


def main():
    global DEADLINE, NCORES
    p = argparse.ArgumentParser()
    p.add_argument("--ncores", type=int, default=8)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--deadline", default="")
    p.add_argument("--stages", default="H,H4,E,G,R")
    a = p.parse_args()
    NCORES = a.ncores
    if a.deadline:
        DEADLINE = dt.datetime.fromisoformat(a.deadline)
    os.makedirs(OUT, exist_ok=True)
    dec = load_dec()
    log(f"pipeline6 start stages={a.stages} dry={a.dry_run} deadline={a.deadline}")
    st = a.stages.split(",")
    steps = []
    if "H" in st or "H4" in st:
        steps.append(("main", stage_main))
    for name, fn in (("E", stage_e), ("G", stage_g)):
        if name in st:
            steps.append((name, fn))
    for name, fn in steps:
        try:
            fn(a, dec)
        except Exception as e:  # keep the night going
            log(f"stage {name} crashed: {e!r}")
    if "R" in st:
        stage_r(a, dec)
    if not a.dry_run:
        open(os.path.join(OUT, "PIPELINE_DONE"), "w").write(dt.datetime.now().isoformat() + "\n")
    log("pipeline6 finished")


if __name__ == "__main__":
    sys.exit(main())
