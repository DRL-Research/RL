"""Unattended pipeline 3 (night 2026-11-28 -> 29): MAPS-v2 screen, grid-edge baseline tuning,
final held-out comparison with z controls, then generalisation / d-sweep / robustness on SC.

  python scripts/nightly/pipeline3.py --ncores 8 --deadline 2026-11-29T10:30 [--dry-run]

Rules: docs/reports/2026-11-29/PIPELINE3_PREREG.md (written before any result); code below.
Resumable (run_job idempotency + DONE files + results/P3/decisions.json). After the deadline no
new job starts; running jobs finish and the reports are still written.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline2 as P2  # noqa: E402  (re-uses run_job / grids / rule_t helpers)

R = P2.R
PY = P2.PY
MAN = P2.MAN
OUT = os.path.join(R, "results", "P3")
P2_OUT = os.path.join(R, "results", "P2")
DEC = os.path.join(OUT, "decisions.json")
REP = os.path.join(R, "docs", "reports", "2026-11-29")
P2.OUT, P2.LOG = OUT, os.path.join(OUT, "pipeline.log")
log = P2.log
DEADLINE: dt.datetime | None = None

V2_BASE = (P2.MAPS_BASE.replace("--agent-lr 3e-4 ", "") + " " + P2.S1_CONFIGS["ppo_rs"]
           + " --separate-clip")
A_CONFIGS = {  # order = preference order for ties (simplest first)
    "lr1e-3_std0.2": "--agent-lr 1e-3 --master-log-std-init -1.6",
    "lr3e-3_std0.2": "--agent-lr 3e-3 --master-log-std-init -1.6",
    "lr1e-3_sched": "--agent-lr 1e-3 --master-std-schedule 1.0:0.05",
    "lr3e-3_sched": "--agent-lr 3e-3 --master-std-schedule 1.0:0.05",
    "diffz_lr1e-3_std0.2": "--agent-lr 1e-3 --master-log-std-init -1.6 --diff-z",
    "diffz_lr1e-3_sched": "--agent-lr 1e-3 --master-std-schedule 1.0:0.05 --diff-z",
}
A_SEEDS = [100, 101, 102, 103, 104]
EPISODES = 3600
F_SEEDS = [0, 1, 2, 3, 4]
ESC_SEEDS = [5, 6, 7, 8, 9]
# grid-edge extension: one more point beyond the edge the method was selected on
EDGE_EXT = {
    **{m: [(f"lr{0.003:g}_ent{e:g}", f"--method {m} --lr 0.003 --ent-coef {e:g}") for e in P2.ENT_GRID]
       for m in P2.PPO_BASELINES},
    "vdn": [(f"lr{0.003:g}_eps{k}", f"--method vdn --lr 0.003 --eps-decay-episodes {k}") for k in P2.EPS_GRID],
    "qmix": [(f"lr{3e-05:g}_eps{k}", f"--method qmix --lr 3e-05 --eps-decay-episodes {k}") for k in P2.EPS_GRID],
}
G_FOLDS = ["loto_f0", "loto_f1", "loto_f2", "loto_f3", "lobo_f0", "lobo_f1"]
G_METHODS = ["maps_v2", "qmix", "mappo"]
D_SWEEP = [1, 2, 8]
ROBUST = [("pos2", ["--obs-noise-pos", "2"]), ("pos4", ["--obs-noise-pos", "4"]), ("pos8", ["--obs-noise-pos", "8"]),
          ("vel0.5", ["--obs-noise-vel", "0.5"]), ("vel1", ["--obs-noise-vel", "1"]), ("vel2", ["--obs-noise-vel", "2"]),
          ("lat1", ["--z-latency", "1"]), ("lat3", ["--z-latency", "3"]), ("lat5", ["--z-latency", "5"]),
          ("loss0.1", ["--z-loss-p", "0.1"]), ("loss0.5", ["--z-loss-p", "0.5"]), ("loss0.9", ["--z-loss-p", "0.9"])]


def load_dec():
    return json.load(open(DEC)) if os.path.exists(DEC) else {}


def save_dec(d):
    json.dump(d, open(DEC, "w"), indent=2)


def past_deadline() -> bool:
    return DEADLINE is not None and dt.datetime.now() >= DEADLINE


def guarded(fn):
    def g(*a):
        if past_deadline():
            log(f"skip (deadline) {fn.__name__} {a[0] if a else ''}")
            return -9
        return fn(*a)
    g.__name__ = fn.__name__
    return g


def pmap(ncores, fn, jobs, dry):
    if dry:
        for j in jobs:
            print("  would run", fn.__name__, j[:2] if isinstance(j, tuple) else j)
        return []
    with cf.ThreadPoolExecutor(ncores) as ex:
        return list(ex.map(lambda j: guarded(fn)(*j), jobs))


def eval_probe(run_dir, manifest, ev_out, args):
    if os.path.exists(os.path.join(ev_out, "DONE")):
        return 0
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with open(ev_out + ".log", "w") as f:
        rc = subprocess.call([PY, os.path.join(R, "scripts/eval_job.py"), "--run", run_dir, "--manifest", manifest,
                              "--out", ev_out] + list(args), stdout=f, stderr=subprocess.STDOUT, env=env, cwd=R)
    if rc != 0:
        log(f"FAIL eval {os.path.relpath(ev_out, OUT)} rc={rc}")
    return rc


def sr(d):
    p = os.path.join(d, "eval.csv")
    return float(pd.read_csv(p)["success_rate"].iloc[0]) if os.path.exists(p) else None


# ---------------------------------------------------------------- phase A + A'
def a_job(name, seed):
    out = os.path.join(OUT, "A", name, f"seed_{seed}")
    rc = P2.run_job(out, seed, EPISODES, "tune", "val", f"{V2_BASE} {A_CONFIGS[name]} --diag-log")
    if rc != 0:
        return rc
    val = os.path.join(MAN, "eval_val.csv")
    rc |= eval_probe(out, val, os.path.join(out, "probe_val_zero"), ["--proto-plan", "zero"])
    rc |= eval_probe(out, val, os.path.join(out, "probe_val_random"), ["--proto-plan", "random", "--reps", "5"])
    return rc


def rule_a():
    """R-A: score = mean val SR over A_SEEDS (missing = 0). Among configs within 0.03 of the best,
    take the largest mean (trained - random-z) drop; then fewer seeds < 0.5; then list order."""
    rows = []
    for i, name in enumerate(A_CONFIGS):
        tr, rz, zz = [], [], []
        for s in A_SEEDS:
            d = os.path.join(OUT, "A", name, f"seed_{s}")
            tr.append(sr(os.path.join(d, "eval_val_trained")) or 0.0)
            rz.append(sr(os.path.join(d, "probe_val_random")) or 0.0)
            zz.append(sr(os.path.join(d, "probe_val_zero")) or 0.0)
        tr, rz, zz = map(np.array, (tr, rz, zz))
        rows.append({"config": name, "args": A_CONFIGS[name], "sr": float(tr.mean()), "per_seed": tr.tolist(),
                     "random_z": float(rz.mean()), "zero_z": float(zz.mean()),
                     "z_use": float((tr - rz).mean()), "n_below_0.5": int((tr < 0.5).sum()), "order": i})
    top = max(r["sr"] for r in rows)
    pool = sorted([r for r in rows if r["sr"] >= top - 0.03], key=lambda r: (-r["z_use"], r["n_below_0.5"], r["order"]))
    return {"winner": pool[0]["config"], "args": f"{V2_BASE} {pool[0]['args']}", "rows": rows}


def rule_t_ext(method):
    """R-T': R-T over last night's grid (results/P2/T) plus the edge extension (results/P3/Tx)."""
    rows = []
    grid = [(t, a, os.path.join(P2_OUT, "T", method, t)) for t, a in P2.t_grid(method)]
    grid += [(t, a, os.path.join(OUT, "Tx", method, t)) for t, a in EDGE_EXT.get(method, [])]
    for i, (tag, args, d) in enumerate(grid):
        srs, ctts = [], []
        for s in P2.T_SEEDS:
            e = os.path.join(d, f"seed_{s}", "eval_val_trained")
            v, c = P2.sr_of(e), P2.ctt_of(e)
            srs.append(0.0 if v is None else v)
            ctts.append(50.0 if c is None else c)
        rows.append({"tag": tag, "args": args, "sr": float(np.mean(srs)), "ctt": float(np.mean(ctts)), "order": i})
    top = max(r["sr"] for r in rows)
    pool = sorted([r for r in rows if r["sr"] >= top - 0.02], key=lambda r: (r["ctt"], r["order"]))
    return {"winner": pool[0]["tag"], "args": pool[0]["args"], "rows": rows}


def stage_a(a, dec):
    if "A" in dec and "Tx" in dec:
        log("A/A' decided earlier; skipping")
        return
    jobs_a = [("a", n, s) for s in A_SEEDS for n in A_CONFIGS]
    jobs_t = [("t", os.path.join(OUT, "Tx", m, tag, f"seed_{s}"), s, args)
              for m, ext in EDGE_EXT.items() for tag, args in ext for s in P2.T_SEEDS]
    log(f"A start: {len(jobs_a)} MAPS-v2 jobs + {len(jobs_t)} grid-edge baseline jobs")

    def run(kind, *x):
        if kind == "a":
            return a_job(*x)
        out, s, args = x
        return P2.run_job(out, s, EPISODES, "tune", "val", args)
    run.__name__ = "stageA"
    # baselines are shorter: put them between MAPS jobs so cores stay busy
    jobs = [j for pair in zip(jobs_a, jobs_t + [None] * len(jobs_a)) for j in pair if j]
    pmap(a.ncores, run, jobs, a.dry_run)
    if a.dry_run:
        return
    dec["A"] = rule_a()
    dec["Tx"] = {m: rule_t_ext(m) for m in EDGE_EXT}
    prev = json.load(open(os.path.join(P2_OUT, "decisions.json")))["T"]
    for m, d in dec["Tx"].items():
        d["changed"] = d["args"] != prev[m]["args"]
    save_dec(dec)
    log(f"A decision: {dec['A']['winner']}; Tx: " +
        ", ".join(f"{m}={d['winner']}{'*' if d['changed'] else ''}" for m, d in dec["Tx"].items()))


# ---------------------------------------------------------------- phase F2
def baseline_args(dec, m):
    if m in dec.get("Tx", {}):
        return dec["Tx"][m]["args"], dec["Tx"][m]["changed"]
    p2 = json.load(open(os.path.join(P2_OUT, "decisions.json")))["T"]
    return p2[m]["args"], False


def link_p2(m, seeds):
    """Reuse last night's final runs (same protocol, unchanged config) for baseline m."""
    for s in seeds:
        src, dst = os.path.join(P2_OUT, "F", m, f"seed_{s}"), os.path.join(OUT, "F2", m, f"seed_{s}")
        if os.path.exists(os.path.join(src, "JOB_DONE")) and not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.symlink(src, dst)


def f2_arms(dec):
    v2 = dec["A"]["args"] if "A" in dec else f"{V2_BASE} <A>"
    arms = {"maps_v2": v2, "maps_v2_zero_z": v2 + " --proto-plan zero", "maps_v2_random_z": v2 + " --proto-plan random"}
    for m in P2.PPO_BASELINES + P2.Q_BASELINES:
        args, changed = baseline_args(dec, m)
        arms[m] = (args, changed)
    return arms


def f2_jobs(dec, seeds):
    arms = f2_arms(dec)
    jobs = []
    for s in seeds:
        for arm, x in arms.items():
            if isinstance(x, tuple):
                args, changed = x
                if not changed:
                    continue
            else:
                args = x
            jobs.append((os.path.join(OUT, "F2", arm, f"seed_{s}"), s, EPISODES, "id", "id,all", args))
    return jobs, [m for m, x in arms.items() if isinstance(x, tuple) and not x[1]]


def make_swap(seeds):
    src = os.path.join(OUT, "F2", "maps_v2")
    out = []
    for i, s in enumerate(seeds):
        m = seeds[(i + 1) % len(seeds)]
        A, M = os.path.join(src, f"seed_{s}"), os.path.join(src, f"seed_{m}")
        if not (os.path.exists(os.path.join(A, "JOB_DONE")) and os.path.exists(os.path.join(M, "JOB_DONE"))):
            continue
        d = os.path.join(OUT, "F2_swap", f"seed_{s}")
        os.makedirs(d, exist_ok=True)
        shutil.copy(os.path.join(A, "config.json"), d)
        for fn, frm in (("trained_model_agent.pth", A), ("trained_model_master.pth", M), ("master_custom_params.pt", M)):
            if os.path.exists(os.path.join(frm, fn)) and not os.path.exists(os.path.join(d, fn)):
                os.symlink(os.path.join(frm, fn), os.path.join(d, fn))
        out.append((d, f"seed_{s} workers + seed_{m} master"))
    return out


def f2_probes(seeds, a):
    ev = os.path.join(MAN, "eval_id.csv")
    jobs = []
    for s in seeds:
        run = os.path.join(OUT, "F2", "maps_v2", f"seed_{s}")
        jobs += [(run, ev, os.path.join(run, "probe_id_zero"), ["--proto-plan", "zero"]),
                 (run, ev, os.path.join(run, "probe_id_random"), ["--proto-plan", "random", "--reps", "5"]),
                 (run, ev, os.path.join(run, "probe_id_msampled"), ["--master-sampled", "--reps", "5"])]
    if not a.dry_run:
        for d, _ in make_swap(seeds):
            jobs.append((d, ev, os.path.join(d, "eval_id_trained"), []))
    pmap(a.ncores, eval_probe, jobs, a.dry_run)


def per_seed(arm, ev="eval_id_trained"):
    d = os.path.join(OUT, "F2", arm)
    if not os.path.isdir(d):
        return []
    return [v for s in sorted(os.listdir(d)) if (v := sr(os.path.join(d, s, ev))) is not None]


def boot_diff_ci(a, b, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = rng.choice(a, (B, len(a))).mean(1) - rng.choice(b, (B, len(b))).mean(1)
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def stage_f2(a, dec):
    jobs, reused = f2_jobs(dec, F_SEEDS)
    if not a.dry_run:
        for m in reused:
            link_p2(m, F_SEEDS)
    log(f"F2 start: {len(jobs)} jobs; baselines reused from P2: {reused}")
    pmap(a.ncores, P2.run_job, jobs, a.dry_run)
    f2_probes(F_SEEDS, a)
    if a.dry_run:
        return
    # significance escalation (pre-registered): at most once, at most 10 jobs
    if "escalation" in dec:
        return
    v2 = per_seed("maps_v2")
    base = {m: per_seed(m) for m in P2.PPO_BASELINES + P2.Q_BASELINES}
    best = max(base, key=lambda m: np.mean(base[m]) if base[m] else -1)
    esc = []
    for other in (best, "maps_v2_zero_z"):
        o = base.get(other) or per_seed(other)
        if len(v2) >= 2 and len(o) >= 2:
            d, lo, hi = boot_diff_ci(v2, o)
            if lo < 0 < hi and abs(d) >= 0.10:
                esc.append({"vs": other, "delta": d, "ci": [lo, hi]})
    arms = ["maps_v2"] + [e["vs"] for e in esc] if esc else []
    dec["escalation"] = {"best_baseline": best, "triggered": esc, "arms": sorted(set(arms))}
    save_dec(dec)
    if not esc:
        log("F2 escalation: not triggered")
        return
    all_arms = f2_arms(dec)
    jobs = []
    for arm in sorted(set(arms)):
        x = all_arms[arm]
        args = x[0] if isinstance(x, tuple) else x
        for s in ESC_SEEDS:
            if isinstance(x, tuple) and not x[1] and os.path.exists(os.path.join(P2_OUT, "F", arm, f"seed_{s}", "JOB_DONE")):
                link_p2(arm, [s])
                continue
            jobs.append((os.path.join(OUT, "F2", arm, f"seed_{s}"), s, EPISODES, "id", "id,all", args))
    jobs = jobs[:10]
    log(f"F2 escalation triggered ({[e['vs'] for e in esc]}): {len(jobs)} jobs")
    pmap(a.ncores, P2.run_job, jobs, a.dry_run)


# ---------------------------------------------------------------- phase G
def stage_g(a, dec):
    v2 = dec.get("A", {}).get("args", f"{V2_BASE} <A>")
    margs = {"maps_v2": v2, "qmix": baseline_args(dec, "qmix")[0] if dec else "--method qmix",
             "mappo": baseline_args(dec, "mappo")[0] if dec else "--method mappo"}
    jobs = []
    # priority: loto folds (turn-class OOD) first, then d-sweep, then lobo
    for fold in [f for f in G_FOLDS if f.startswith("loto")]:
        for s in F_SEEDS:
            for m in G_METHODS:
                jobs.append((os.path.join(OUT, "G", fold, m, f"seed_{s}"), s, EPISODES, fold, fold, margs[m]))
    for dd in D_SWEEP:
        for s in F_SEEDS:
            jobs.append((os.path.join(OUT, "G", "dsweep", f"d{dd}", f"seed_{s}"), s, EPISODES, "id", "id",
                         f"{v2} --embedding-size {dd}"))
    for fold in [f for f in G_FOLDS if f.startswith("lobo")]:
        for s in F_SEEDS:
            for m in G_METHODS:
                jobs.append((os.path.join(OUT, "G", fold, m, f"seed_{s}"), s, EPISODES, fold, fold, margs[m]))
    # robustness: eval-only, cheap; run first so it is never cut by the deadline
    rob = []
    ev = os.path.join(MAN, "eval_id.csv")
    for s in F_SEEDS:
        run = os.path.join(OUT, "F2", "maps_v2", f"seed_{s}")
        for tag, args in ROBUST:
            rob.append((run, ev, os.path.join(run, f"robust_{tag}"), args + ["--reps", "5"]))
    log(f"G start: {len(rob)} robustness evals, {len(jobs)} training jobs")
    pmap(a.ncores, eval_probe, rob, a.dry_run)
    pmap(a.ncores, P2.run_job, jobs, a.dry_run)


# ---------------------------------------------------------------- phase R
def stage_r(a, dec):
    if a.dry_run:
        return
    os.makedirs(REP, exist_ok=True)
    for ev in ("eval_id_trained", "eval_all_trained"):
        subprocess.call([PY, os.path.join(R, "scripts/analysis/compare.py"), "--results", os.path.join(OUT, "F2"),
                         "--eval", ev, "--reference", "maps_v2", "--out", os.path.join(REP, f"F2_{ev}_stats.md")], cwd=R)
    subprocess.call([PY, os.path.join(R, "scripts/nightly/pipeline3_report.py")], cwd=R)
    log("R done")


def main():
    global DEADLINE
    p = argparse.ArgumentParser()
    p.add_argument("--ncores", type=int, default=8)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--deadline", default="")
    p.add_argument("--stages", default="A,F2,G,R")
    a = p.parse_args()
    if a.deadline:
        DEADLINE = dt.datetime.fromisoformat(a.deadline)
    os.makedirs(OUT, exist_ok=True)
    dec = load_dec()
    log(f"pipeline3 start stages={a.stages} dry={a.dry_run} deadline={a.deadline}")
    for st in a.stages.split(","):
        {"A": stage_a, "F2": stage_f2, "G": stage_g, "R": stage_r}[st](a, dec)
    if not a.dry_run:
        open(os.path.join(OUT, "PIPELINE_DONE"), "w").write(dt.datetime.now().isoformat() + "\n")
    log("pipeline3 finished")


if __name__ == "__main__":
    sys.exit(main())
