"""Unattended pipeline 4 (extension, night 2026-11-28 -> 29): try to surpass the baselines on SC.

  python scripts/nightly/pipeline4.py --ncores 8 --deadline 2026-11-29T08:05 [--wait-for P3_DONE --start-by HH:MM]

Runs from the `maps-q` worktree (RL-mq). Baseline / MAPS-v2 final runs are re-used read-only (symlinks)
from the `stab-baselines` worktree (RL-sb/results/P3/F2), which ran the same baseline code.

Phases (rules: docs/reports/2026-11-29/PIPELINE4_PREREG.md):
  B1  screen on val (seeds 100-104, 3600 ep, tune_train -> eval_val, + zero/random-z probes):
      MAPS-Q (Workers = Q-learners on [o_i, z], VDN or QMIX mixer, Master trained end-to-end by
      the TD loss) around the tuned VDN / QMIX hyper-parameters; plus MAPS-v2 (PPO) with
      grad-clip 10 (the 2-seed probe that reached 0.69 val).
  F3  final (seeds 0-4, id_train -> eval_id + eval_all): B1 winner + architecture-matched no-channel
      control (z = 0) + uncompressed control (<mixer>_full) ; escalation to seeds 5-9 if inconclusive.
  G3  generalisation for the winner: loto_f0..3 (5 seeds), compared with P3's qmix / mappo / maps_v2.
  R   compare.py + REPORT.md.
A job only starts while fewer than --ncores training/eval processes are running on the machine
(gate), and never after --deadline.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline2 as P2  # noqa: E402

R = P2.R                                   # RL-mq
SB = "/Users/gil/PycharmProjects/RL-sb"    # read-only source of P2/P3 results
PY, MAN = P2.PY, P2.MAN
OUT = os.path.join(R, "results", "P4")
DEC = os.path.join(OUT, "decisions.json")
REP = os.path.join(R, "docs", "reports", "2026-11-29")
P2.OUT, P2.LOG = OUT, os.path.join(OUT, "pipeline.log")
log = P2.log
EPISODES = 3600
B_SEEDS = [100, 101, 102, 103, 104]
F_SEEDS = [0, 1, 2, 3, 4]
ESC_SEEDS = [5, 6, 7, 8, 9]
G_FOLDS = ["loto_f0", "loto_f1", "loto_f2", "loto_f3"]
DEADLINE: dt.datetime | None = None
NCORES = 8
BASELINES = ["central_ppo", "mappo", "ippo", "uncompressed", "qmix", "vdn"]


def load_dec():
    return json.load(open(DEC)) if os.path.exists(DEC) else {}


def save_dec(d):
    json.dump(d, open(DEC, "w"), indent=2)


def sb_decisions():
    p3 = json.load(open(os.path.join(SB, "results/P3/decisions.json"))) if os.path.exists(os.path.join(SB, "results/P3/decisions.json")) else {}
    p2 = json.load(open(os.path.join(SB, "results/P2/decisions.json")))
    return p2, p3


def baseline_args(m):
    p2, p3 = sb_decisions()
    if m in p3.get("Tx", {}):
        return p3["Tx"][m]["args"]
    return p2["T"][m]["args"]


def lr_of(args):
    return float(re.search(r"--lr (\S+)", args).group(1))


def with_lr(args, lr):
    return re.sub(r"--lr \S+", f"--lr {lr:g}", args)


def b1_configs():
    cfg = {}
    for mixer in ("vdn", "qmix"):
        base = baseline_args(mixer).replace(f"--method {mixer}", f"--method maps_q --mixer {mixer}")
        lr = lr_of(base)
        cfg[f"mapsq_{mixer}"] = base
        cfg[f"mapsq_{mixer}_lrx0.5"] = with_lr(base, lr * 0.5)
        cfg[f"mapsq_{mixer}_lrx2"] = with_lr(base, lr * 2)
        cfg[f"mapsq_{mixer}_znoise0.1"] = base + " --z-noise 0.1"
    _, p3 = sb_decisions()
    if "A" in p3:
        a = p3["A"]["args"]
        a = re.sub(r"--max-grad-norm \S+", "", a) + " --max-grad-norm 10"
        cfg["mapsv2_clip10"] = a
    return cfg


# ---------------------------------------------------------------- gating / running
def busy() -> int:
    out = subprocess.run(["pgrep", "-f", "train_single_master.py|train_baseline.py|eval_job.py"],
                         capture_output=True, text=True).stdout.split()
    return len(out)


def past_deadline():
    return DEADLINE is not None and dt.datetime.now() >= DEADLINE


_gate_lock = None


def gated(fn, *a):
    import threading
    global _gate_lock
    if _gate_lock is None:
        _gate_lock = threading.Lock()
    while True:
        if past_deadline():
            log(f"skip (deadline) {fn.__name__} {a[0] if a else ''}")
            return -9
        with _gate_lock:
            if busy() < NCORES:
                # launch inside the lock + short pause so the new process is visible to the next check
                res = cf.ThreadPoolExecutor(1).submit(fn, *a)
                time.sleep(3)
                break
        time.sleep(20)
    return res.result()


def pmap(fn, jobs, dry):
    if dry:
        for j in jobs:
            print("  would run", fn.__name__, j[:2] if isinstance(j, tuple) else j)
        return []
    with cf.ThreadPoolExecutor(NCORES) as ex:
        return list(ex.map(lambda j: gated(fn, *j), jobs))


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


# ---------------------------------------------------------------- B1
def b1_job(name, args, seed):
    out = os.path.join(OUT, "B1", name, f"seed_{seed}")
    extra = args + (" --diag-log" if "--method" not in args else "")
    rc = P2.run_job(out, seed, EPISODES, "tune", "val", extra)
    if rc != 0:
        return rc
    val = os.path.join(MAN, "eval_val.csv")
    rc |= eval_probe(out, val, os.path.join(out, "probe_val_zero"), ["--proto-plan", "zero"])
    rc |= eval_probe(out, val, os.path.join(out, "probe_val_random"), ["--proto-plan", "random", "--reps", "5"])
    return rc


def rule_b(cfg):
    """R-B: highest mean val SR over B_SEEDS (missing = 0); within 0.03 of the best, largest mean
    (SR - random-z SR); then fewer seeds < 0.5; then config order."""
    rows = []
    for i, (name, args) in enumerate(cfg.items()):
        tr, rz, zz = [], [], []
        for s in B_SEEDS:
            d = os.path.join(OUT, "B1", name, f"seed_{s}")
            tr.append(sr(os.path.join(d, "eval_val_trained")) or 0.0)
            rz.append(sr(os.path.join(d, "probe_val_random")) or 0.0)
            zz.append(sr(os.path.join(d, "probe_val_zero")) or 0.0)
        tr, rz, zz = map(np.array, (tr, rz, zz))
        rows.append({"config": name, "args": args, "sr": float(tr.mean()), "per_seed": tr.tolist(),
                     "random_z": float(rz.mean()), "zero_z": float(zz.mean()), "z_use": float((tr - rz).mean()),
                     "n_below_0.5": int((tr < 0.5).sum()), "order": i})
    top = max(r["sr"] for r in rows)
    pool = sorted([r for r in rows if r["sr"] >= top - 0.03], key=lambda r: (-r["z_use"], r["n_below_0.5"], r["order"]))
    return {"winner": pool[0]["config"], "args": pool[0]["args"], "rows": rows}


def stage_b1(a, dec):
    if "B1" in dec:
        log("B1 decided earlier; skipping")
        return
    cfg = b1_configs()
    dec["B1_configs"] = cfg
    jobs = [(n, args, s) for s in B_SEEDS for n, args in cfg.items()]
    log(f"B1 start: {len(cfg)} configs x {len(B_SEEDS)} seeds = {len(jobs)} jobs")
    pmap(b1_job, jobs, a.dry_run)
    if a.dry_run:
        return
    dec["B1"] = rule_b(cfg)
    save_dec(dec)
    log(f"B1 decision: {dec['B1']['winner']} ({dec['B1']['args']})")


# ---------------------------------------------------------------- F3
def link_sb(arm_src, arm_dst, seeds, src_root="results/P3/F2"):
    for s in seeds:
        src = os.path.join(SB, src_root, arm_src, f"seed_{s}")
        dst = os.path.join(OUT, "F3", arm_dst, f"seed_{s}")
        if os.path.exists(os.path.join(os.path.realpath(src), "JOB_DONE")) and not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.symlink(os.path.realpath(src), dst)


def f3_arms(dec):
    w = dec.get("B1", {}).get("args", "--method maps_q --mixer vdn <B1>")
    arms = {"maps_q": w}
    if "--method maps_q" in w:
        mixer = re.search(r"--mixer (\S+)", w).group(1)
        arms["maps_q_zero_z"] = w + " --z-override zero"
        arms[f"{mixer}_full"] = w.replace("--method maps_q", f"--method {mixer}_full").replace(f"--mixer {mixer}", "")
        arms[f"{mixer}_full"] = re.sub(r"--z-noise \S+", "", arms[f"{mixer}_full"])
    else:  # PPO MAPS-v2 variant won
        arms["maps_q_zero_z"] = w + " --proto-plan zero"
    return arms


def per_seed(arm, ev="eval_id_trained"):
    d = os.path.join(OUT, "F3", arm)
    if not os.path.isdir(d):
        return []
    return [v for s in sorted(os.listdir(d)) if (v := sr(os.path.join(d, s, ev))) is not None]


def boot_diff_ci(a, b, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = rng.choice(a, (B, len(a))).mean(1) - rng.choice(b, (B, len(b))).mean(1)
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def stage_f3(a, dec):
    arms = f3_arms(dec)
    dec["F3_arms"] = arms
    if not a.dry_run:
        save_dec(dec)
        for m in BASELINES + ["maps_v2", "maps_v2_zero_z"]:
            link_sb(m, m, F_SEEDS + ESC_SEEDS)
    jobs = [(os.path.join(OUT, "F3", arm, f"seed_{s}"), s, EPISODES, "id", "id,all", args)
            for s in F_SEEDS for arm, args in arms.items()]
    log(f"F3 start: {len(jobs)} jobs")
    pmap(P2.run_job, jobs, a.dry_run)
    if not a.dry_run:  # P3's F2 may have finished while F3 ran: link again (idempotent)
        for m in BASELINES + ["maps_v2", "maps_v2_zero_z"]:
            link_sb(m, m, F_SEEDS + ESC_SEEDS)
    ev = os.path.join(MAN, "eval_id.csv")
    probes = []
    for s in F_SEEDS:
        run = os.path.join(OUT, "F3", "maps_q", f"seed_{s}")
        probes += [(run, ev, os.path.join(run, "probe_id_zero"), ["--proto-plan", "zero"]),
                   (run, ev, os.path.join(run, "probe_id_random"), ["--proto-plan", "random", "--reps", "5"])]
    pmap(eval_probe, probes, a.dry_run)
    if a.dry_run or "escalation" in dec:
        return
    q = per_seed("maps_q")
    base = {m: per_seed(m) for m in BASELINES}
    best = max(base, key=lambda m: np.mean(base[m]) if base[m] else -1)
    esc = []
    for other in (best, "maps_q_zero_z"):
        o = per_seed(other)
        if len(q) >= 2 and len(o) >= 2:
            d, lo, hi = boot_diff_ci(q, o)
            if lo < 0 < hi and abs(d) >= 0.10:
                esc.append({"vs": other, "delta": d, "ci": [lo, hi]})
    dec["escalation"] = {"best_baseline": best, "triggered": esc}
    save_dec(dec)
    if not esc:
        log("F3 escalation: not triggered")
        return
    jobs = []
    for arm in ["maps_q"] + [e["vs"] for e in esc]:
        if arm in BASELINES:
            have = {int(s.split("_")[1]) for s in os.listdir(os.path.join(OUT, "F3", arm))}
            args = baseline_args(arm)
        else:
            have, args = set(), arms[arm]
        jobs += [(os.path.join(OUT, "F3", arm, f"seed_{s}"), s, EPISODES, "id", "id,all", args)
                 for s in ESC_SEEDS if s not in have]
    jobs = jobs[:10]
    log(f"F3 escalation triggered ({[e['vs'] for e in esc]}): {len(jobs)} jobs")
    pmap(P2.run_job, jobs, a.dry_run)


# ---------------------------------------------------------------- G3
def stage_g3(a, dec):
    w = dec.get("B1", {}).get("args", "<B1>")
    jobs = [(os.path.join(OUT, "G3", fold, "maps_q", f"seed_{s}"), s, EPISODES, fold, fold, w)
            for fold in G_FOLDS for s in F_SEEDS]
    log(f"G3 start: {len(jobs)} jobs")
    pmap(P2.run_job, jobs, a.dry_run)


def stage_r(a, dec):
    if a.dry_run:
        return
    os.makedirs(REP, exist_ok=True)
    for m in BASELINES + ["maps_v2", "maps_v2_zero_z"]:
        link_sb(m, m, F_SEEDS + ESC_SEEDS)
    for ev in ("eval_id_trained", "eval_all_trained"):
        subprocess.call([PY, os.path.join(R, "scripts/analysis/compare.py"), "--results", os.path.join(OUT, "F3"),
                         "--eval", ev, "--reference", "maps_q", "--out", os.path.join(REP, f"F3_{ev}_stats.md")], cwd=R)
    subprocess.call([PY, os.path.join(R, "scripts/nightly/pipeline4_report.py")], cwd=R)
    log("R done")


def main():
    global DEADLINE, NCORES
    p = argparse.ArgumentParser()
    p.add_argument("--ncores", type=int, default=8)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--deadline", default="")
    p.add_argument("--wait-for", default="", help="file whose existence starts the pipeline")
    p.add_argument("--start-by", default="", help="ISO time: start even if --wait-for is missing")
    p.add_argument("--stages", default="B1,F3,G3,R")
    a = p.parse_args()
    NCORES = a.ncores
    if a.deadline:
        DEADLINE = dt.datetime.fromisoformat(a.deadline)
    os.makedirs(OUT, exist_ok=True)
    if a.wait_for and not a.dry_run:
        start_by = dt.datetime.fromisoformat(a.start_by) if a.start_by else None
        log(f"waiting for {a.wait_for} (start by {a.start_by or 'never'})")
        while not os.path.exists(a.wait_for) and not (start_by and dt.datetime.now() >= start_by):
            time.sleep(60)
    dec = load_dec()
    log(f"pipeline4 start stages={a.stages} dry={a.dry_run} deadline={a.deadline}")
    for st in a.stages.split(","):
        {"B1": stage_b1, "F3": stage_f3, "G3": stage_g3, "R": stage_r}[st](a, dec)
    if not a.dry_run:
        open(os.path.join(OUT, "PIPELINE_DONE"), "w").write(dt.datetime.now().isoformat() + "\n")
    log("pipeline4 finished")


if __name__ == "__main__":
    sys.exit(main())
