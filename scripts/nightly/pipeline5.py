"""Unattended pipeline 5 (night 2026-11-29 -> 30): MAPS-Q v3 on SC + more-cars pilot (SC4 / SC6).

  python scripts/nightly/pipeline5.py --ncores 8 --deadline 2026-11-30T08:00

Rules: docs/reports/2026-11-30/PIPELINE5_PREREG.md. Results: results/P5.

Track 1 (layout SC, priority)
  C1  screen on val (seeds 100-104, 3600 ep, tune_train -> eval_val, + zero/random-z probes):
      MAPS-Q v3 = the P4 MAPS-Q winner + group A (residual zero-init z path, z dropout, z warm-up,
      slow Master), B (per-agent z, z-conditioned QMIX mixer), C (z refresh period, z bottleneck).
      Plus the reference `ref_zero_z` (P4 winner, z = 0) — reported, never selectable.
  F4  final (seeds 0-4, id_train -> eval_id + eval_all): C1 winner `maps_q3` + `maps_q3_zero_z`;
      baselines / maps_q / maps_q_zero_z / maps_v2 linked read-only from P3/F2 and P4/F3;
      eval probes zero / random z; escalation to seeds 5-9 (<= 10 jobs).
  G4  loto_f0..3 x 5 seeds for maps_q3.
Track 2 (pilot, at most --pilot-cores concurrent jobs; starts at once)
  P   layouts SC4 (4 controlled + 2 background) and SC6 (6 controlled): vdn, qmix, mappo, ippo
      (SC-tuned hyper-parameters, no re-tuning), maps_q (P4 winner), then — once C1 is decided —
      maps_q3 and maps_q3_zero_z. Seeds 0-4, id_train -> eval_id + eval_all. Untuned pilot:
      reported as such.
  R   compare.py (F4 and each pilot layout) + pipeline5_report.py.
A job only starts while fewer than --ncores training/eval processes run (gate), never after --deadline.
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
import threading
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline2 as P2  # noqa: E402

R = P2.R                                   # RL-mq
SB = "/Users/gil/PycharmProjects/RL-sb"
PY = P2.PY
OUT = os.path.join(R, "results", "P5")
P4 = os.path.join(R, "results", "P4")
DEC = os.path.join(OUT, "decisions.json")
REP = os.path.join(R, "docs", "reports", "2026-11-30")
P2.OUT, P2.LOG = OUT, os.path.join(OUT, "pipeline.log")
log = P2.log
EPISODES = 3600
C_SEEDS = [100, 101, 102, 103, 104]
F_SEEDS = [0, 1, 2, 3, 4]
ESC_SEEDS = [5, 6, 7, 8, 9]
G_FOLDS = ["loto_f0", "loto_f1", "loto_f2", "loto_f3"]
PILOT_LAYOUTS = {"SC4": {"MAPS_N_CTRL": "4", "MAPS_N_SLOTS": "6"}, "SC6": {"MAPS_N_CTRL": "6", "MAPS_N_SLOTS": "6"}}
DEADLINE: dt.datetime | None = None
NCORES = 8
LINK_P3 = ["central_ppo", "mappo", "ippo", "uncompressed", "qmix", "vdn", "maps_v2", "maps_v2_zero_z"]
LINK_P4 = ["maps_q", "maps_q_zero_z", "vdn_full"]
BASELINES = ["central_ppo", "mappo", "ippo", "uncompressed", "qmix", "vdn"]
_dec_lock = threading.Lock()

# P4 winner (VDN mixer) and its QMIX-mixer counterpart (results/P4/decisions.json B1_configs)
W_VDN = "--method maps_q --mixer vdn --lr 0.001 --eps-decay-episodes 450 --z-noise 0.1"
W_QMIX = "--method maps_q --mixer qmix --lr 0.0001 --eps-decay-episodes 900 --z-noise 0.1"
A_VDN = " --z-residual --z-dropout 0.3 --z-warmup-frac 0.3 --master-lr 0.0001"   # master lr = 0.1 x lr
A_QMIX = " --z-residual --z-dropout 0.3 --z-warmup-frac 0.3 --master-lr 0.00001"
PILOT_ARGS = {"vdn": "--method vdn --lr 0.001 --eps-decay-episodes 450",
              "qmix": "--method qmix --lr 0.0001 --eps-decay-episodes 900",
              "mappo": "--method mappo --lr 0.001 --ent-coef 0.01",
              "ippo": "--method ippo --lr 0.001 --ent-coef 0.05",
              "maps_q": W_VDN}


def c1_configs():
    return {
        "A": W_VDN + A_VDN,
        "A_res_only": W_VDN + " --z-residual",
        "AB": W_VDN + A_VDN + " --per-agent-z",
        "AB_qmix": W_QMIX + A_QMIX + " --per-agent-z",
        "AB_qmix_mixz": W_QMIX + A_QMIX + " --per-agent-z --mixer-z",
        "ABC_k2": W_VDN + A_VDN + " --per-agent-z --z-period 2",
        "ABC_k4": W_VDN + A_VDN + " --per-agent-z --z-period 4",
        "ABC_k4_ib": W_VDN + A_VDN + " --per-agent-z --z-period 4 --z-ib 0.01",
    }


REF_CONFIGS = {"ref_zero_z": W_VDN + " --z-override zero"}


def load_dec():
    return json.load(open(DEC)) if os.path.exists(DEC) else {}


def save_dec(d):
    with _dec_lock:
        json.dump(d, open(DEC, "w"), indent=2)


# ---------------------------------------------------------------- gating / running
def busy() -> int:
    out = subprocess.run(["pgrep", "-f", "train_single_master.py|train_baseline.py|eval_job.py"],
                         capture_output=True, text=True).stdout.split()
    return len(out)


def past_deadline():
    return DEADLINE is not None and dt.datetime.now() >= DEADLINE


_gate_lock = threading.Lock()


def gated(fn, *a):
    while True:
        if past_deadline():
            log(f"skip (deadline) {fn.__name__} {a[0] if a else ''}")
            return -9
        with _gate_lock:
            if busy() < NCORES:
                res = cf.ThreadPoolExecutor(1).submit(fn, *a)
                time.sleep(3)
                break
        time.sleep(20)
    return res.result()


def pmap(fn, jobs, dry, width=None):
    if dry:
        for j in jobs:
            print("  would run", fn.__name__, j[:2] if isinstance(j, tuple) else j)
        return []
    with cf.ThreadPoolExecutor(width or NCORES) as ex:
        return list(ex.map(lambda j: gated(fn, *j), jobs))


def run_job(out, seed, episodes, train_split, evals, extra, layout="SC", eval_arms="trained"):
    """P2.run_job with a layout and the layout's car-count env vars."""
    if os.path.exists(os.path.join(out, "JOB_DONE")):
        return 0
    cmd = [PY, os.path.join(R, "scripts/run_job.py"), "--out", out, "--seed", str(seed),
           "--episodes", str(episodes), "--layout", layout, "--train-split", train_split,
           "--eval", evals, "--eval-arms", eval_arms, "--"] + extra.split()
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "ALLOW_UNFROZEN": "1",
           **PILOT_LAYOUTS.get(layout, {})}
    rc = 1
    for attempt in range(2):
        t0 = time.time()
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "pipeline_run.log"), "a") as f:
            rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=R)
        log(f"{'ok ' if rc == 0 else 'FAIL'} rc={rc} {os.path.relpath(out, OUT)} ({(time.time()-t0)/60:.1f} min)")
        if rc in (0, 3):
            return rc
        p = os.path.join(out, "job.json")
        if os.path.exists(p):
            os.remove(p)
    return rc


def eval_probe(run_dir, manifest, ev_out, args, layout="SC"):
    if os.path.exists(os.path.join(ev_out, "DONE")):
        return 0
    if not os.path.exists(os.path.join(run_dir, "JOB_DONE")):
        return 1
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", **PILOT_LAYOUTS.get(layout, {})}
    with open(ev_out + ".log", "w") as f:
        rc = subprocess.call([PY, os.path.join(R, "scripts/eval_job.py"), "--run", run_dir, "--manifest", manifest,
                              "--out", ev_out] + list(args), stdout=f, stderr=subprocess.STDOUT, env=env, cwd=R)
    if rc != 0:
        log(f"FAIL eval {os.path.relpath(ev_out, OUT)} rc={rc}")
    return rc


def man(layout, name):
    return os.path.join(R, "eval_manifests", layout, name)


def sr(d):
    p = os.path.join(d, "eval.csv")
    return float(pd.read_csv(p, usecols=["success_rate"])["success_rate"].iloc[0]) if os.path.exists(p) else None


# ---------------------------------------------------------------- C1
def c1_job(name, args, seed):
    out = os.path.join(OUT, "C1", name, f"seed_{seed}")
    rc = run_job(out, seed, EPISODES, "tune", "val", args)
    if rc != 0:
        return rc
    if "--z-override" in args:
        return 0
    val = man("SC", "eval_val.csv")
    rc |= eval_probe(out, val, os.path.join(out, "probe_val_zero"), ["--proto-plan", "zero"])
    rc |= eval_probe(out, val, os.path.join(out, "probe_val_random"), ["--proto-plan", "random", "--reps", "5"])
    return rc


def c1_rows(cfg):
    rows = []
    for i, (name, args) in enumerate(cfg.items()):
        tr, rz, zz = [], [], []
        for s in C_SEEDS:
            d = os.path.join(OUT, "C1", name, f"seed_{s}")
            tr.append(sr(os.path.join(d, "eval_val_trained")) or 0.0)
            rz.append(sr(os.path.join(d, "probe_val_random")) or 0.0)
            zz.append(sr(os.path.join(d, "probe_val_zero")) or 0.0)
        tr, rz, zz = map(np.array, (tr, rz, zz))
        rows.append({"config": name, "args": args, "sr": float(tr.mean()), "per_seed": tr.tolist(),
                     "random_z": float(rz.mean()), "zero_z": float(zz.mean()), "z_use": float((tr - rz).mean()),
                     "n_below_0.5": int((tr < 0.5).sum()), "order": i})
    return rows


def rule_c(cfg):
    """R-C (= P4's R-B): highest mean val SR over C_SEEDS (missing = 0); within 0.03 of the best, the
    largest mean (SR - random-z SR); then fewer seeds < 0.5; then config order."""
    rows = c1_rows(cfg)
    top = max(r["sr"] for r in rows)
    pool = sorted([r for r in rows if r["sr"] >= top - 0.03], key=lambda r: (-r["z_use"], r["n_below_0.5"], r["order"]))
    return {"winner": pool[0]["config"], "args": pool[0]["args"], "rows": rows,
            "reference": c1_rows(REF_CONFIGS)}


def stage_c1(a, dec):
    if "C1" in dec:
        log("C1 decided earlier; skipping")
        return
    cfg = c1_configs()
    dec["C1_configs"] = cfg
    jobs = [(n, args, s) for s in C_SEEDS for n, args in {**cfg, **REF_CONFIGS}.items()]
    log(f"C1 start: {len(cfg)}+{len(REF_CONFIGS)} configs x {len(C_SEEDS)} seeds = {len(jobs)} jobs")
    pmap(c1_job, jobs, a.dry_run)
    if a.dry_run:
        return
    dec["C1"] = rule_c(cfg)
    save_dec(dec)
    log(f"C1 decision: {dec['C1']['winner']} ({dec['C1']['args']})")


# ---------------------------------------------------------------- F4
def link_into(src_dir, arm, seeds):
    for s in seeds:
        src = os.path.join(src_dir, arm, f"seed_{s}")
        dst = os.path.join(OUT, "F4", arm, f"seed_{s}")
        if os.path.exists(os.path.join(os.path.realpath(src), "JOB_DONE")) and not os.path.lexists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.symlink(os.path.realpath(src), dst)


def link_all():
    for m in LINK_P3:
        link_into(os.path.join(SB, "results/P3/F2"), m, F_SEEDS + ESC_SEEDS)
    for m in LINK_P4:
        link_into(os.path.join(P4, "F3"), m, F_SEEDS + ESC_SEEDS)


def per_seed(arm, ev="eval_id_trained"):
    d = os.path.join(OUT, "F4", arm)
    if not os.path.isdir(d):
        return []
    return [v for s in sorted(os.listdir(d)) if (v := sr(os.path.join(d, s, ev))) is not None]


def boot_diff_ci(a, b, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = rng.choice(a, (B, len(a))).mean(1) - rng.choice(b, (B, len(b))).mean(1)
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def f4_arms(dec):
    w = dec.get("C1", {}).get("args", W_VDN + A_VDN + " <C1>")
    return {"maps_q3": w, "maps_q3_zero_z": w + " --z-override zero"}


def stage_f4(a, dec):
    arms = f4_arms(dec)
    dec["F4_arms"] = arms
    if not a.dry_run:
        save_dec(dec)
        link_all()
    jobs = [(os.path.join(OUT, "F4", arm, f"seed_{s}"), s, EPISODES, "id", "id,all", args)
            for s in F_SEEDS for arm, args in arms.items()]
    log(f"F4 start: {len(jobs)} jobs")
    pmap(run_job, jobs, a.dry_run)
    ev = man("SC", "eval_id.csv")
    probes = []
    for s in F_SEEDS:
        run = os.path.join(OUT, "F4", "maps_q3", f"seed_{s}")
        probes += [(run, ev, os.path.join(run, "probe_id_zero"), ["--proto-plan", "zero"]),
                   (run, ev, os.path.join(run, "probe_id_random"), ["--proto-plan", "random", "--reps", "5"])]
    pmap(eval_probe, probes, a.dry_run)
    if a.dry_run or "escalation" in dec:
        return
    q = per_seed("maps_q3")
    base = {m: per_seed(m) for m in BASELINES}
    best = max(base, key=lambda m: np.mean(base[m]) if base[m] else -1)
    esc = []
    for other in (best, "maps_q3_zero_z"):
        o = per_seed(other)
        if len(q) >= 2 and len(o) >= 2:
            d, lo, hi = boot_diff_ci(q, o)
            if lo < 0 < hi and abs(d) >= 0.10:
                esc.append({"vs": other, "delta": d, "ci": [lo, hi]})
    dec["escalation"] = {"best_baseline": best, "triggered": esc}
    save_dec(dec)
    if not esc:
        log("F4 escalation: not triggered")
        return
    jobs = []
    for arm in ["maps_q3"] + [e["vs"] for e in esc]:
        if arm in BASELINES:   # linked arm: new seeds go into this pipeline's own dir
            have = {int(s.split("_")[1]) for s in os.listdir(os.path.join(OUT, "F4", arm))}
            args = PILOT_ARGS.get(arm) or json.load(open(os.path.join(SB, "results/P2/decisions.json")))["T"][arm]["args"]
        else:
            have, args = set(), arms[arm]
        jobs += [(os.path.join(OUT, "F4", arm, f"seed_{s}"), s, EPISODES, "id", "id,all", args)
                 for s in ESC_SEEDS if s not in have]
    jobs = jobs[:10]
    log(f"F4 escalation triggered ({[e['vs'] for e in esc]}): {len(jobs)} jobs")
    pmap(run_job, jobs, a.dry_run)


def stage_g4(a, dec):
    w = dec.get("C1", {}).get("args", "<C1>")
    jobs = [(os.path.join(OUT, "G4", fold, "maps_q3", f"seed_{s}"), s, EPISODES, fold, fold, w)
            for fold in G_FOLDS for s in F_SEEDS]
    log(f"G4 start: {len(jobs)} jobs")
    pmap(run_job, jobs, a.dry_run)


# ---------------------------------------------------------------- pilot (track 2)
def pilot_ready(layout):
    need = ["INDEX.json", "id_train.csv", "eval_id.csv", "eval_all.csv"]
    return all(os.path.exists(man(layout, n)) for n in need)


def pilot_jobs(arms):
    jobs = []
    for s in F_SEEDS:                      # seed-major: every arm gets seeds early
        for layout in PILOT_LAYOUTS:
            if not pilot_ready(layout):
                continue
            for arm, args in arms.items():
                jobs.append((os.path.join(OUT, "PILOT", layout, arm, f"seed_{s}"), s, EPISODES, "id", "id,all",
                             args, layout))
    return jobs


def track_pilot(a, dec, c1_done: threading.Event):
    for layout in PILOT_LAYOUTS:
        log(f"pilot {layout}: {'ready' if pilot_ready(layout) else 'MISSING manifests -> skipped'}")
    jobs = pilot_jobs(PILOT_ARGS)
    log(f"pilot phase 1 start: {len(jobs)} jobs (width {a.pilot_cores})")
    pmap(run_job, jobs, a.dry_run, width=a.pilot_cores)
    if not a.dry_run:
        c1_done.wait()
    d = load_dec() if not a.dry_run else dec
    w = d.get("C1", {}).get("args")
    if not w:
        log("pilot phase 2: no C1 decision -> skipped")
        return
    jobs = pilot_jobs({"maps_q3": w, "maps_q3_zero_z": w + " --z-override zero"})
    log(f"pilot phase 2 start: {len(jobs)} jobs (width {NCORES})")
    pmap(run_job, jobs, a.dry_run)


# ---------------------------------------------------------------- R
def stage_r(a, dec):
    if a.dry_run:
        return
    os.makedirs(REP, exist_ok=True)
    link_all()
    cmp = os.path.join(R, "scripts/analysis/compare.py")
    for ev in ("eval_id_trained", "eval_all_trained"):
        subprocess.call([PY, cmp, "--results", os.path.join(OUT, "F4"), "--eval", ev, "--reference", "maps_q3",
                         "--out", os.path.join(REP, f"F4_{ev}_stats.md")], cwd=R)
        for layout in PILOT_LAYOUTS:
            d = os.path.join(OUT, "PILOT", layout)
            if os.path.isdir(d):
                ref = "maps_q3" if os.path.isdir(os.path.join(d, "maps_q3")) else "maps_q"
                subprocess.call([PY, cmp, "--results", d, "--eval", ev, "--reference", ref,
                                 "--out", os.path.join(REP, f"PILOT_{layout}_{ev}_stats.md")], cwd=R,
                                env={**os.environ, **PILOT_LAYOUTS[layout]})
    subprocess.call([PY, os.path.join(R, "scripts/nightly/pipeline5_report.py")], cwd=R)
    log("R done")


def main():
    global DEADLINE, NCORES
    p = argparse.ArgumentParser()
    p.add_argument("--ncores", type=int, default=8)
    p.add_argument("--pilot-cores", type=int, default=3)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--deadline", default="")
    p.add_argument("--stages", default="C1,F4,G4,R")
    p.add_argument("--no-pilot", action="store_true")
    a = p.parse_args()
    NCORES = a.ncores
    if a.deadline:
        DEADLINE = dt.datetime.fromisoformat(a.deadline)
    os.makedirs(OUT, exist_ok=True)
    dec = load_dec()
    log(f"pipeline5 start stages={a.stages} pilot={not a.no_pilot} dry={a.dry_run} deadline={a.deadline}")
    c1_done = threading.Event()
    pilot = None
    if not a.no_pilot:
        pilot = threading.Thread(target=track_pilot, args=(a, dec, c1_done), daemon=True)
        pilot.start()
    for st in [s for s in a.stages.split(",") if s != "R"]:
        try:
            {"C1": stage_c1, "F4": stage_f4, "G4": stage_g4}[st](a, dec)
        except Exception as e:  # keep the night going
            log(f"stage {st} crashed: {e!r}")
        if st == "C1":
            c1_done.set()
    c1_done.set()
    if pilot is not None:
        pilot.join()
    if "R" in a.stages:
        stage_r(a, dec)
    if not a.dry_run:
        open(os.path.join(OUT, "PIPELINE_DONE"), "w").write(dt.datetime.now().isoformat() + "\n")
    log("pipeline5 finished")


if __name__ == "__main__":
    sys.exit(main())
