"""Unattended pipeline 7 = plan phases P1 (scenario gates) + P2 (make z usable), one night.

  python scripts/nightly/pipeline7.py --ncores 8 --deadline 2026-12-02T07:50

Rules: docs/reports/2026-12-02/PIPELINE7_PREREG.md and docs/EXPERIMENT_PLAN_Z_COORDINATION.md.
Results: results/P7. Selection data only (train on tune_train, evaluate on eval_val):
no held-out split (eval_id / eval_all / loto) is touched tonight.

  L   learnability gate (G3 / G4) on every candidate stochastic-arrival layout:
      own-state VDN vs privileged VDN (--sense-radius inf: every car's relative state),
      identical hyper-parameters (the SC-selected VDN), seeds 0-2. No MAPS run is involved.
  D   gate decision: G1 / G2 from the pre-run oracle JSON (scripts/jitter_oracle.py),
      G3 / G4 from stage L. Written to decisions.json before any MAPS job starts.
  S   P2 screen on the gated layouts (primary first): MAPS-Q variants M1-M4, M6 + controls
      + reference arms, seeds 0-2, eval_val + z probes (zero / shuffled-free random z).
  K   local-sensing radius sweep on the primary gated layout (VDN, r in 15 / 30 / 60 m).
  R   report (pipeline7_report.py).
If no layout passes all gates, S and K do not run (pre-registered stop rule).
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
OUT = os.path.join(R, "results", "P7")
DEC = os.path.join(OUT, "decisions.json")
REP = os.path.join(R, "docs", "reports", "2026-12-02")
ORACLE_DIR = os.path.join(R, "docs", "reports", "2026-12-01", "p0")
P2.OUT, P2.LOG = OUT, os.path.join(OUT, "pipeline.log")
log = P2.log
EPISODES = 3600
SEEDS = [0, 1, 2]
# Candidate layouts in pre-registered priority order (primary = first one that passes).
CANDIDATES = ["SCR", "SC4R", "SCR_J20", "SCR_J10"]
LAYOUT_ENV = {"SCR": {"MAPS_N_CTRL": "3", "MAPS_N_SLOTS": "5"},
              "SCR_J20": {"MAPS_N_CTRL": "3", "MAPS_N_SLOTS": "5"},
              "SCR_J10": {"MAPS_N_CTRL": "3", "MAPS_N_SLOTS": "5"},
              "SC4R": {"MAPS_N_CTRL": "4", "MAPS_N_SLOTS": "6"}}
# Gates (docs/EXPERIMENT_PLAN_Z_COORDINATION.md section 2.1), fixed before the run.
G1_GAP, G2_GLOBAL, G3_GAIN, G4_OWN_MAX = 0.20, 0.90, 0.15, 0.80  # G1 amended 0.25 -> 0.20 post-oracle (see prereg)
MAX_SCREEN_LAYOUTS = 2

VDN = "--method vdn --lr 0.001 --eps-decay-episodes 450"          # SC-selected (P2)
GATE_ARMS = {"vdn": VDN, "vdn_priv": VDN + " --sense-radius inf"}

W = P5.W_VDN                                   # maps_q, VDN mixer, lr 1e-3, z-noise 0.1
W_Q = P5.W_QMIX
PLAIN = " --master-lr 0.0001"                 # M2: z required (no residual / dropout / warm-up)
SCREEN_ARMS = {
    # MAPS-Q variants (selection candidates)
    "M1_v3": W + P5.A_VDN,                                                   # P5/P6 winner (z ignorable)
    "M2_plain": W + PLAIN,
    "M3_attn_pa": W + PLAIN + " --master-arch attn --per-agent-z",           # addressed plan
    "M4_disc_pa": W + PLAIN + " --master-arch attn --per-agent-z --z-discrete 8",   # plan tokens
    "M6_mixz": W_Q + " --master-lr 0.00001 --per-agent-z --mixer-z",        # z-conditioned mixer
    # MAPS controls (architecture of M2)
    "C_zero_z": W + PLAIN + " --z-override zero",
    "C_randproj": W + PLAIN + " --z-control randproj",
    "C_shuffled": W + PLAIN + " --z-control shuffled",
    # references
    "vdn": VDN,
    "vdn_priv": VDN + " --sense-radius inf",
    "vdn_full": "--method vdn_full --lr 0.001 --eps-decay-episodes 450",
    "commnet": "--method commnet --lr 0.001 --eps-decay-episodes 450",
    "tarmac": "--method tarmac --lr 0.001 --eps-decay-episodes 450",
}
# ── variant 'ego' (P7_VARIANT=ego; pipeline 8, docs/reports/2026-12-03/PIPELINE8_PREREG.md) ──
# Same stages, gates and arms, on SC / SCH with rotation-invariant Worker own state
# (--own-obs ego on every arm). Oracle: scripts/ego_oracle.py (docs/reports/2026-12-02/coarse).
VARIANT = os.environ.get("P7_VARIANT", "")
if VARIANT == "ego":
    EGO_FLAG = " --own-obs ego"
    OUT = os.path.join(R, "results", "P8")
    DEC = os.path.join(OUT, "decisions.json")
    REP = os.path.join(R, "docs", "reports", "2026-12-03")
    ORACLE_DIR = os.path.join(R, "docs", "reports", "2026-12-02", "coarse")
    P2.OUT, P2.LOG = OUT, os.path.join(OUT, "pipeline.log")
    CANDIDATES = ["SC", "SCH"]
    LAYOUT_ENV = {"SC": {"MAPS_N_CTRL": "3", "MAPS_N_SLOTS": "5"},
                  "SCH": {"MAPS_N_CTRL": "3", "MAPS_N_SLOTS": "5"}}
    VDN = VDN + EGO_FLAG
    GATE_ARMS = {k: v + EGO_FLAG for k, v in GATE_ARMS.items()}
    SCREEN_ARMS = {k: v + EGO_FLAG for k, v in SCREEN_ARMS.items()}
elif VARIANT == "egof":
    # pipeline 9 (docs/reports/2026-12-02/p9/PIPELINE9_PREREG.md): P8 failed G3 because the
    # privileged block (other cars, relative, world axes) is not rotation-invariant while eval_val
    # holds every config at an unseen rotation. Fix: every other-car / global block is rotated into
    # the car's own frame (--own-obs egof), and the Master reads a rotation-canonical global state
    # (--master-canon). 5 seeds (standing rule); one screen layout (time budget).
    EGO_FLAG = " --own-obs egof"
    OUT = os.path.join(R, "results", "P9")
    DEC = os.path.join(OUT, "decisions.json")
    REP = os.path.join(R, "docs", "reports", "2026-12-02", "p9")
    ORACLE_DIR = os.path.join(R, "docs", "reports", "2026-12-02", "coarse")
    P2.OUT, P2.LOG = OUT, os.path.join(OUT, "pipeline.log")
    SEEDS = [0, 1, 2, 3, 4]
    MAX_SCREEN_LAYOUTS = 1
    CANDIDATES = ["SCH", "SC"]
    LAYOUT_ENV = {"SC": {"MAPS_N_CTRL": "3", "MAPS_N_SLOTS": "5"},
                  "SCH": {"MAPS_N_CTRL": "3", "MAPS_N_SLOTS": "5"}}
    VDN = VDN + EGO_FLAG
    GATE_ARMS = {k: v + EGO_FLAG for k, v in GATE_ARMS.items()}
    SCREEN_ARMS = {k: v + EGO_FLAG + (" --master-canon" if "maps_q" in v else "") for k, v in SCREEN_ARMS.items()}
elif VARIANT:
    raise SystemExit(f"unknown P7_VARIANT {VARIANT!r}")
# P7_EXPLORE=SCH: run S/K on these layouts although no layout passed the gates. Recorded as
# dec["exploratory_layouts"] (never as gated); the report labels every such section EXPLORATORY.
EXPLORE = [x for x in os.environ.get("P7_EXPLORE", "").split(",") if x]
MAPS_CANDIDATES = ["M1_v3", "M2_plain", "M3_attn_pa", "M4_disc_pa", "M6_mixz"]
PROBE_ARMS = MAPS_CANDIDATES + ["C_randproj"]
SENSE_RADII = [15, 30, 60]


def man(layout, name):
    return os.path.join(R, "eval_manifests", layout, name)


def run_job(out, seed, episodes, train_split, evals, extra, layout):
    P5.PILOT_LAYOUTS = LAYOUT_ENV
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
            print("  would run", fn.__name__, os.path.relpath(j[0], OUT), j[-2] if fn is run_job else j[3])
        return []
    import concurrent.futures as cf
    with cf.ThreadPoolExecutor(NCORES) as ex:
        return list(ex.map(lambda j: gated(fn, *j), jobs))


def load_dec():
    return json.load(open(DEC)) if os.path.exists(DEC) else {}


def save_dec(d):
    os.makedirs(OUT, exist_ok=True)
    json.dump(d, open(DEC, "w"), indent=2)


def per_seed(root, arm, ev="eval_val_trained"):
    d = os.path.join(root, arm)
    if not os.path.isdir(d):
        return []
    return [v for s in sorted(os.listdir(d)) if (v := P5.sr(os.path.join(d, s, ev))) is not None]


def jobs_for(root, layout, arms, seeds):
    return [(os.path.join(root, arm, f"seed_{s}"), s, EPISODES, "tune", "val", arms[arm], layout)
            for s in seeds for arm in arms]


# ── L / D: gates ──
def stage_l(a, dec):
    jobs = []
    for L in CANDIDATES:
        if os.path.exists(man(L, "tune_train.csv")):
            jobs += jobs_for(os.path.join(OUT, "L", L), L, GATE_ARMS, SEEDS)
        else:
            log(f"L: no manifests for {L}, skipped")
    log(f"L start: {len(jobs)} jobs")
    pmap(run_job, jobs, a.dry_run)


def oracle(layout):
    p = os.path.join(ORACLE_DIR, f"jitter_oracle_{layout}.json")   # the canonical (pre-registered) oracle run
    if not os.path.exists(p):
        return None
    o = json.load(open(p))
    g = o.get("global_oracle")
    own = o.get("own_state_estimate")
    return {"global": g, "own_state_est": own, "config_only": o.get("config_only_bound")}


def stage_d(a, dec):
    if a.dry_run:
        return
    out = {}
    for L in CANDIDATES:
        orc = oracle(L)
        own = per_seed(os.path.join(OUT, "L", L), "vdn")
        priv = per_seed(os.path.join(OUT, "L", L), "vdn_priv")
        r = {"oracle": orc, "vdn_val": own, "vdn_priv_val": priv}
        r["G1"] = bool(orc and orc["global"] is not None and orc["own_state_est"] is not None
                       and orc["global"] - orc["own_state_est"] >= G1_GAP)
        r["G2"] = bool(orc and orc["global"] is not None and orc["global"] >= G2_GLOBAL)
        if len(own) >= 2 and len(priv) >= 2:
            d, lo, hi = P5.boot_diff_ci(priv, own)
            r["G3_gain"], r["G3_ci"] = d, [lo, hi]
            r["G3"] = bool(d >= G3_GAIN)
            r["G4"] = bool(np.mean(own) <= G4_OWN_MAX)
        else:
            r["G3"] = r["G4"] = False
        r["pass"] = all(r[g] for g in ("G1", "G2", "G3", "G4"))
        out[L] = r
    gated_layouts = [L for L in CANDIDATES if out[L]["pass"]][:MAX_SCREEN_LAYOUTS]
    dec["gates"] = out
    dec["gated_layouts"] = gated_layouts
    save_dec(dec)
    log(f"gates: {json.dumps({L: {k: out[L][k] for k in ('G1', 'G2', 'G3', 'G4', 'pass')} for L in out})}")
    log(f"gated layouts (screen order): {gated_layouts or 'NONE -> stop rule'}")


# ── S: P2 screen ──
def screen_arms():
    arms = dict(SCREEN_ARMS)
    if not os.path.exists(os.path.join(R, "src", "baseline", "comm.py")):
        arms.pop("commnet"); arms.pop("tarmac")
    return arms


def screen_layouts(dec):
    if dec.get("gated_layouts"):
        return dec["gated_layouts"]
    if EXPLORE:
        dec["exploratory_layouts"] = EXPLORE[:MAX_SCREEN_LAYOUTS]
        save_dec(dec)
        return dec["exploratory_layouts"]
    return []


def stage_s(a, dec):
    layouts = screen_layouts(dec) if not a.dry_run else CANDIDATES[:1]
    if not layouts:
        log("S skipped: no gated layout (stop rule)")
        return
    arms = screen_arms()
    jobs = []
    for L in layouts:            # primary layout's jobs first
        root = os.path.join(OUT, "S", L)
        # vdn / vdn_priv were trained in stage L with the same settings: reused, not re-run
        jobs += jobs_for(root, L, {k: v for k, v in arms.items() if k not in GATE_ARMS}, SEEDS)
    log(f"S start: {len(jobs)} jobs on {layouts}" + ("" if dec.get("gated_layouts") else " (EXPLORATORY: gates not met)"))
    pmap(run_job, jobs, a.dry_run)
    pj = []
    for L in layouts:
        root = os.path.join(OUT, "S", L)
        for arm in PROBE_ARMS:
            for s in SEEDS:
                run = os.path.join(root, arm, f"seed_{s}")
                pj += [(run, man(L, "eval_val.csv"), os.path.join(run, "probe_val_zero"), ["--proto-plan", "zero"], L),
                       (run, man(L, "eval_val.csv"), os.path.join(run, "probe_val_random"), ["--proto-plan", "random"], L)]
    log(f"S probes: {len(pj)} evals")
    pmap(eval_probe, pj, a.dry_run)
    if not a.dry_run:
        select(dec)


def arm_vals(L, arm):
    """Seed values on eval_val for a screen arm; the gate arms are shared with stage L."""
    if arm in GATE_ARMS:
        return per_seed(os.path.join(OUT, "L", L), arm)
    return per_seed(os.path.join(OUT, "S", L), arm)


def select(dec):
    """Pre-registered P2 selection: among MAPS candidates whose 'Master z - zero z' probe on
    eval_val has seed mean >= 0.02 and bootstrap CI lower bound > 0, pick the highest eval_val SR.
    None qualifying = the P2 stop rule ('z is not exploitable here')."""
    res = {}
    for L in screen_layouts(dec):
        root = os.path.join(OUT, "S", L)
        rows = {}
        for arm in MAPS_CANDIDATES:
            m = per_seed(root, arm)
            z0 = per_seed(root, arm, "probe_val_zero")
            n = min(len(m), len(z0))
            if n < 2:
                continue
            diffs = np.asarray(m[:n]) - np.asarray(z0[:n])
            rng = np.random.default_rng(0)
            b = rng.choice(diffs, (10000, n)).mean(1)
            rows[arm] = {"val_sr": float(np.mean(m)), "n": n, "z_minus_zero": float(diffs.mean()),
                         "ci": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}
        ok = {k: v for k, v in rows.items() if v["z_minus_zero"] >= 0.02 and v["ci"][0] > 0}
        winner = max(ok, key=lambda k: ok[k]["val_sr"]) if ok else None
        res[L] = {"candidates": rows, "qualifying": sorted(ok), "selected": winner}
        log(f"P2 selection {L}: {winner or 'NONE (stop rule)'}")
    dec["P2"] = res
    save_dec(dec)


# ── K: sensing radius sweep ──
def stage_k(a, dec):
    layouts = screen_layouts(dec) if not a.dry_run else CANDIDATES[:1]
    if not layouts:
        return
    L = layouts[0]
    arms = {f"vdn_r{r}": VDN + f" --sense-radius {r}" for r in SENSE_RADII}
    jobs = jobs_for(os.path.join(OUT, "K", L), L, arms, SEEDS)
    log(f"K start: {len(jobs)} jobs on {L}")
    pmap(run_job, jobs, a.dry_run)


def stage_r(a, dec):
    if a.dry_run:
        return
    rp = os.path.join(R, "scripts/nightly/pipeline7_report.py")
    if os.path.exists(rp):
        subprocess.call([PY, rp], cwd=R)
    log("R done")


DEADLINE = None
NCORES = 8


def main():
    global DEADLINE, NCORES
    p = argparse.ArgumentParser()
    p.add_argument("--ncores", type=int, default=8)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--deadline", default="")
    p.add_argument("--stages", default="L,D,S,K,R")
    a = p.parse_args()
    NCORES = a.ncores
    if a.deadline:
        DEADLINE = dt.datetime.fromisoformat(a.deadline)
    os.makedirs(OUT, exist_ok=True)
    dec = load_dec()
    log(f"pipeline7{(' variant ' + VARIANT) if VARIANT else ''} start stages={a.stages} dry={a.dry_run} deadline={a.deadline} out={OUT}")
    st = a.stages.split(",")
    for name, fn in (("L", stage_l), ("D", stage_d), ("S", stage_s), ("K", stage_k)):
        if name in st:
            try:
                fn(a, dec)
            except Exception as e:  # keep the night going
                log(f"stage {name} crashed: {e!r}")
    if "R" in st:
        stage_r(a, dec)
    if not a.dry_run:
        open(os.path.join(OUT, "PIPELINE_DONE"), "w").write(dt.datetime.now().isoformat() + "\n")
    log("pipeline7 finished")


if __name__ == "__main__":
    sys.exit(main())
