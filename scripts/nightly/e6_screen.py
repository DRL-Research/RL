"""E6 stage S: MAPS with turn intention in the Master input, on the gated hidden-intention layout.

Prereg: docs/reports/2026-12-02/e6/E6_PREREG.md section 4 (written before any E6 job ran).
Runs only after the gate (results/E6/gate_decisions.json) picked a primary layout, and after P10.

  python scripts/nightly/e6_screen.py --ncores 8 --deadline 2026-12-03T20:00
  python scripts/nightly/e6_screen.py --stages A        # analysis only

  T  train 7 arms on id_train, evaluate eval_id and eval_all (10 route draws per config)
  P  z probes (zero / random z) on M2_I and C_randproj_I
  A  analysis -> results/E6/S/analysis.json + docs/reports/2026-12-02/e6/REPORT_E6.md
Family seeds (M2_I, M2, C_zero_z, C_randproj_I): 0-9, or 0-19 when P10's H1 eval_id CI half-width
at 20 seeds exceeds 0.05 (prereg rule 4; decided automatically from results/P10/analysis.json).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, os.pardir, "analysis"))
os.environ["P7_VARIANT"] = "egof"          # P9 arm definitions (egof Workers, --master-canon)
import pipeline2 as P2  # noqa: E402
import pipeline5 as P5  # noqa: E402
import pipeline7 as P7  # noqa: E402
import compare as CMP  # noqa: E402
import p10_confirm as P10  # noqa: E402  (paired_boot, mat)

R = P2.R
sys.path.insert(0, R)
from src.experiment.scenario_registry import layout_env_vars  # noqa: E402

GATE = os.path.join(R, "results", "E6", "gate_decisions.json")
P10_ANALYSIS = "/Users/gil/PycharmProjects/RL-mq/results/P10/analysis.json"
OUT = os.path.join(R, "results", "E6", "S")
REP = os.path.join(R, "docs", "reports", "2026-12-02", "e6")
P2.OUT, P2.LOG = OUT, os.path.join(OUT, "pipeline.log")
P5.OUT = OUT
log = P2.log

M2 = P7.SCREEN_ARMS["M2_plain"]            # maps_q, VDN mixer, plain z, egof, --master-canon
VDN = P7.GATE_ARMS["vdn"]                  # egof
VDN_FULL = P7.SCREEN_ARMS["vdn_full"]      # egof
ARMS = {
    "M2_I": M2 + " --intent",
    "M2": M2,
    "C_zero_z": P7.SCREEN_ARMS["C_zero_z"],
    "C_randproj_I": P7.SCREEN_ARMS["C_randproj"] + " --intent",
    "vdn": VDN,
    "vdn_full_I": VDN_FULL + " --intent",
    "tarmac": P7.SCREEN_ARMS["tarmac"],
}
FAMILY = ["M2_I", "M2", "C_zero_z", "C_randproj_I"]
PROBE_ARMS = ["M2_I", "C_randproj_I"]
EVALS = {"id": "eval_id", "all": "eval_all"}
SEEDS = list(range(10))
FAMILY_SEEDS = list(range(10))
DEADLINE = None
LAYOUT = None


def decide_family_seeds():
    """Prereg rule 4: 20 family seeds if P10's H1 eval_id CI half-width > 0.05, else 10."""
    try:
        h1 = json.load(open(P10_ANALYSIS))["id"]["contrasts"]["H1 M2_plain - C_zero_z"]
        half = (h1["ci"][1] - h1["ci"][0]) / 2
    except Exception as e:  # noqa: BLE001
        log(f"family seeds: P10 analysis unavailable ({e!r}); using 10")
        return list(range(10)), None
    return (list(range(20)) if half > 0.05 else list(range(10))), half


def seeds_for(arm):
    return FAMILY_SEEDS if arm in FAMILY else SEEDS


def run_dir(arm, s):
    return os.path.join(OUT, arm, f"seed_{s}")


def _env(layout):
    return {**layout_env_vars(layout)}


def run(job):
    out, seed, args = job
    if DEADLINE and dt.datetime.now() > DEADLINE:
        log(f"skip (deadline) {os.path.relpath(out, OUT)}")
        return -9
    P5.PILOT_LAYOUTS = {LAYOUT: _env(LAYOUT)}
    return P5.run_job(out, seed, P7.EPISODES, "id", "id,all", args, layout=LAYOUT)


def probe(job):
    rd, manifest, ev_out, args = job
    if DEADLINE and dt.datetime.now() > DEADLINE:
        return -9
    P5.PILOT_LAYOUTS = {LAYOUT: _env(LAYOUT)}
    return P5.eval_probe(rd, manifest, ev_out, args, layout=LAYOUT)


def pool(fn, jobs, width, dry):
    if dry:
        for j in jobs:
            print("would run", fn.__name__, os.path.relpath(j[0], OUT), j[-1])
        return
    with cf.ThreadPoolExecutor(width) as ex:
        list(ex.map(fn, jobs))


def stage_t(a):
    jobs = [(run_dir(arm, s), s, ARMS[arm]) for s in FAMILY_SEEDS for arm in ARMS if s in seeds_for(arm)]
    log(f"T start: {len(jobs)} jobs on {LAYOUT}")
    pool(run, jobs, a.ncores, a.dry_run)


def stage_p(a):
    man = lambda n: os.path.join(R, "eval_manifests", LAYOUT, f"{n}.csv")  # noqa: E731
    jobs = [(run_dir(arm, s), man(name), os.path.join(run_dir(arm, s), f"probe_{ev}_{kind}"),
             ["--proto-plan", kind] + (["--reps", "10"] if kind == "random" else []))
            for arm in PROBE_ARMS for s in seeds_for(arm) for ev, name in EVALS.items() for kind in ("zero", "random")]
    log(f"P start: {len(jobs)} evals")
    pool(probe, jobs, a.ncores, a.dry_run)


def episodes(arm, sub):
    fr = []
    for s in seeds_for(arm):
        p = os.path.join(run_dir(arm, s), sub, "episodes.csv")
        if os.path.exists(p):
            d = pd.read_csv(p)
            d["seed"] = s
            fr.append(d)
    return pd.concat(fr, ignore_index=True) if fr else None


def analyse(ev):
    rng = np.random.default_rng(0)
    dfs = {arm: episodes(arm, f"eval_{ev}_trained") for arm in ARMS}
    dfs = {k: v for k, v in dfs.items() if v is not None}
    if "M2_I" not in dfs:
        return None
    scen = sorted(dfs["M2_I"].scenario_id.unique())
    M = {k: P10.mat(v, scen) for k, v in dfs.items()}
    res = {"n_seeds": {k: int(v.shape[0]) for k, v in M.items()},
           "sr": {k: float(np.nanmean(v)) for k, v in M.items()},
           "sr_ci": {k: [float(x) for x in CMP.ci(np.nanmean(v, 1), rng)] for k, v in M.items()},
           "contrasts": {}}

    def con(name, x, y):
        if x in M and y in M:
            d, lo, hi, p = CMP.hier_boot_diff(M[x], M[y], rng)
            res["contrasts"][name] = {"diff": float(d), "ci": [float(lo), float(hi)], "p": float(p)}

    con("H_E6a M2_I - C_zero_z", "M2_I", "C_zero_z")
    con("H_E6b M2_I - M2", "M2_I", "M2")
    con("H_E6c M2_I - C_randproj_I", "M2_I", "C_randproj_I")
    con("S1 M2_I - vdn", "M2_I", "vdn")
    con("S2 M2_I - vdn_full_I", "M2_I", "vdn_full_I")
    con("S3 M2_I - tarmac", "M2_I", "tarmac")
    con("S4 vdn_full_I - vdn", "vdn_full_I", "vdn")
    con("S5 M2 - C_zero_z", "M2", "C_zero_z")
    for arm in PROBE_ARMS:
        z0, tr = episodes(arm, f"probe_{ev}_zero"), dfs.get(arm)
        if z0 is None or tr is None:
            continue
        common = sorted(set(z0.seed) & set(tr.seed))
        d, lo, hi, p = P10.paired_boot(P10.mat(tr[tr.seed.isin(common)], scen), P10.mat(z0[z0.seed.isin(common)], scen), rng)
        res["contrasts"][f"P {arm}: Master z - zero z"] = {"diff": d, "ci": [lo, hi], "p": p, "n_seeds": len(common)}
    fam = [k for k in res["contrasts"] if k.startswith("H_E6")]
    if len(fam) == 3:
        for k, padj in zip(fam, CMP.holm([res["contrasts"][k]["p"] for k in fam])):
            c = res["contrasts"][k]
            c["p_holm"] = float(padj)
            c["confirmed"] = bool(c["diff"] > 0 and padj < 0.05)
    return res


def stage_a(a, half):
    if a.dry_run:
        return
    out = {"layout": LAYOUT, "family_seeds": len(FAMILY_SEEDS), "p10_h1_ci_halfwidth": half,
           **{ev: analyse(ev) for ev in EVALS}}
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "analysis.json"), "w"), indent=2)
    L_ = [f"# E6 stage S: intention in the Master input on {LAYOUT} (auto-report)", "",
          "Rules: `E6_PREREG.md` §4. Train `id_train`, evaluate `eval_id` and `eval_all` (both primary), 10 route draws per config. "
          f"Family seeds: {len(FAMILY_SEEDS)} (P10 H1 CI half-width {half}). Hierarchical bootstrap; Holm within each split over H_E6a–c.", ""]
    for ev, name in EVALS.items():
        r = out[ev]
        if not r:
            L_ += [f"## {name}: no results", ""]
            continue
        L_ += [f"## {name}", "", "| arm | seeds | SR [95% CI] |", "|---|---:|---|"]
        for arm in sorted(r["sr"], key=lambda k: -r["sr"][k]):
            lo, hi = r["sr_ci"][arm]
            L_.append(f"| {arm} | {r['n_seeds'][arm]} | {r['sr'][arm]:.3f} [{lo:.3f}, {hi:.3f}] |")
        L_ += ["", "| contrast | Δ | 95% CI | p | p (Holm) | confirmed |", "|---|---:|---|---:|---:|---|"]
        for k, c in r["contrasts"].items():
            L_.append(f"| {k} | {c['diff']:+.3f} | [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] | {c['p']:.4f} | "
                      f"{c.get('p_holm', float('nan')):.4f} | {c.get('confirmed', '–')} |")
        L_.append("")
    bad = [x.strip() for x in open(P2.LOG) if "FAIL" in x or "skip (deadline)" in x] if os.path.exists(P2.LOG) else []
    L_ += ["## Failures / deadline skips", ""] + ([f"- `{b}`" for b in bad] or ["none"]) + [""]
    os.makedirs(REP, exist_ok=True)
    open(os.path.join(REP, "REPORT_E6.md"), "w").write("\n".join(L_) + "\n")
    log("A done")


def main():
    global DEADLINE, LAYOUT, FAMILY_SEEDS
    p = argparse.ArgumentParser()
    p.add_argument("--ncores", type=int, default=8)
    p.add_argument("--deadline", default="")
    p.add_argument("--stages", default="T,P,A")
    p.add_argument("--layout", default="", help="override the gate's primary (dry runs only)")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    DEADLINE = dt.datetime.fromisoformat(a.deadline) if a.deadline else None
    os.makedirs(OUT, exist_ok=True)
    gate = json.load(open(GATE)) if os.path.exists(GATE) else {}
    LAYOUT = a.layout if (a.layout and a.dry_run) else gate.get("primary")
    if not LAYOUT:
        log("E6 S: no gated layout (stop rule or gate not run); nothing to do")
        return
    FAMILY_SEEDS, half = decide_family_seeds()
    log(f"e6_screen start layout={LAYOUT} family_seeds={len(FAMILY_SEEDS)} (P10 H1 half-width {half}) stages={a.stages}")
    st = a.stages.split(",")
    if "T" in st:
        stage_t(a)
    if "P" in st:
        stage_p(a)
    if "A" in st:
        stage_a(a, half)
    log("e6_screen finished")


if __name__ == "__main__":
    main()
