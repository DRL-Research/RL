"""Pipeline 10: pre-registered held-out confirmation of the P9 exploratory result on SCH.

  P7_VARIANT=egof python scripts/nightly/p10_confirm.py --ncores 8 --deadline 2026-12-03T07:50

Rules: docs/reports/2026-12-02/p10/PIPELINE10_PREREG.md (written and committed before any job).
Train on `id_train` (54 configs), evaluate on `eval_id` (18 held-out config x rotation cells,
90 episodes) and `eval_all` (all 72 configs, 360 episodes); both primary, Holm within each. Fresh seeds: 100-119 for the H1-H3 arms (M2_plain, C_zero_z, C_randproj), 100-109 for the rest.
Arms, flags and hyper-parameters are exactly the P9 ones (--own-obs egof; --master-canon on MAPS).

  T  train 8 arms x 10 seeds, each evaluated on eval_id and eval_all
  P  z probes (zero / random z) on eval_id and eval_all for M2_plain and C_randproj
  A  analysis -> results/P10/analysis.json + docs/reports/2026-12-02/p10/REPORT_P10.md
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "analysis"))
assert os.environ.get("P7_VARIANT") == "egof", "run with P7_VARIANT=egof (P9 arm definitions)"
import pipeline2 as P2  # noqa: E402
import pipeline7 as P7  # noqa: E402
import compare as CMP  # noqa: E402

OUT = os.path.join(P7.R, "results", "P10")
REP = os.path.join(P7.R, "docs", "reports", "2026-12-02", "p10")
P7.OUT = OUT
P2.OUT, P2.LOG = OUT, os.path.join(OUT, "pipeline.log")
L = "SCH"
SEEDS = list(range(100, 110))
FAMILY = ["M2_plain", "C_zero_z", "C_randproj"]          # arms in H1-H3: 20 seeds (power, see prereg)
FAMILY_SEEDS = list(range(100, 120))
MIN_FAMILY_SEEDS = 15                                      # below this: reported, never "confirmed"
ARMS = ["M2_plain", "C_zero_z", "C_randproj", "C_shuffled", "vdn", "vdn_priv", "vdn_full", "tarmac"]
PROBE_ARMS = ["M2_plain", "C_randproj"]
EVALS = {"id": "eval_id", "all": "eval_all"}
log = P2.log


def arm_cmd(arm):
    if arm in P7.GATE_ARMS:
        return P7.GATE_ARMS[arm]
    return P7.screen_arms()[arm]


def seeds_for(arm):
    return FAMILY_SEEDS if arm in FAMILY else SEEDS


def run_dir(arm, s):
    return os.path.join(OUT, arm, f"seed_{s}")


def stage_t(a):
    jobs = [(run_dir(arm, s), s, P7.EPISODES, "id", "id,all", arm_cmd(arm), L)
            for s in FAMILY_SEEDS for arm in ARMS if s in seeds_for(arm)]
    log(f"T start: {len(jobs)} jobs")
    P7.pmap(P7.run_job, jobs, a.dry_run)


def stage_p(a):
    pj = []
    for arm in PROBE_ARMS:
        for s in seeds_for(arm):
            for ev, name in EVALS.items():
                for kind in ("zero", "random"):
                    pj.append((run_dir(arm, s), P7.man(L, f"{name}.csv"),
                               os.path.join(run_dir(arm, s), f"probe_{ev}_{kind}"), ["--proto-plan", kind], L))
    log(f"P start: {len(pj)} evals")
    P7.pmap(P7.eval_probe, pj, a.dry_run)


# ── analysis ──
def episodes(arm, sub):
    fr = []
    for s in seeds_for(arm):
        p = os.path.join(run_dir(arm, s), sub, "episodes.csv")
        if os.path.exists(p):
            d = pd.read_csv(p)
            d["seed"] = s
            fr.append(d)
    return pd.concat(fr, ignore_index=True) if fr else None


def mat(df, scen):
    return df.groupby(["seed", "scenario_id"]).success.mean().unstack("scenario_id").reindex(columns=scen).to_numpy(float)


def paired_boot(a, b, rng, B=CMP.B):
    """Same model, two eval conditions: (seeds, scenarios) matrices with aligned rows; seeds and
    scenarios resampled jointly for both (paired). Returns diff, lo, hi, two-sided p."""
    obs = np.nanmean(a) - np.nanmean(b)
    d = np.empty(B)
    for k in range(B):
        si = rng.integers(0, a.shape[0], a.shape[0])
        sc = rng.integers(0, a.shape[1], a.shape[1])
        d[k] = np.nanmean(a[np.ix_(si, sc)]) - np.nanmean(b[np.ix_(si, sc)])
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = float(np.mean(np.abs(d - d.mean()) >= abs(obs)))
    return float(obs), float(lo), float(hi), max(p, 1.0 / B)


def analyse(ev):
    rng = np.random.default_rng(0)
    sub = f"eval_{ev}_trained"
    dfs = {arm: episodes(arm, sub) for arm in ARMS}
    dfs = {k: v for k, v in dfs.items() if v is not None}
    if "M2_plain" not in dfs:
        return None
    scen = sorted(dfs["M2_plain"].scenario_id.unique())
    M = {k: mat(v, scen) for k, v in dfs.items()}
    res = {"n_seeds": {k: int(v.shape[0]) for k, v in M.items()},
           "sr": {k: float(np.nanmean(v)) for k, v in M.items()},
           "sr_ci": {k: [float(x) for x in CMP.ci(np.nanmean(v, 1), rng)] for k, v in M.items()},
           "contrasts": {}}

    def con(name, a, b):
        if a in M and b in M:
            d, lo, hi, p = CMP.hier_boot_diff(M[a], M[b], rng)
            res["contrasts"][name] = {"diff": float(d), "ci": [float(lo), float(hi)], "p": float(p)}

    con("H1 M2_plain - C_zero_z", "M2_plain", "C_zero_z")
    con("H3 M2_plain - C_randproj", "M2_plain", "C_randproj")
    con("S1 M2_plain - vdn", "M2_plain", "vdn")
    con("S2 M2_plain - C_shuffled", "M2_plain", "C_shuffled")
    con("S3 M2_plain - vdn_priv", "M2_plain", "vdn_priv")
    con("S4 M2_plain - vdn_full", "M2_plain", "vdn_full")
    con("S5 M2_plain - tarmac", "M2_plain", "tarmac")
    con("S6 vdn_priv - vdn", "vdn_priv", "vdn")
    for arm in PROBE_ARMS:
        z0 = episodes(arm, f"probe_{ev}_zero")
        tr = dfs.get(arm)
        if z0 is None or tr is None:
            continue
        common = sorted(set(z0.seed) & set(tr.seed))
        a_ = mat(tr[tr.seed.isin(common)], scen)
        b_ = mat(z0[z0.seed.isin(common)], scen)
        d, lo, hi, p = paired_boot(a_, b_, rng)
        tag = "H2" if arm == "M2_plain" else "S7"
        res["contrasts"][f"{tag} {arm}: Master z - zero z"] = {"diff": d, "ci": [lo, hi], "p": p, "n_seeds": len(common)}
    fam = [k for k in res["contrasts"] if k[:2] in ("H1", "H2", "H3")]   # Holm within each eval split
    enough = all(res["n_seeds"].get(arm, 0) >= MIN_FAMILY_SEEDS for arm in FAMILY)   # prereg: >= 15
    res["family_seeds_ok"] = enough
    if len(fam) == 3:
        for k, padj in zip(fam, CMP.holm([res["contrasts"][k]["p"] for k in fam])):
            c = res["contrasts"][k]
            c["p_holm"] = float(padj)
            c["confirmed"] = bool(c["diff"] > 0 and padj < 0.05 and enough)
    s1 = res["contrasts"].get("S1 M2_plain - vdn")
    if s1:
        s1["non_inferior_0.03"] = bool(s1["ci"][0] > -0.03)
    return res


def stage_a(a):
    if a.dry_run:
        return
    out = {ev: analyse(ev) for ev in EVALS}
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "analysis.json"), "w"), indent=2)
    os.makedirs(REP, exist_ok=True)
    L_ = ["# Pipeline 10: held-out confirmation on SCH (auto-report)", "",
          "Rules: `PIPELINE10_PREREG.md`. Train `id_train`, evaluate `eval_id` (primary) and `eval_all` (secondary). "
          "Seeds 100–119 (H1–H3 arms) / 100–109 (others). Contrasts: hierarchical bootstrap (seeds per arm, scenarios shared); z probes paired. "
          "Confirmatory family H1–H3, Holm-adjusted within each of eval_id and eval_all, α = 0.05, Δ > 0 required.", ""]
    for ev, name in EVALS.items():
        r = out[ev]
        if not r:
            L_ += [f"## {name}: no results", ""]
            continue
        L_ += [f"## {name}" + (" (primary: held-out configs)" if ev == "id" else " (primary: all configs, new episodes)"), "",
               "| arm | seeds | SR [95% CI] |", "|---|---:|---|"]
        for arm in sorted(r["sr"], key=lambda k: -r["sr"][k]):
            lo, hi = r["sr_ci"][arm]
            L_.append(f"| {arm} | {r['n_seeds'][arm]} | {r['sr'][arm]:.3f} [{lo:.3f}, {hi:.3f}] |")
        L_ += ["", "| contrast | Δ | 95% CI | p | p (Holm) | confirmed |", "|---|---:|---|---:|---:|---|"]
        for k, c in r["contrasts"].items():
            L_.append(f"| {k} | {c['diff']:+.3f} | [{c['ci'][0]:+.3f}, {c['ci'][1]:+.3f}] | {c['p']:.4f} | "
                      f"{c.get('p_holm', float('nan')):.4f} | {c.get('confirmed', '–')} |")
        s1 = r["contrasts"].get("S1 M2_plain - vdn")
        if s1:
            L_ += ["", f"M2_plain non-inferior to VDN at margin 0.03 (CI lower > −0.03): **{s1['non_inferior_0.03']}**"]
        L_.append("")
    log_p = os.path.join(OUT, "pipeline.log")
    if os.path.exists(log_p):
        bad = [x.strip() for x in open(log_p) if "FAIL" in x or "skip (deadline)" in x]
        L_ += ["## Failures / deadline skips", ""] + ([f"- `{b}`" for b in bad] or ["none"]) + [""]
    open(os.path.join(REP, "REPORT_P10.md"), "w").write("\n".join(L_) + "\n")
    log("A done")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ncores", type=int, default=8)
    p.add_argument("--deadline", default="")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--stages", default="T,P,A")
    a = p.parse_args()
    P7.NCORES = a.ncores
    P7.DEADLINE = dt.datetime.fromisoformat(a.deadline) if a.deadline else None
    os.makedirs(OUT, exist_ok=True)
    log(f"p10 start stages={a.stages} dry={a.dry_run} deadline={a.deadline}")
    st = a.stages.split(",")
    for name, fn in (("T", stage_t), ("P", stage_p), ("A", stage_a)):
        if name in st:
            try:
                fn(a)
            except Exception as e:  # keep the night going
                log(f"stage {name} crashed: {e!r}")
    if not a.dry_run and "A" in st:
        open(os.path.join(OUT, "PIPELINE_DONE"), "w").write(dt.datetime.now().isoformat() + "\n")
    log("p10 finished")


if __name__ == "__main__":
    sys.exit(main())
