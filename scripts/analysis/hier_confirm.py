"""H1: re-test the confirmatory contrasts with the hierarchical (seed x scenario) bootstrap (pre-registered 2026-12-17,
SS_PLAN "H1"). Eval-only: reads the per-episode files <run>/eval_<split>_trained/episodes.csv, which stay on the
machine that ran the job (they are not committed).

  python scripts/analysis/hier_confirm.py            # every family below -> results/SS/H1/h1.{json,md}
  python scripts/analysis/hier_confirm.py --smoke    # B = 500

Endpoint per family = the endpoint its own round tested: auc_id (mean eval_id success over the 2k/4k/8k/12k models),
computed per (seed, scenario) cell, plus eval_id at 12k (secondary). Statistic: comparator - arm, two-level bootstrap
as scripts/analysis/compare.py (seeds resampled per arm independently, the 16 eval_id scenarios resampled jointly for
both arms, reps collapsed inside a cell). One-sided p = P(diff* <= 0). Holm within each family, alpha 0.025.
Arms use the seeds the round read (its stopping look for sequential rounds); comparators use all their seeds.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
sys.path.insert(0, os.path.join(R, "scripts", "nightly"))
from ss_confirm import holm  # noqa: E402

SS = os.path.join(R, "results", "SS")
CPS = ["id_s2000", "id_s4000", "id_s8000", "id"]

# family name -> (comparator (round, arm, seeds), [(round, arm, seeds)])
C7S, C8S, C9S = list(range(70, 100)), list(range(100, 120)), list(range(120, 130))
FAMILIES = {
    "C7 primary (vs tuned QMIX)": (("C7", "q_both", C7S), [("C7", "qmix", C7S)]),
    "C7 CommNet/TarMAC": (("C7", "q_both", C7S), [("C7", "commnet", C7S), ("C7", "tarmac", C7S)]),
    "C8 primary (vs tuned QMIX)": (("C8", "q_both", C8S), [("C8", "qmix", C8S)]),
    "C7f": (("C7", "q_both", C7S), [("C7f", a, [70, 71, 72]) for a in ("vdn", "mappo", "ippo", "central_ppo")]),
    "C8f": (("C8", "q_both", C8S), [("C8f", a, [100, 101, 102]) for a in
                                     ("commnet", "tarmac", "vdn", "mappo", "ippo", "central_ppo")]),
    "C9": (("C9", "q_both", C9S), [("C9", a, [120, 121, 122]) for a in
                                    ("qmix", "commnet", "tarmac", "vdn", "mappo", "ippo", "central_ppo")]),
}


def cell_matrix(round_, arm, seeds, splits):
    """(n_seeds, n_scenarios): per seed and eval_id scenario, success averaged over reps and over `splits`."""
    mats, scen = [], None
    for s in seeds:
        per = []
        for sp in splits:
            f = os.path.join(SS, round_, arm, f"seed_{s}", f"eval_{sp}_trained", "episodes.csv")
            if not os.path.exists(f):
                raise SystemExit(f"missing {os.path.relpath(f, R)}")
            per.append(pd.read_csv(f, usecols=["scenario_id", "success"]).groupby("scenario_id").success.mean())
        m = pd.concat(per, axis=1).mean(1)
        scen = scen or sorted(m.index)
        mats.append(m.reindex(scen).to_numpy(float))
    return np.vstack(mats), scen


def hier(a, b, B, rng):
    obs = float(np.nanmean(a) - np.nanmean(b))
    n = a.shape[1]
    d = np.empty(B)
    for k in range(B):
        sc = rng.integers(0, n, n)
        d[k] = np.nanmean(a[np.ix_(rng.integers(0, len(a), len(a)), sc)]) - \
            np.nanmean(b[np.ix_(rng.integers(0, len(b), len(b)), sc)])
    return obs, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d <= 0).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--B", type=int, default=20000)
    a = ap.parse_args()
    B = 500 if a.smoke else a.B
    out = {"B": B, "families": {}}
    lines = ["# H1: hierarchical (seed x scenario) bootstrap of the confirmatory contrasts", "",
             "| family | arm | n | endpoint | comparator − arm [95% CI] | p | p Holm | significant? |",
             "|---|---|---:|---|---|---:|---:|---|"]
    for fam, (cmp_, arms) in FAMILIES.items():
        res = {}
        for ep, splits in (("auc_id", CPS), ("id_12k", ["id"])):
            A, _ = cell_matrix(*cmp_, splits)
            rows = []
            for rnd, arm, seeds in arms:
                Bm, _ = cell_matrix(rnd, arm, seeds, splits)
                rows.append((arm, len(seeds), *hier(A, Bm, B, np.random.default_rng(0))))
            for (arm, n, d, lo, hi, p), ph in zip(rows, holm([r[-1] for r in rows])):
                res.setdefault(arm, {})[ep] = {"n": n, "diff": d, "lo": lo, "hi": hi, "p": p, "p_holm": ph,
                                               "sig": ph < 0.025}
                lines.append(f"| {fam} | {arm} | {n} | {ep} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {p:.4f} | {ph:.4f} | "
                             f"{'yes' if ph < 0.025 else 'no'} |")
        out["families"][fam] = res
    lines += ["", "auc_id is each round's pre-registered primary; id_12k is secondary. Holm within family and endpoint."]
    od = os.path.join(SS, "H1")
    os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, "h1.json"), "w"), indent=1)
    open(os.path.join(od, "h1.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
