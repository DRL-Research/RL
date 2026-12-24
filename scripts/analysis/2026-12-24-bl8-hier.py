"""Hierarchical (seed x scenario) intervals for BL8: C9 q_both (10 seeds) minus QMIX and CommNet (15 new seeds each), 8 cars.

Same method as round H1: cell_matrix, hier and holm are imported from hier_confirm.py, B = 20 000, rng seed 0. It needs
the per-episode files eval_id*_trained/episodes.csv, which are not committed: they stay in the cluster clones that ran the
jobs (paths recorded in eval.csv). Run it on the cluster login node, from a clone of this branch:

  python scripts/analysis/2026-12-24-bl8-hier.py --c9 ~/projects/RL-seq --bl8 ~/projects/RL-r1 --out <folder>
  python scripts/analysis/2026-12-24-bl8-hier.py --check      # list what is missing, compute nothing
"""
import argparse
import importlib.util
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("hc", os.path.join(HERE, "hier_confirm.py"))
hc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hc)
MAPS, ARMS = ("C9", "q_both", list(range(120, 130))), [("BL8", a, list(range(610, 625))) for a in ("qmix", "commnet")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c9", default=hc.R, help="clone holding results/SS/C9")
    ap.add_argument("--bl8", default=hc.R, help="clone holding results/SS/BL8")
    ap.add_argument("--out", default=".")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    root = {"C9": os.path.join(os.path.expanduser(a.c9), "results/SS"), "BL8": os.path.join(os.path.expanduser(a.bl8), "results/SS")}
    need = [os.path.join(root[r], r, arm, f"seed_{s}", f"eval_{c}_trained", "episodes.csv")
            for r, arm, seeds in [MAPS] + ARMS for s in seeds for c in hc.CPS]
    missing = [f for f in need if not os.path.exists(f)]
    print(f"{len(missing)} of {len(need)} episodes.csv files missing" + (f", first: {missing[0]}" if missing else ""))
    if a.check or missing:
        raise SystemExit(1 if missing else 0)

    def cells(x, splits):
        hc.SS = root[x[0]]
        return hc.cell_matrix(*x, splits)
    res, L = {}, ["| arm | endpoint | MAPS - arm [95% CI] | p | p Holm |", "|---|---|---|---:|---:|"]
    for ep, splits in (("auc_id", hc.CPS), ("id_12k", ["id"])):
        A, scen = cells(MAPS, splits)
        rows = []
        for arm in ARMS:
            Bm, s2 = cells(arm, splits)
            assert s2 == scen, "scenario lists differ"
            rows.append((arm[1], *hc.hier(A, Bm, 20000, np.random.default_rng(0))))
        for (n, d, lo, hi, p), ph in zip(rows, hc.holm([r[-1] for r in rows])):
            res[f"{n}/{ep}"] = {"diff": d, "lo": lo, "hi": hi, "p": p, "p_holm": ph}
            L.append(f"| {n} | {ep} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {p:.4f} | {ph:.4f} |")
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "bl8-hier.json"), "w"), indent=1)
    open(os.path.join(a.out, "bl8-hier.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
