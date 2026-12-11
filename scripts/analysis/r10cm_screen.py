"""Screen table for the sharded screens R10cm (CommNet/TarMAC tuning) and R11h (q_both matched controls).

Reads results/SS/<round>/<arm>/seed_<s>/ (eval.csv, else the committed sr.json), writes
analysis.json and tables.md next to them. Reference values (same seeds 0-2, tune -> val, 12k, SC10RW):
R9 tuned QMIX qT_tu100 and R8 q_both, read from their committed per-run files when present.

  python scripts/analysis/r10cm_screen.py --plan docs/reports/2026-12-04/ss/R10cm.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(R, "scripts", "nightly"))
import ss_confirm as SC  # noqa: E402

REFS = {"R9 qmix tuned (qT_tu100)": ("R9", "SC10RW/qT_tu100"), "R8 q_both": ("R8", "SC10RW/q_both")}


def ref_vals(rnd, rel, split):
    d = os.path.join(R, "results", "SS", rnd, rel)
    if not os.path.isdir(d):
        return {}
    return SC.per_seed(os.path.dirname(d), os.path.basename(d), split)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    a = ap.parse_args()
    plan = json.load(open(a.plan))
    out = os.path.join(R, "results", "SS", plan["round"])
    split = plan.get("evals", "val").split(",")[0]
    rows, res = [], {"round": plan["round"], "split": split, "arms": {}, "refs": {}}
    for arm in plan["arms"]:
        v = SC.per_seed(out, arm, split)
        res["arms"][arm] = {"per_seed": v, "mean": float(np.mean(list(v.values()))) if v else None, "n": len(v)}
    for name, (rnd, rel) in REFS.items():
        v = ref_vals(rnd, rel, split)
        res["refs"][name] = {"per_seed": v, "mean": float(np.mean(list(v.values()))) if v else None, "n": len(v)}
    # best arm per method prefix (text before the first "_")
    groups = {}
    for arm, r in res["arms"].items():
        if r["mean"] is not None:
            groups.setdefault(arm.split("_")[0], []).append(arm)
    res["best"] = {g: max(arms, key=lambda x: res["arms"][x]["mean"]) for g, arms in groups.items()}
    lines = [f"# {plan['round']} screen ({plan['layout']}, eval_{split}, seeds {plan['seeds']})", "",
             "| arm | per seed | mean (n) |", "|---|---|---:|"]
    for arm, r in list(res["arms"].items()) + [(f"*ref: {k}*", v) for k, v in res["refs"].items()]:
        ps = " ".join(f"{x:.3f}" for x in r["per_seed"].values()) or "–"
        m = "–" if r["mean"] is None else f"{r['mean']:.3f} ({r['n']})"
        best = " **best**" if arm in res["best"].values() else ""
        lines.append(f"| {arm}{best} | {ps} | {m} |")
    json.dump(res, open(os.path.join(out, "analysis.json"), "w"), indent=2)
    open(os.path.join(out, "tables.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
