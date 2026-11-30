"""Auto-report for pipeline6 (results/P6 -> docs/reports/2026-12-01/REPORT_P6.md)."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

import pipeline5_report as P5R

R = P5R.R
OUT = os.path.join(R, "results", "P6")
REP = os.path.join(R, "docs", "reports", "2026-12-01")
seeds_sr, fmt, table = P5R.seeds_sr, P5R.fmt, P5R.table
GROUPS = {"own-state execution": ["vdn", "qmix", "mappo", "ippo"],
          "global state at execution": ["vdn_full", "qmix_full", "uncompressed", "central_ppo"],
          "MAPS-Q v3 + controls": ["maps_q3", "maps_q3_mixz", "maps_q3_zero_z", "maps_q3_blind"]}


def per_h(root, ev):
    """Mean over seeds of SR per hidden value h, per arm."""
    rows = {}
    for arm in sorted(os.listdir(root)):
        d = os.path.join(root, arm)
        if not os.path.isdir(d):
            continue
        per = []
        for s in sorted(os.listdir(d)):
            p = os.path.join(d, s, ev, "episodes.csv")
            if os.path.exists(p):
                e = pd.read_csv(p)
                if "hidden_h" in e:
                    per.append(e.groupby("hidden_h").success.mean())
        if per:
            rows[arm] = pd.concat(per, axis=1).mean(1)
    return pd.DataFrame(rows).T


def main():
    os.makedirs(REP, exist_ok=True)
    dec = json.load(open(os.path.join(OUT, "decisions.json"))) if os.path.exists(os.path.join(OUT, "decisions.json")) else {}
    L = ["# Pipeline 6 auto-report (hidden-traffic layouts SCH / SC4H)", "",
         "Rules: `PIPELINE6_PREREG.md`. Seed = unit; CIs = 95% percentile bootstrap over seeds. "
         "Primary test: paired hierarchical bootstrap + Holm in `<layout>_<eval>_stats.md`. "
         "No method re-tuned (SC hyper-parameters).", "",
         "Arm groups: " + "; ".join(f"**{g}**: {', '.join(a)}" for g, a in GROUPS.items()), ""]
    for layout in ("SCH", "SC4H"):
        root = os.path.join(OUT, layout)
        if not os.path.isdir(root):
            continue
        for ev, title in (("eval_id_trained", "held-out eval_id"), ("eval_all_trained", "eval_all")):
            L += [f"## {layout}: {title}", ""]
            table(root, ev, "maps_q3", L)
            L += [f"Paired hierarchical bootstrap + Holm: `{layout}_{ev}_stats.md`.", ""]
        ph = per_h(root, "eval_id_trained")
        if len(ph):
            L += [f"### {layout}: eval_id SR per hidden value h (background shift along lane, m)", "",
                  "| arm | " + " | ".join(f"h={c:g}" for c in ph.columns) + " |",
                  "|---|" + "---:|" * len(ph.columns)]
            for arm, r in ph.sort_values(ph.columns[0]).iterrows():
                L.append(f"| {arm} | " + " | ".join(f"{v:.3f}" for v in r.values) + " |")
            L.append("")
        L += [f"### {layout}: eval-time z probes (eval_id)", "",
              "| arm | Master z | zero z | random z |", "|---|---|---|---|"]
        for arm in ("maps_q3", "maps_q3_mixz", "maps_q3_blind"):
            q = os.path.join(root, arm)
            if os.path.isdir(q):
                cells = [fmt(seeds_sr(q, e)).split(" | ")[0] + f" (n={len(seeds_sr(q, e))})"
                         for e in ("eval_id_trained", "probe_id_zero", "probe_id_random")]
                L.append(f"| {arm} | " + " | ".join(cells) + " |")
        L.append("")
    if "escalation" in dec:
        L += [f"Significance escalation (SCH): `{json.dumps(dec['escalation'])}`", ""]
    g = os.path.join(OUT, "G")
    if os.path.isdir(g):
        arms = ["maps_q3", "vdn", "qmix", "vdn_full"]
        L += ["## SCH generalisation to held-out turn classes (loto)", "",
              "| fold | " + " | ".join(arms) + " |", "|---|" + "---:|" * len(arms)]
        for f in sorted(os.listdir(g)):
            cells = [seeds_sr(os.path.join(g, f, a), f"eval_{f}_trained") for a in arms]
            L.append(f"| {f} | " + " | ".join(f"{np.mean(c):.3f} (n={len(c)})" if c else "–" for c in cells) + " |")
        L.append("")
    refp = os.path.join(REP, "HIDDEN_ORACLE.md")
    if os.path.exists(refp):
        L += ["## Oracle check (pre-run)", "", f"See `HIDDEN_ORACLE.md`.", ""]
    open(os.path.join(REP, "REPORT_P6.md"), "w").write("\n".join(L) + "\n")
    print("wrote", os.path.join(REP, "REPORT_P6.md"))


if __name__ == "__main__":
    main()
