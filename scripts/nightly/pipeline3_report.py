"""Auto-report for pipeline3 (results/P3 -> docs/reports/2026-11-29/REPORT.md)."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(R, "results", "P3")
REP = os.path.join(R, "docs", "reports", "2026-11-29")
rng = np.random.default_rng(0)


def sr(d):
    p = os.path.join(d, "eval.csv")
    return float(pd.read_csv(p)["success_rate"].iloc[0]) if os.path.exists(p) else None


def seeds_sr(d, ev):
    if not os.path.isdir(d):
        return []
    return [v for s in sorted(os.listdir(d)) if s.startswith("seed_") and (v := sr(os.path.join(d, s, ev))) is not None]


def ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan, np.nan
    m = rng.choice(x, (10000, len(x))).mean(1)
    return tuple(np.percentile(m, [2.5, 97.5]))


def diff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = rng.choice(a, (10000, len(a))).mean(1) - rng.choice(b, (10000, len(b))).mean(1)
    return a.mean() - b.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


def fmt(xs):
    if not xs:
        return "– | – | –"
    lo, hi = ci(xs)
    return f"{np.mean(xs):.3f} | [{lo:.2f}, {hi:.2f}] | {len(xs)}"


def main():
    os.makedirs(REP, exist_ok=True)
    dec = json.load(open(os.path.join(OUT, "decisions.json"))) if os.path.exists(os.path.join(OUT, "decisions.json")) else {}
    L = ["# Pipeline 3 auto-report (layout SC, MAPS-v2)", "", "Rules: `PIPELINE3_PREREG.md`. Seeds are the unit; CIs = 95% percentile bootstrap over seeds.", ""]
    if "A" in dec:
        L += ["## A: MAPS-v2 screen (val SR, seeds 100-104)", "", f"**Decision:** `{dec['A']['winner']}`", "",
              "| config | val SR | random z | zero z | z-use (SR − random) | seeds < 0.5 |", "|---|---:|---:|---:|---:|---:|"]
        for r in dec["A"]["rows"]:
            L.append(f"| {r['config']} | {r['sr']:.3f} | {r['random_z']:.3f} | {r['zero_z']:.3f} | {r['z_use']:+.3f} | {r['n_below_0.5']} |")
        L.append("")
    if "Tx" in dec:
        L += ["## A′: grid-edge extension (val SR, seeds 100-101)", ""]
        for m, d in dec["Tx"].items():
            L.append(f"- **{m}** -> `{d['winner']}`{' (changed)' if d['changed'] else ' (unchanged)'}: " +
                     ", ".join(f"{r['tag']}={r['sr']:.2f}" for r in d["rows"]))
        L.append("")
    f2 = os.path.join(OUT, "F2")
    if os.path.isdir(f2):
        for ev, title in (("eval_id_trained", "held-out eval_id"), ("eval_all_trained", "eval_all (72 configs)")):
            per = {a: seeds_sr(os.path.join(f2, a), ev) for a in sorted(os.listdir(f2))}
            per = {a: x for a, x in per.items() if x}
            L += [f"## F2: final comparison, {title}", "", "| method | SR | 95% CI | n |", "|---|---:|---|---:|"]
            for a in sorted(per, key=lambda k: -np.mean(per[k])):
                L.append(f"| {a} | {fmt(per[a])} |")
            if "maps_v2" in per:
                L += ["", "| maps_v2 − other | Δ | 95% CI |", "|---|---:|---|"]
                for a, x in per.items():
                    if a != "maps_v2" and len(x) >= 2 and len(per["maps_v2"]) >= 2:
                        d, lo, hi = diff(per["maps_v2"], x)
                        L.append(f"| {a} | {d:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
            L += ["", f"Paired hierarchical bootstrap + Holm: `F2_{ev}_stats.md`.", ""]
        v2 = os.path.join(f2, "maps_v2")
        probes = [("Master z (trained)", "eval_id_trained"), ("zero z", "probe_id_zero"), ("random z", "probe_id_random"),
                  ("Master z sampled", "probe_id_msampled")]
        L += ["## F2: eval-time z probes on maps_v2 (eval_id)", "", "| Workers receive | SR | 95% CI | n |", "|---|---:|---|---:|"]
        for name, ev in probes:
            L.append(f"| {name} | {fmt(seeds_sr(v2, ev))} |")
        L.append(f"| swapped Master (seed i+1) | {fmt(seeds_sr(os.path.join(OUT, 'F2_swap'), 'eval_id_trained'))} |")
        L.append("")
        if "escalation" in dec:
            L += [f"Significance escalation: {json.dumps(dec['escalation'])}", ""]
        rob = [d for d in sorted(os.listdir(os.path.join(v2, "seed_0"))) if d.startswith("robust_") and not d.endswith(".log")] if os.path.isdir(os.path.join(v2, "seed_0")) else []
        if rob:
            L += ["## G: robustness of maps_v2 (eval_id, 5 reps)", "", "| condition | SR | 95% CI | n |", "|---|---:|---|---:|",
                  f"| clean | {fmt(seeds_sr(v2, 'eval_id_trained'))} |"]
            for r in rob:
                L.append(f"| {r[7:]} | {fmt(seeds_sr(v2, r))} |")
            L.append("")
    g = os.path.join(OUT, "G")
    if os.path.isdir(g):
        folds = [f for f in sorted(os.listdir(g)) if f != "dsweep"]
        if folds:
            L += ["## G: generalisation (train on the fold's train split, eval on its held-out configs)", "",
                  "| fold | " + " | ".join(["maps_v2", "qmix", "mappo"]) + " |", "|---|---:|---:|---:|"]
            for f in folds:
                cells = []
                for m in ("maps_v2", "qmix", "mappo"):
                    x = seeds_sr(os.path.join(g, f, m), f"eval_{f}_trained")
                    cells.append(f"{np.mean(x):.3f} (n={len(x)})" if x else "–")
                L.append(f"| {f} | " + " | ".join(cells) + " |")
            L.append("")
        ds = os.path.join(g, "dsweep")
        if os.path.isdir(ds):
            L += ["## G: embedding size d (eval_id)", "", "| d | SR | 95% CI | n |", "|---|---:|---|---:|"]
            for dd in sorted(os.listdir(ds), key=lambda s: int(s[1:])):
                L.append(f"| {dd[1:]} | {fmt(seeds_sr(os.path.join(ds, dd), 'eval_id_trained'))} |")
            L.append(f"| 4 (maps_v2) | {fmt(seeds_sr(os.path.join(f2, 'maps_v2'), 'eval_id_trained'))} |")
            L.append("")
    open(os.path.join(REP, "REPORT.md"), "w").write("\n".join(L) + "\n")
    print("wrote", os.path.join(REP, "REPORT.md"))


if __name__ == "__main__":
    main()
