"""Auto-report for pipeline4 (RL-mq/results/P4 -> docs/reports/2026-11-29/REPORT_P4.md)."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SB = "/Users/gil/PycharmProjects/RL-sb"
OUT = os.path.join(R, "results", "P4")
REP = os.path.join(R, "docs", "reports", "2026-11-29")
rng = np.random.default_rng(0)


def sr(d):
    p = os.path.join(d, "eval.csv")
    return float(pd.read_csv(p)["success_rate"].iloc[0]) if os.path.exists(p) else None


def seeds_sr(d, ev):
    if not os.path.isdir(d):
        return []
    return [v for s in sorted(os.listdir(d)) if s.startswith("seed_") and (v := sr(os.path.join(d, s, ev))) is not None]


def fmt(xs):
    if not xs:
        return "– | – | 0"
    x = np.asarray(xs, float)
    if len(x) < 2:
        return f"{x.mean():.3f} | – | 1"
    m = rng.choice(x, (10000, len(x))).mean(1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return f"{x.mean():.3f} | [{lo:.2f}, {hi:.2f}] | {len(x)}"


def diff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = rng.choice(a, (10000, len(a))).mean(1) - rng.choice(b, (10000, len(b))).mean(1)
    return a.mean() - b.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)


def main():
    os.makedirs(REP, exist_ok=True)
    dec = json.load(open(os.path.join(OUT, "decisions.json"))) if os.path.exists(os.path.join(OUT, "decisions.json")) else {}
    L = ["# Pipeline 4 auto-report (extension: surpass the baselines on SC)", "",
         "Rules: `PIPELINE4_PREREG.md`. Seed = unit; CIs = 95% percentile bootstrap over seeds.", ""]
    if "B1" in dec:
        L += ["## B1: screen (val SR, seeds 100-104)", "", f"**Decision:** `{dec['B1']['winner']}` — `{dec['B1']['args']}`", "",
              "| config | val SR | random z | zero z | z-use | seeds < 0.5 |", "|---|---:|---:|---:|---:|---:|"]
        for r in dec["B1"]["rows"]:
            L.append(f"| {r['config']} | {r['sr']:.3f} | {r['random_z']:.3f} | {r['zero_z']:.3f} | {r['z_use']:+.3f} | {r['n_below_0.5']} |")
        L.append("")
    f3 = os.path.join(OUT, "F3")
    if os.path.isdir(f3):
        for ev, title in (("eval_id_trained", "held-out eval_id"), ("eval_all_trained", "eval_all")):
            per = {a: seeds_sr(os.path.join(f3, a), ev) for a in sorted(os.listdir(f3))}
            per = {a: x for a, x in per.items() if x}
            L += [f"## F3: final comparison, {title}", "", "`maps_q` = the B1 winner; `maps_q_zero_z` = same architecture, z ≡ 0; `<mixer>_full` = agents see the full 25-D state (no bottleneck).", "",
                  "| method | SR | 95% CI | n |", "|---|---:|---|---:|"]
            for a in sorted(per, key=lambda k: -np.mean(per[k])):
                L.append(f"| {a} | {fmt(per[a])} |")
            if "maps_q" in per and len(per["maps_q"]) >= 2:
                L += ["", "| maps_q − other | Δ | 95% CI |", "|---|---:|---|"]
                for a, x in per.items():
                    if a != "maps_q" and len(x) >= 2:
                        d, lo, hi = diff(per["maps_q"], x)
                        L.append(f"| {a} | {d:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
            L += ["", f"Paired hierarchical bootstrap + Holm: `F3_{ev}_stats.md`.", ""]
        q = os.path.join(f3, "maps_q")
        L += ["## F3: eval-time z probes on maps_q (eval_id)", "", "| Workers receive | SR | 95% CI | n |", "|---|---:|---|---:|"]
        for name, ev in (("Master z", "eval_id_trained"), ("zero z", "probe_id_zero"), ("random z", "probe_id_random")):
            L.append(f"| {name} | {fmt(seeds_sr(q, ev))} |")
        L.append("")
        if "escalation" in dec:
            L += [f"Significance escalation: `{json.dumps(dec['escalation'])}`", ""]
    g3 = os.path.join(OUT, "G3")
    if os.path.isdir(g3):
        L += ["## G3: generalisation to held-out turn classes (loto)", "", "| fold | maps_q | maps_v2 | qmix | mappo |", "|---|---:|---:|---:|---:|"]
        for f in sorted(os.listdir(g3)):
            cells = [seeds_sr(os.path.join(g3, f, "maps_q"), f"eval_{f}_trained")]
            cells += [seeds_sr(os.path.join(SB, "results/P3/G", f, m), f"eval_{f}_trained") for m in ("maps_v2", "qmix", "mappo")]
            L.append(f"| {f} | " + " | ".join(f"{np.mean(c):.3f} (n={len(c)})" if c else "–" for c in cells) + " |")
        L.append("")
    open(os.path.join(REP, "REPORT_P4.md"), "w").write("\n".join(L) + "\n")
    print("wrote", os.path.join(REP, "REPORT_P4.md"))


if __name__ == "__main__":
    main()
