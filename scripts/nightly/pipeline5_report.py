"""Auto-report for pipeline5 (results/P5 -> docs/reports/2026-11-30/REPORT_P5.md)."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SB = "/Users/gil/PycharmProjects/RL-sb"
OUT = os.path.join(R, "results", "P5")
REP = os.path.join(R, "docs", "reports", "2026-11-30")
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


def table(root, ev, ref, L, note=""):
    per = {a: seeds_sr(os.path.join(root, a), ev) for a in sorted(os.listdir(root)) if os.path.isdir(os.path.join(root, a))}
    per = {a: x for a, x in per.items() if x}
    if note:
        L += [note, ""]
    L += ["| method | SR | 95% CI | n |", "|---|---:|---|---:|"]
    for a in sorted(per, key=lambda k: -np.mean(per[k])):
        L.append(f"| {a} | {fmt(per[a])} |")
    if ref in per and len(per[ref]) >= 2:
        L += ["", f"| {ref} − other | Δ | 95% CI (seed bootstrap) |", "|---|---:|---|"]
        for a, x in per.items():
            if a != ref and len(x) >= 2:
                d, lo, hi = diff(per[ref], x)
                L.append(f"| {a} | {d:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    L.append("")


def main():
    os.makedirs(REP, exist_ok=True)
    dec = json.load(open(os.path.join(OUT, "decisions.json"))) if os.path.exists(os.path.join(OUT, "decisions.json")) else {}
    L = ["# Pipeline 5 auto-report (MAPS-Q v3 on SC + more-cars pilot)", "",
         "Rules: `PIPELINE5_PREREG.md`. Seed = unit; CIs = 95% percentile bootstrap over seeds. "
         "Primary test: paired hierarchical bootstrap + Holm in the `*_stats.md` files.", ""]
    if "C1" in dec:
        L += ["## C1: MAPS-Q v3 screen (SC val SR, seeds 100-104)", "", f"**Decision:** `{dec['C1']['winner']}` — `{dec['C1']['args']}`", "",
              "| config | val SR | per seed | random z | zero z | z-use | seeds < 0.5 |", "|---|---:|---|---:|---:|---:|---:|"]
        for r in dec["C1"]["rows"] + dec["C1"].get("reference", []):
            L.append(f"| {r['config']} | {r['sr']:.3f} | {', '.join(f'{v:.2f}' for v in r['per_seed'])} | "
                     f"{r['random_z']:.3f} | {r['zero_z']:.3f} | {r['z_use']:+.3f} | {r['n_below_0.5']} |")
        L += ["", "`ref_zero_z` = P4 MAPS-Q with z ≡ 0 (reference, not selectable). P4 MAPS-Q (`mapsq_vdn_znoise0.1`) val SR was 0.633.", ""]
    f4 = os.path.join(OUT, "F4")
    if os.path.isdir(f4):
        for ev, title in (("eval_id_trained", "held-out eval_id"), ("eval_all_trained", "eval_all")):
            L += [f"## F4: final comparison on SC, {title}", ""]
            table(f4, ev, "maps_q3", L, "`maps_q3` = C1 winner; `maps_q3_zero_z` = same, z ≡ 0; `maps_q` / `maps_q_zero_z` = P4; baselines from P3/F2.")
            L += [f"Paired hierarchical bootstrap + Holm: `F4_{ev}_stats.md`.", ""]
        q = os.path.join(f4, "maps_q3")
        L += ["## F4: eval-time z probes on maps_q3 (eval_id)", "", "| Workers receive | SR | 95% CI | n |", "|---|---:|---|---:|"]
        for name, ev in (("Master z", "eval_id_trained"), ("zero z", "probe_id_zero"), ("random z", "probe_id_random")):
            L.append(f"| {name} | {fmt(seeds_sr(q, ev))} |")
        L.append("")
        if "escalation" in dec:
            L += [f"Significance escalation: `{json.dumps(dec['escalation'])}`", ""]
    g4 = os.path.join(OUT, "G4")
    if os.path.isdir(g4):
        L += ["## G4: generalisation to held-out turn classes (loto)", "",
              "| fold | maps_q3 | maps_q (P4) | maps_v2 | qmix | mappo |", "|---|---:|---:|---:|---:|---:|"]
        for f in sorted(os.listdir(g4)):
            cells = [seeds_sr(os.path.join(g4, f, "maps_q3"), f"eval_{f}_trained"),
                     seeds_sr(os.path.join(R, "results/P4/G3", f, "maps_q"), f"eval_{f}_trained")]
            cells += [seeds_sr(os.path.join(SB, "results/P3/G", f, m), f"eval_{f}_trained") for m in ("maps_v2", "qmix", "mappo")]
            L.append(f"| {f} | " + " | ".join(f"{np.mean(c):.3f} (n={len(c)})" if c else "–" for c in cells) + " |")
        L.append("")
    pil = os.path.join(OUT, "PILOT")
    if os.path.isdir(pil):
        for layout in sorted(os.listdir(pil)):
            root = os.path.join(pil, layout)
            ref = "maps_q3" if os.path.isdir(os.path.join(root, "maps_q3")) else "maps_q"
            refp = os.path.join(R, "eval_manifests", layout, "reference_policies.txt")
            for ev, title in (("eval_id_trained", "eval_id"), ("eval_all_trained", "eval_all")):
                L += [f"## Pilot {layout}: {title} (untuned: SC hyper-parameters)", ""]
                table(root, ev, ref, L)
                L += [f"Paired hierarchical bootstrap + Holm: `PILOT_{layout}_{ev}_stats.md`.", ""]
            if os.path.exists(refp):
                L += [f"Reference policies ({layout}):", "", "```", open(refp).read().strip(), "```", ""]
    open(os.path.join(REP, "REPORT_P5.md"), "w").write("\n".join(L) + "\n")
    print("wrote", os.path.join(REP, "REPORT_P5.md"))


if __name__ == "__main__":
    main()
