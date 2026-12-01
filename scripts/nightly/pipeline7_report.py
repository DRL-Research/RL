"""Auto-report for pipeline7 (results/P7 -> docs/reports/2026-12-02/REPORT_P7.md)."""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pipeline5 as P5  # noqa: E402
import pipeline7 as P7  # noqa: E402

OUT, REP = P7.OUT, P7.REP


def ci(v, B=10000, seed=0):
    v = np.asarray(v, float)
    if len(v) < 2:
        return float("nan"), float("nan")
    b = np.random.default_rng(seed).choice(v, (B, len(v))).mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def cell(v):
    if not v:
        return "–"
    lo, hi = ci(v)
    return f"{np.mean(v):.3f} [{lo:.2f}, {hi:.2f}] (n={len(v)})"


def main():
    os.makedirs(REP, exist_ok=True)
    dec = json.load(open(P7.DEC)) if os.path.exists(P7.DEC) else {}
    title = {"ego": "# Pipeline 8 auto-report (ego Worker own state; P1 gates + P2 screen)",
             "egof": "# Pipeline 9 auto-report (own-frame observations + canonical Master; P1 gates + P2 screen)"}
    prereg = {"ego": "PIPELINE8_PREREG.md", "egof": "PIPELINE9_PREREG.md"}
    L = [title.get(P7.VARIANT, "# Pipeline 7 auto-report (plan phases P1 gates + P2 screen)"), "",
         f"Rules: `{prereg.get(P7.VARIANT, 'PIPELINE7_PREREG.md')}`. " + " Selection data only: train `tune_train`, evaluate `eval_val`. "
         f"Seed = unit; CIs = 95% percentile bootstrap over seeds ({len(P7.SEEDS)} seeds).", ""]
    g = dec.get("gates", {})
    if g:
        L += ["## Admission gates", "",
              "| layout | global oracle | own-state est. | G1 | G2 | VDN val | VDN-priv val | priv − VDN | G3 | G4 | pass |",
              "|---|---:|---:|---|---|---|---|---:|---|---|---|"]
        for lay, r in g.items():
            o = r.get("oracle") or {}
            f = lambda x: "–" if x is None else f"{x:.3f}"
            L.append(f"| {lay} | {f(o.get('global'))} | {f(o.get('own_state_est'))} | {r['G1']} | {r['G2']} | "
                     f"{cell(r['vdn_val'])} | {cell(r['vdn_priv_val'])} | {f(r.get('G3_gain'))} | "
                     f"{r['G3']} | {r['G4']} | **{r['pass']}** |")
        L += ["", f"Gated layouts (screen order): {dec.get('gated_layouts') or 'none: stop rule 1'}", ""]
    scr = dec.get("gated_layouts") or dec.get("exploratory_layouts", [])
    tag = "" if dec.get("gated_layouts") else " (EXPLORATORY: no layout passed the gates; not a pre-registered selection)"
    for lay in scr:
        root = os.path.join(OUT, "S", lay)
        L += [f"## P2 screen on {lay} (eval_val){tag}", "",
              "| arm | val SR | Master z − zero z | zero z SR | random z SR |", "|---|---|---|---|---|"]
        for arm in P7.SCREEN_ARMS:
            v = P7.arm_vals(lay, arm)
            z0 = P7.per_seed(root, arm, "probe_val_zero")
            zr = P7.per_seed(root, arm, "probe_val_random")
            n = min(len(v), len(z0))
            dz = cell(list(np.asarray(v[:n]) - np.asarray(z0[:n]))) if n else "–"
            L.append(f"| {arm} | {cell(v)} | {dz} | {cell(z0)} | {cell(zr)} |")
        sel = dec.get("P2", {}).get(lay, {})
        L += ["", f"Selection (pre-registered rule): qualifying {sel.get('qualifying', [])}; "
                  f"**selected: {sel.get('selected') or 'none: stop rule 2'}**", ""]
    if scr:
        lay = scr[0]
        L += [f"## Sensing radius on {lay} (VDN, eval_val){tag}", "", "| radius | val SR |", "|---|---|"]
        L.append(f"| own state (0 m) | {cell(P7.arm_vals(lay, 'vdn'))} |")
        for r in P7.SENSE_RADII:
            L.append(f"| {r} m | {cell(P7.per_seed(os.path.join(OUT, 'K', lay), f'vdn_r{r}'))} |")
        L.append(f"| ∞ (privileged) | {cell(P7.arm_vals(lay, 'vdn_priv'))} |")
        L.append("")
    log = os.path.join(OUT, "pipeline.log")
    if os.path.exists(log):
        bad = [x.strip() for x in open(log) if "FAIL" in x or "skip (deadline)" in x or "crashed" in x]
        L += ["## Failures / deadline skips", ""] + ([f"- `{b}`" for b in bad] or ["none"]) + [""]
    open(os.path.join(REP, {"ego": "REPORT_P8.md", "egof": "REPORT_P9.md"}.get(P7.VARIANT, "REPORT_P7.md")), "w").write("\n".join(L) + "\n")
    print("wrote", REP)


if __name__ == "__main__":
    main()
