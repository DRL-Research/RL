"""R12sym screen read-out and the pre-registered pick of C7's arms.

  python scripts/analysis/r12_pick.py [--fill-c7]

Per arm: eval_val SR mean over seeds 0-2 (sr.json, else eval_val_trained/eval.csv). Per method (prefix qb_ =
q_both, qx_ = QMIX): the winner is the highest mean among its configs; ties go to <prefix>base. Sanity gate:
qb_base mean must be >= 0.85 (R8 Mac 0.923); below it C7 is paused and the gate is reported.
Writes results/SS/R12sym/{tables.md,winners.json}; --fill-c7 writes the winners' flags into C7.json.
"""
import argparse
import json
import os

import pandas as pd

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
PLAN = os.path.join(R, "docs/reports/2026-12-04/ss/R12sym.json")
C7 = os.path.join(R, "docs/reports/2026-12-04/ss/C7.json")
OUT = os.path.join(R, "results/SS/R12sym")
GATE = 0.85


def sr(d):
    p = os.path.join(d, "sr.json")
    if os.path.exists(p):
        v = json.load(open(p)).get("val")
        if v is not None:
            return float(v)
    p = os.path.join(d, "eval_val_trained", "eval.csv")
    return float(pd.read_csv(p)["success_rate"].iloc[0]) if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fill-c7", action="store_true")
    ap.add_argument("--override-gate", metavar="REASON",
                    help="fill C7 although the sanity gate failed; REASON is recorded in C7.json (disclosed deviation)")
    a = ap.parse_args()
    plan = json.load(open(PLAN))
    rows = {}
    for arm in plan["arms"]:
        v = [sr(os.path.join(OUT, arm, f"seed_{s}")) for s in plan["seeds"]]
        rows[arm] = [x for x in v if x is not None]
    lines = ["# R12sym (val, seeds 0-2) symmetric tuning screen", "", "| arm | val SR | n | seeds |", "|---|---:|---:|---|"]
    win, complete = {}, True
    for pre in ("qb", "qx"):
        arms = [x for x in plan["arms"] if x.startswith(pre + "_")]
        for x in arms:
            v = rows[x]
            complete &= len(v) == len(plan["seeds"])
            lines.append(f"| {x} | {(sum(v) / len(v)) if v else float('nan'):.3f} | {len(v)} | "
                         f"{' '.join(f'{y:.3f}' for y in v)} |")
        means = {x: sum(rows[x]) / len(rows[x]) for x in arms if rows[x]}
        best = max(means.values()) if means else None
        tied = [x for x in arms if means.get(x) == best]
        win[pre] = (pre + "_base") if (pre + "_base") in tied else (tied[0] if tied else None)
    base = rows.get("qb_base") or []
    gate_ok = bool(base) and sum(base) / len(base) >= GATE
    res = {"complete": complete, "winners": win, "flags": {k: plan["arms"][v] for k, v in win.items() if v},
           "gate_qb_base_mean": (sum(base) / len(base)) if base else None, "gate_threshold": GATE, "gate_ok": gate_ok}
    lines += ["", f"Winners: q_both -> {win['qb']}, QMIX -> {win['qx']}. "
              f"Sanity gate (qb_base >= {GATE}): {'pass' if gate_ok else 'FAIL'}. Complete: {complete}."]
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "winners.json"), "w"), indent=2)
    open(os.path.join(OUT, "tables.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if a.fill_c7:
        if not complete or not (gate_ok or a.override_gate):
            raise SystemExit("not filling C7: screen incomplete or sanity gate failed")
        c7 = json.load(open(C7))
        c7["arms"]["q_both"], c7["arms"]["qmix"] = res["flags"]["qb"], res["flags"]["qx"]
        c7["arms_picked"] = {"q_both": win["qb"], "qmix": win["qx"], "by": "scripts/analysis/r12_pick.py"}
        if not gate_ok:
            c7["gate_override"] = {"qb_base_mean": res["gate_qb_base_mean"], "threshold": GATE,
                                   "reason": a.override_gate}
        json.dump(c7, open(C7, "w"), indent=1)
        print("C7.json arms filled")


if __name__ == "__main__":
    main()
