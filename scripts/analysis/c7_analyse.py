"""C7 read-out (pre-registered 2026-12-13, SS_PLAN C7).

  python scripts/analysis/c7_analyse.py --look 5

Primary: auc_id = per-seed mean eval_id SR over checkpoints 2000/4000/8000/12000; q_both - qmix, seed bootstrap,
one-sided p; significant at p < alpha_one_sided[look] (0.005 at n = 10 and 20, 0.025 at n = 30). Single baseline, so Holm
is the identity. Secondary: eval_id SR at 12000 and at each snapshot (descriptive). Robustness family (n = 30 only): noise2, noise5, jit60, Holm over the 3, alpha 0.025. Writes results/SS/C7/c7_look<n>.{json,md}.
"""
import argparse
import json
import os
import sys

import numpy as np

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
sys.path.insert(0, os.path.join(R, "scripts", "nightly"))
from ss_confirm import boot, holm, per_seed  # noqa: E402

PLAN = os.path.join(R, "docs/reports/2026-12-04/ss/C7.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--look", type=int, required=True)
    ap.add_argument("--plan", default=PLAN, help="C7.json (default) or C8.json (same design, SC12RW)")
    a = ap.parse_args()
    plan = json.load(open(a.plan))
    out = os.path.join(R, "results/SS", plan["round"])
    os.makedirs(out, exist_ok=True)
    seeds = plan["seeds"][:a.look]
    alpha = plan["alpha_one_sided"][str(a.look)]
    cps = [f"id_s{e}" for e in plan["snapshot_at"]] + ["id"]
    res = {"look_n": a.look, "seeds": seeds, "alpha": alpha, "arms": {}, "vs": {}}
    curves = {}
    for arm in plan["arms"]:
        per = {sp: per_seed(out, arm, sp, seeds) for sp in cps}
        common = sorted(set.intersection(*[set(v) for v in per.values()])) if per else []
        auc = {s: float(np.mean([per[sp][s] for sp in cps])) for s in common}
        curves[arm] = {sp: (float(np.mean(list(v.values()))) if v else None) for sp, v in per.items()}
        res["arms"][arm] = {"auc_mean": float(np.mean(list(auc.values()))) if auc else None, "n": len(auc),
                            "curve": curves[arm], "auc_per_seed": auc}
    lines = [f"# {plan['round']} sample-efficiency round ({plan['layout']}) — look n={a.look}, alpha {alpha}", "",
             "## Primary: eval_id SR averaged over 2k/4k/8k/12k (area under the curve)", "",
             "| arm | AUC (n) | 2k | 4k | 8k | 12k |", "|---|---:|---:|---:|---:|---:|"]
    for arm, r in res["arms"].items():
        c = r["curve"]
        f = lambda x: "–" if x is None else f"{x:.3f}"  # noqa: E731
        lines.append(f"| {arm} | {f(r['auc_mean'])} ({r['n']}) | " + " | ".join(f(c[sp]) for sp in cps) + " |")
    P = res["arms"]["q_both"]["auc_per_seed"]
    lines += ["", "| contrast | diff [95% CI] | p one-sided | sig |", "|---|---|---:|---|"]
    for b in plan["baselines"] + plan["references"]:
        B = res["arms"][b]["auc_per_seed"]
        if P and B:
            d, lo, hi, p = boot(list(P.values()), list(B.values()))
            sig = ("yes" if p < alpha else "no") if b in plan["baselines"] else "ref"
            res["vs"][f"auc:{b}"] = {"diff": d, "lo": lo, "hi": hi, "p": p, "sig": sig}
            lines.append(f"| AUC q_both − {b} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {p:.4f} | {sig} |")
    lines += ["", "## Secondary: eval_id SR at 12k (C4's endpoint, fresh seeds)", "",
              "| contrast | diff [95% CI] | p one-sided |", "|---|---|---:|"]
    p12 = per_seed(out, "q_both", "id", seeds)
    for b in plan["baselines"] + plan["references"]:
        b12 = per_seed(out, b, "id", seeds)
        if p12 and b12:
            d, lo, hi, p = boot(list(p12.values()), list(b12.values()))
            res["vs"][f"id12k:{b}"] = {"diff": d, "lo": lo, "hi": hi, "p": p}
            lines.append(f"| q_both − {b} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {p:.4f} |")
    if a.look == len(plan["seeds"]) and plan.get("shift_evals"):
        lines += ["", "## Robustness family (12k model, eval_id; Holm over 3, alpha 0.025)", "",
                  "| shift | q_both | qmix | diff [95% CI] | p | p Holm | sig |", "|---|---:|---:|---|---:|---:|---|"]
        sh, rows = list(plan["shift_evals"]), []
        for s in sh:
            x, y = per_seed(out, "q_both", s, seeds), per_seed(out, "qmix", s, seeds)
            rows.append((s, x, y, boot(list(x.values()), list(y.values())) if x and y else None))
        ok = [r for r in rows if r[3]]
        for r, ph in zip(ok, holm([r[3][3] for r in ok])):
            s, x, y, (d, lo, hi, p) = r
            res["vs"][f"shift:{s}"] = {"diff": d, "lo": lo, "hi": hi, "p": p, "p_holm": ph, "sig": ph < 0.025}
            lines.append(f"| {s} | {np.mean(list(x.values())):.3f} | {np.mean(list(y.values())):.3f} | "
                         f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {p:.4f} | {ph:.4f} | {'yes' if ph < 0.025 else 'no'} |")
    if a.look == len(plan["seeds"]) and plan.get("secondary_baselines"):
        lines += ["", "## Secondary: CommNet / TarMAC (Holm over the 2 per endpoint, alpha 0.025)", "",
                  "| endpoint | contrast | diff [95% CI] | p | p Holm | sig |", "|---|---|---|---:|---:|---|"]
        for ep, get in (("auc_id", lambda arm: res["arms"][arm]["auc_per_seed"]),
                        ("id 12k", lambda arm: per_seed(out, arm, "id", seeds))):
            rows = [(b, boot(list(get("q_both").values()), list(get(b).values())))
                    for b in plan["secondary_baselines"] if get("q_both") and get(b)]
            for (b, (d, lo, hi, p)), ph in zip(rows, holm([r[1][3] for r in rows])):
                res["vs"][f"{ep}:{b}"] = {"diff": d, "lo": lo, "hi": hi, "p": p, "p_holm": ph, "sig": ph < 0.025}
                lines.append(f"| {ep} | q_both − {b} | {d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {p:.4f} | {ph:.4f} | "
                             f"{'yes' if ph < 0.025 else 'no'} |")
    json.dump(res, open(os.path.join(out, f"{plan['round'].lower()}_look{a.look}.json"), "w"), indent=2)
    open(os.path.join(out, f"{plan['round'].lower()}_look{a.look}.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
