"""Read-out for HT0-HT2 (docs/reports/2026-12-22/2026-12-22-preregistration.md, run 2).

  python scripts/analysis/2026-12-22-template-holdout-analyse.py

Success on templates never seen in training (eval_loto_f<k>), on auc_held (mean over the 2k / 4k / 8k / 12k models) and
held_12k, for q_both - QMIX and q_both - zero control. Fixed n: 5 seeds per fold and arm, read once. Statistic: mean over
the 3 folds of the within-fold difference. One-sided bootstrap resampling seeds within fold and arm; Holm over the 4 tests,
alpha 0.025. Descriptive: per fold, and success on trained templates (from eval_all, which repeats the held-out episodes).
"""
import json
import os
import sys

import numpy as np

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
sys.path.insert(0, os.path.join(R, "scripts", "nightly"))
from ss_confirm import holm, per_seed  # noqa: E402

ARMS, ENDPOINTS, ALPHA = ("q_both", "qmix", "qb_zero"), ("auc_held", "held_12k"), 0.025


def strat_boot(a, b, B=20000, seed=0):
    """a, b: (folds, seeds). Returns (diff, lo, hi, one-sided p) as ss_confirm.boot, stratified by fold."""
    rng = np.random.default_rng(seed)

    def means(x):
        return np.mean([rng.choice(row, (B, len(row))).mean(1) for row in x], axis=0)
    d = means(a) - means(b)
    return float(a.mean() - b.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d <= 0).mean())


def main():
    data = {(a, e): [] for a in ARMS for e in ENDPOINTS + ("seen_12k",)}
    for k in range(3):
        plan = json.load(open(os.path.join(R, f"docs/reports/2026-12-22/2026-12-22-HT{k}-template-holdout.json")))
        n_all, n_held = (sum(1 for _ in open(os.path.join(R, "eval_manifests/SC10RW", f"eval_{s}.csv"))) - 1
                         for s in ("all", f"loto_f{k}"))
        for a in ARMS:
            out = os.path.join(R, "results/SS", plan["round"])
            held, every = plan["evals"].split(",")
            v = {sp: per_seed(out, a, sp, plan["seeds"]) for sp in
                 [f"{held}_s{e}" for e in plan["snapshot_at"]] + [held, every]}
            missing = [s for s in plan["seeds"] if any(f"seed_{s}" not in x for x in v.values())]
            if missing:
                sys.exit(f"{plan['round']}/{a}: seeds without complete results: {missing}")
            arr = {sp: np.array([x[f"seed_{s}"] for s in plan["seeds"]]) for sp, x in v.items()}
            data[a, "held_12k"].append(arr[held])
            data[a, "auc_held"].append(np.mean([arr[sp] for sp in v if sp != every], axis=0))
            data[a, "seen_12k"].append((n_all * arr[every] - n_held * arr[held]) / (n_all - n_held))
    data = {k: np.array(v) for k, v in data.items()}
    tests = [(b, e) for b in ("qmix", "qb_zero") for e in ENDPOINTS]
    out = [strat_boot(data["q_both", e], data[b, e]) for b, e in tests]
    adj = holm([o[3] for o in out])
    res = {"alpha": ALPHA, "tests": {}, "means": {f"{a}/{e}": x.mean(1).tolist() for (a, e), x in data.items()}}
    lines = ["# HT0-HT2 (SC10RW): success on templates held out of training, 3 folds x 5 seeds", "",
             "| MAPS vs | endpoint | MAPS | other | MAPS − other [95% CI] | p | p Holm | significant? |",
             "|---|---|---:|---:|---|---:|---:|---|"]
    for (b, e), (d, lo, hi, p), ph in zip(tests, out, adj):
        res["tests"][f"{b}/{e}"] = {"diff": d, "lo": lo, "hi": hi, "p": p, "p_holm": ph, "sig": ph < ALPHA}
        lines.append(f"| {b} | {e} | {data['q_both', e].mean():.3f} | {data[b, e].mean():.3f} | "
                     f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}] | {p:.4f} | {ph:.4f} | {'yes' if ph < ALPHA else 'no'} |")
    lines += ["", "Descriptive, 12k model:", "", "| arm | trained templates | held-out templates | held-out by fold |",
              "|---|---:|---:|---|"]
    for a in ARMS:
        h = data[a, "held_12k"]
        lines.append(f"| {a} | {data[a, 'seen_12k'].mean():.3f} | {h.mean():.3f} | "
                     f"{' / '.join(f'{x:.3f}' for x in h.mean(1))} |")
    od = os.path.join(R, "results/SS/HT")
    os.makedirs(od, exist_ok=True)
    json.dump(res, open(os.path.join(od, "ht.json"), "w"), indent=1)
    open(os.path.join(od, "ht.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
