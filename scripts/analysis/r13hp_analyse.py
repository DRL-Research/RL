"""R13hp analysis (pre-registered 2026-12-14; endpoint in docs/reports/2026-12-04/ss/R13hp.json).

python scripts/analysis/r13hp_analyse.py   -> results/SS/R13hp/analysis.json, tables.md
Primary: d_c = mean eval_id SR over seeds (q_both) - same (QMIX) for each of the 12 drawn configs;
statistic = mean_c d_c; one-sided bootstrap over configs (10000 resamples, rng seed 0), p = P(mean <= 0);
alpha 0.025, fixed n. A config enters only when both methods have every plan seed (no partial configs).
Everything else is descriptive.
"""
import json
import os
import sys

import numpy as np

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(R, "scripts", "nightly"))
PLAN = os.path.join(R, "docs/reports/2026-12-04/ss/R13hp.json")
OUT = os.path.join(R, "results/SS/R13hp")


def sr(arm, seed, split):
    f = os.path.join(OUT, arm, f"seed_{seed}", "sr.json")
    if not os.path.exists(f):
        return None
    return json.load(open(f)).get(split)


def arrival(arm, seed):
    f = os.path.join(OUT, arm, f"seed_{seed}", "summary.json")
    return json.load(open(f)).get("arrival_rate_avg_pct") if os.path.exists(f) else None


def boot_p(d, B=10000):
    rng = np.random.default_rng(0)
    d = np.asarray(d)
    m = d[rng.integers(len(d), size=(B, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975)), float((m <= 0).mean())


def iqm(x):
    x = np.sort(np.asarray(x))
    n = len(x)
    return float(x[n // 4: n - n // 4].mean()) if n >= 4 else float(x.mean())


def main():
    plan = json.load(open(PLAN))
    seeds, K = plan["seeds"], plan["sampling"]["K"]
    res, lines = {"splits": {}}, ["# R13hp: q_both vs QMIX under random tuning (SC10RW, 12 shared draws, seeds 200-201)", ""]
    for sp in ("id", "all", "val"):
        rows, d = [], []
        runs = {"qb": [], "qx": []}
        for i in range(K):
            v = {m: [sr(f"hp{i:02d}_{m}", s, sp) for s in seeds] for m in ("qb", "qx")}
            done = all(x is not None for m in v for x in v[m])
            for m in v:
                runs[m] += [x for x in v[m] if x is not None]
            if done:
                d.append(np.mean(v["qb"]) - np.mean(v["qx"]))
            rows.append((i, v, done))
        r = {"n_configs": len(d), "runs": {m: len(runs[m]) for m in runs}}
        if d:
            r["diff"], r["lo"], r["hi"], r["p"] = boot_p(d)
            r["sig"] = bool(sp == "id" and len(d) == K and r["p"] < 0.025)
        for m in runs:
            if runs[m]:
                x = np.asarray(runs[m])
                r[m] = {"mean": float(x.mean()), "median": float(np.median(x)), "iqm": iqm(x),
                        "frac_below_0.80": float((x < 0.80).mean())}
        res["splits"][sp] = r
        tag = "primary" if sp == "id" else "descriptive"
        lines += [f"## eval_{sp} ({tag})", ""]
        if d:
            lines.append(f"Configs complete: {len(d)}/{K}. Mean config-paired diff {r['diff']:+.3f} "
                         f"[{r['lo']:+.3f}, {r['hi']:+.3f}], bootstrap p one-sided {r['p']:.4f}"
                         + (f", significant at 0.025: {'yes' if r['sig'] else 'no'}" if sp == "id" else "") + ".")
        lines += ["", "| config | q_both | QMIX | diff |", "|---|---:|---:|---:|"]
        for i, v, done in rows:
            f = lambda xs: "–" if any(x is None for x in xs) else f"{np.mean(xs):.3f}"
            dd = f"{np.mean(v['qb']) - np.mean(v['qx']):+.3f}" if done else "–"
            lines.append(f"| hp{i:02d} | {f(v['qb'])} | {f(v['qx'])} | {dd} |")
        for m, name in (("qb", "q_both"), ("qx", "QMIX")):
            if m in r:
                lines.append(f"\n{name}: runs {r['runs'][m]}, mean {r[m]['mean']:.3f}, median {r[m]['median']:.3f}, "
                             f"IQM {r[m]['iqm']:.3f}, share below 0.80 {r[m]['frac_below_0.80']:.2f}")
        lines.append("")
    arr = {m: [a for i in range(K) for s in seeds if (a := arrival(f"hp{i:02d}_{m}", s)) is not None] for m in ("qb", "qx")}
    res["train_arrival_avg_pct"] = {m: (float(np.mean(v)) if v else None) for m, v in arr.items()}
    lines.append(f"Training arrival (mean of arrival_rate_avg_pct, descriptive): q_both {res['train_arrival_avg_pct']['qb']}, "
                 f"QMIX {res['train_arrival_avg_pct']['qx']}")
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "analysis.json"), "w"), indent=2)
    open(os.path.join(OUT, "tables.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
