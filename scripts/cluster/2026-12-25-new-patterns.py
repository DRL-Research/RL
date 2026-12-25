"""Round NP: finished models on traffic patterns that no model was trained or tuned on (evaluation only).

  python scripts/cluster/2026-12-25-new-patterns.py --list        number of tasks, and any missing model
  python scripts/cluster/2026-12-25-new-patterns.py --task K      one group of models (skips finished ones)
  python scripts/cluster/2026-12-25-new-patterns.py --read        tests and tables (refuses while evaluations are missing)

Plan: docs/reports/2026-12-25/2026-12-25-preregistration-scheduler-new-patterns.md
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
OUT = os.path.join(R, "results/SS/NP")
P = os.path.expanduser(os.environ.get("MAPS_CLONES", "~/projects"))
PER_TASK = 6
LIGHT = ("vdn", "mappo", "ippo", "central_ppo")
# later MAPS seeds with the main settings (arm d8 of the rounds on message size)
DS = {n: json.load(open(os.path.join(R, f"docs/reports/2026-12-24/2026-12-24-DS{n}C.json")))["arm_seeds"]["d8"] for n in ("10", "12")}
# cars -> [(method, folder of the round, seeds)]: every final model that exists for the main comparison
MODELS = {
    8: [("q_both", "RL-seq/results/SS/C9", range(120, 130)), ("zero", "RL-cz/results/SS/CZ8/qb_zero", range(340, 350))]
       + [(m, "RL-r1/results/SS/BL8", range(610, 625)) for m in ("qmix", "commnet")]
       + [(m, "RL-seq/results/SS/C9", range(120, 125)) for m in ("qmix", "commnet", "tarmac", *LIGHT)],
    10: [(m, "RL-qx/results/SS/C7", range(70, 100)) for m in ("q_both", "qmix", "commnet", "tarmac")]
        + [("q_both", "RL-ds/results/SS/DS10C/d8", DS["10"])]
        + [("zero", "RL-cz/results/SS/CZ10/qb_zero", range(300, 320))] + [(m, "RL-seq/results/SS/C7f", range(70, 75)) for m in LIGHT],
    12: [(m, "RL-c8/results/SS/C8", range(100, 120)) for m in ("q_both", "qmix")]
        + [("q_both", "RL-ds/results/SS/DS12C/d8", DS["12"])]
        + [("zero", "RL-cz/results/SS/CZ12/qb_zero", range(320, 330))]
        + [(m, "RL-seq/results/SS/C8f", range(100, 105)) for m in ("commnet", "tarmac", *LIGHT)],
}


def models():
    out = []
    for n, groups in MODELS.items():
        for m, folder, seeds in groups:
            d = os.path.join(P, folder) if m == "zero" or folder.endswith("/d8") else os.path.join(P, folder, m)
            out += [(n, m, s, os.path.join(d, f"seed_{s}")) for s in seeds]
    return out


def tasks():
    ms = models()
    return [ms[i:i + PER_TASK] for i in range(0, len(ms), PER_TASK)]


def folder(n, m, s):
    return os.path.join(OUT, str(n), m, f"seed_{s}")


def evaluate(t):
    n, m, s, run = t
    out = folder(n, m, s)
    if os.path.exists(os.path.join(out, "DONE")):
        return 0
    env = {**os.environ, "MAPS_N_CTRL": str(n), "MAPS_N_SLOTS": str(n), "MAPS_POS_RANGE": "200", "MAPS_VEL_RANGE": "30",
           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    return subprocess.call([sys.executable, os.path.join(R, "scripts/eval_job.py"), "--run", run, "--manifest",
                            os.path.join(R, f"eval_manifests/SC{n}NRW/eval_all.csv"), "--out", out], env=env, cwd=R)


def compare(a, b, rng, B=100000):
    """a, b: seeds x templates success. One-sided seed bootstrap and Welch; the interval that also resamples templates."""
    x, y = a.mean(1), b.mean(1)
    d = rng.choice(x, (B, len(x))).mean(1) - rng.choice(y, (B, len(y))).mean(1)
    h = []
    for _ in range(4000):
        t = rng.integers(a.shape[1], size=a.shape[1])
        h.append(x_mean(a, t, rng) - x_mean(b, t, rng))
    return dict(a=float(x.mean()), b=float(y.mean()), na=len(x), nb=len(y), diff=float(x.mean() - y.mean()),
                lo=float(np.quantile(d, .025)), hi=float(np.quantile(d, .975)), p_boot=float((d <= 0).mean()),
                p_welch=float(stats.ttest_ind(x, y, equal_var=False, alternative="greater").pvalue),
                hlo=float(np.quantile(h, .025)), hhi=float(np.quantile(h, .975)))


def x_mean(a, t, rng):
    return a[rng.integers(len(a), size=len(a))][:, t].mean()


def holm(ps):
    out, top = [0.0] * len(ps), 0.0
    for i, k in enumerate(np.argsort(ps)):
        top = max(top, min(1.0, ps[k] * (len(ps) - i)))
        out[k] = top
    return out


def read():
    ms = models()
    miss = [folder(n, m, s) for n, m, s, _ in ms if not os.path.exists(os.path.join(folder(n, m, s), "DONE"))]
    if miss:
        sys.exit(f"{len(miss)} evaluations missing, first: {miss[0]}")
    S, rng = {}, np.random.default_rng(0)
    for n, m, s, _ in ms:
        e = pd.read_csv(os.path.join(folder(n, m, s), "episodes.csv"))
        S.setdefault((n, m), []).append(e.groupby(e.scenario_id.str.split(":").str[1]).success.mean().sort_index().to_numpy())
    S = {k: np.array(v) for k, v in S.items()}
    fam = {"primary: MAPS vs QMIX": [(n, "qmix") for n in MODELS], "message: MAPS vs zero control": [(n, "zero") for n in MODELS]}
    fam.update({f"other baselines, {n} cars": [(n, m) for k, m in S if k == n and m not in ("q_both", "qmix", "zero")] for n in MODELS})
    lines, res = ["# NP: final models on unseen traffic patterns", ""], {}
    for name, tests in fam.items():
        rs = [compare(S[n, "q_both"], S[n, m], rng) for n, m in tests]
        for r, pb, pw in zip(rs, holm([r["p_boot"] for r in rs]), holm([r["p_welch"] for r in rs])):
            r.update(holm_boot=pb, holm_welch=pw, significant=bool(pb < .025 and pw < .025))
        lines += [f"## {name}", "", "| cars | against | MAPS (seeds) | other (seeds) | difference [95% CI, seeds] | [seeds and patterns] | "
                  "p Holm bootstrap | p Holm Welch | significant? |", "|---|---|---:|---:|---|---|---:|---:|---|"]
        for (n, m), r in zip(tests, rs):
            res[f"{n}/{m}"] = r
            lines.append(f"| {n} | {m} | {100 * r['a']:.1f} ({r['na']}) | {100 * r['b']:.1f} ({r['nb']}) | {100 * r['diff']:+.1f} "
                         f"[{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}] | [{100 * r['hlo']:+.1f}, {100 * r['hhi']:+.1f}] | {r['holm_boot']:.4f} | "
                         f"{r['holm_welch']:.4f} | {'yes' if r['significant'] else 'no'} |")
        lines.append("")
    json.dump(res, open(os.path.join(OUT, "NP.json"), "w"), indent=1)
    open(os.path.join(OUT, "NP.md"), "w").write("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", type=int)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--read", action="store_true")
    a = ap.parse_args()
    if a.list:
        for t in models():
            if not os.path.exists(os.path.join(t[3], "model.pt")):
                print("missing", t[3], file=sys.stderr)
        print(len(tasks()))
    elif a.read:
        read()
    else:
        with ThreadPoolExecutor(a.workers) as ex:
            sys.exit(max(ex.map(evaluate, tasks()[a.task])))


if __name__ == "__main__":
    main()
