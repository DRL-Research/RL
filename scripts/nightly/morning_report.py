"""
Morning report (runbook §2.7): queue status + seed-level results tables.

  python scripts/nightly/morning_report.py [--date 2026-11-28] [--results results]

Writes docs/reports/<date>.md. Results are aggregated with the TRAINING SEED as
the unit: each seed contributes one success rate per (experiment, job, eval
split, arm); the CI is a t-interval for n ≥ 8 seeds, otherwise a percentile
bootstrap over seeds (10k resamples).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd
from scipy import stats

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))


def seed_ci(x: np.ndarray, rng=np.random.default_rng(0)) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float("nan"), float("nan")
    if len(x) >= 8:
        h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        return x.mean() - h, x.mean() + h
    boots = rng.choice(x, size=(10_000, len(x)), replace=True).mean(axis=1)
    return tuple(np.percentile(boots, [2.5, 97.5]))


def collect(results_root: str) -> pd.DataFrame:
    rows = []
    for path in glob.glob(os.path.join(results_root, "**", "eval.csv"), recursive=True):
        ev_dir = os.path.dirname(path)
        run_dir = os.path.dirname(ev_dir)
        rel = os.path.relpath(run_dir, results_root).split(os.sep)
        if len(rel) < 2 or not rel[-1].startswith("seed_"):
            continue
        e = pd.read_csv(path).iloc[0].to_dict()
        rows.append({"exp": rel[0], "job": "/".join(rel[1:-1]), "seed": rel[-1][5:],
                     "eval": os.path.basename(ev_dir), **e})
    return pd.DataFrame(rows)


def results_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No evaluated runs yet._\n"
    out = ["| exp | job | eval | n seeds | SR mean [95% CI] | collision | timeout | censored TT |",
           "|---|---|---|---:|---|---:|---:|---:|"]
    for (exp, job, ev), g in df.groupby(["exp", "job", "eval"]):
        sr = g.success_rate.to_numpy()
        lo, hi = seed_ci(sr)
        ci = f"{sr.mean():.3f} [{lo:.3f}, {hi:.3f}]" if len(sr) > 1 else f"{sr.mean():.3f}"
        out.append(f"| {exp} | {job} | {ev} | {len(g)} | {ci} | {g.collision_rate.mean():.3f} | "
                   f"{g.timeout_rate.mean():.3f} | {g.censored_travel_time.mean():.1f} |")
    return "\n".join(out) + "\n"


def status_table(results_root: str) -> tuple[str, list[dict]]:
    sts = [json.load(open(p)) for p in glob.glob(os.path.join(results_root, "**", "status.json"), recursive=True)]
    if not sts:
        return "_No scheduler status files._\n", []
    c = pd.Series([s.get("status", "?") for s in sts]).value_counts()
    hours = sum(float(s.get("hours", 0) or 0) for s in sts)
    lines = ["| status | jobs |", "|---|---:|"] + [f"| {k} | {v} |" for k, v in c.items()]
    lines.append(f"\nCore-hours recorded: {hours:.2f}\n")
    failures = [s for s in sts if str(s.get("status", "")).startswith("failed")]
    return "\n".join(lines) + "\n", failures


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--date", default=time.strftime("%Y-%m-%d"))
    p.add_argument("--results", default=os.path.join(_REPO, "results"))
    p.add_argument("--out-dir", default=os.path.join(_REPO, "docs", "reports"))
    a = p.parse_args()
    df = collect(a.results)
    st, failures = status_table(a.results)
    md = [f"# Morning report {a.date}", "", "## Queue status", "", st, "## Results (seed = unit)", "",
          results_table(df)]
    md += ["## Failures", ""]
    md += [f"- `{f['key']}` rc={f.get('rc')} — {f.get('last_line', '')}" for f in failures] or ["_None._"]
    md += ["", "## Gates", "", "_Evaluate §4 gates by hand from the table above; the agent reports, the human decides._", ""]
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, f"{a.date}.md")
    open(path, "w").write("\n".join(md))
    print(path)


if __name__ == "__main__":
    main()
