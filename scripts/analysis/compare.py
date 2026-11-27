"""
WP-S statistics: compare methods / arms from eval episodes (runbook WP-S, I2/I3/I15).

  python scripts/analysis/compare.py --results results/WPM --eval eval_all_trained \\
      --reference maps --out docs/reports/WPM_stats.md

Unit of analysis is the TRAINING SEED. For each method:
  * SR, collision, timeout (sum to 1), censored travel time, joint-solved travel time,
    each with a 95% CI over seeds (t for n ≥ 8, percentile bootstrap otherwise);
For each method vs the reference:
  * paired difference in SR with a two-level hierarchical bootstrap: resample
    seeds (per method, independently — training seeds are not paired), then
    resample scenarios (shared across methods — the manifest IS paired);
  * two-sided bootstrap p-value, Holm-corrected across all comparisons in the table.
Episodes inside a (seed, scenario) cell are never treated as independent draws.
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

B = 10_000


def load(results: str, eval_name: str) -> pd.DataFrame:
    frames = []
    for path in glob.glob(os.path.join(results, "**", eval_name, "episodes.csv"), recursive=True):
        run = os.path.dirname(os.path.dirname(path))
        rel = os.path.relpath(run, results).split(os.sep)
        df = pd.read_csv(path)
        df["method"] = "/".join(rel[:-1]) or "run"
        df["seed"] = rel[-1]
        frames.append(df)
    if not frames:
        raise SystemExit(f"no {eval_name}/episodes.csv under {results}")
    return pd.concat(frames, ignore_index=True)


def ci(x: np.ndarray, rng) -> tuple[float, float]:
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan, np.nan
    if len(x) >= 8:
        h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        return x.mean() - h, x.mean() + h
    return tuple(np.percentile(rng.choice(x, (B, len(x))).mean(1), [2.5, 97.5]))


def seed_scenario_matrix(df: pd.DataFrame, metric: str, scenarios: list[str]) -> np.ndarray:
    """(n_seeds, n_scenarios) mean of `metric` per cell (reps collapsed)."""
    m = df.groupby(["seed", "scenario_id"])[metric].mean().unstack("scenario_id")
    return m.reindex(columns=scenarios).to_numpy(float)


def hier_boot_diff(a: np.ndarray, b: np.ndarray, rng) -> tuple[float, float, float, float]:
    """a, b: (seeds, scenarios). Returns (diff, lo, hi, p_two_sided)."""
    obs = np.nanmean(a) - np.nanmean(b)
    n_sc = a.shape[1]
    diffs = np.empty(B)
    for k in range(B):
        sc = rng.integers(0, n_sc, n_sc)
        sa = rng.integers(0, a.shape[0], a.shape[0])
        sb = rng.integers(0, b.shape[0], b.shape[0])
        diffs[k] = np.nanmean(a[np.ix_(sa, sc)]) - np.nanmean(b[np.ix_(sb, sc)])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # p-value: how often the bootstrap distribution, centred at 0, is as extreme as obs
    p = float(np.mean(np.abs(diffs - diffs.mean()) >= abs(obs)))
    return obs, lo, hi, max(p, 1.0 / B)


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj.tolist()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--eval", default="eval_all_trained", help="eval subdir name inside each run dir")
    ap.add_argument("--reference", default="", help="method name to compare against (default: best SR)")
    ap.add_argument("--out", default="")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    df = load(a.results, a.eval)
    scen = sorted(df.scenario_id.unique())
    per_seed = df.groupby(["method", "seed"]).agg(
        sr=("success", "mean"), col=("collision", "mean"), to=("timeout", "mean"),
        ctt=("censored_travel_time", "mean")).reset_index()
    js = df[df.success == 1].groupby(["method", "seed"]).time_all_arrived.mean().rename("jtt")
    per_seed = per_seed.merge(js, on=["method", "seed"], how="left")

    lines = ["| method | n seeds | SR [95% CI] | collision | timeout | censored TT | joint-solved TT* |",
             "|---|---:|---|---:|---:|---:|---:|"]
    summary = []
    for m, g in per_seed.groupby("method"):
        lo, hi = ci(g.sr, rng)
        summary.append((m, g.sr.mean()))
        lines.append(f"| {m} | {len(g)} | {g.sr.mean():.3f} [{lo:.3f}, {hi:.3f}] | {g.col.mean():.3f} | "
                     f"{g.to.mean():.3f} | {g.ctt.mean():.2f} | {g.jtt.mean():.2f} |")
    ref = a.reference or max(summary, key=lambda t: t[1])[0]
    lines += ["", "*joint-solved TT is over each method's own successes; compare only with censored TT.", "",
              f"Paired hierarchical bootstrap vs **{ref}** (B={B}; seeds resampled per method, scenarios shared):", "",
              "| method | ΔSR vs ref [95% CI] | p (boot) | p (Holm) |", "|---|---|---:|---:|"]
    ref_mat = seed_scenario_matrix(df[df.method == ref], "success", scen)
    comps = []
    for m, _ in summary:
        if m == ref:
            continue
        d, lo, hi, p = hier_boot_diff(seed_scenario_matrix(df[df.method == m], "success", scen), ref_mat, rng)
        comps.append([m, d, lo, hi, p])
    for c, padj in zip(comps, holm([c[4] for c in comps]) if comps else []):
        lines.append(f"| {c[0]} | {c[1]:+.3f} [{c[2]:+.3f}, {c[3]:+.3f}] | {c[4]:.4f} | {padj:.4f} |")
    text = "\n".join(lines) + "\n"
    print(text)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        open(a.out, "w").write(text)


if __name__ == "__main__":
    main()
