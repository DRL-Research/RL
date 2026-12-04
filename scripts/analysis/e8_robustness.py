"""E8: robustness sweep on P10 checkpoints (SCH-egof). Rules: docs/reports/2026-12-04/e8/E8_PREREG.md.

  P7_VARIANT=egof python scripts/analysis/e8_robustness.py run [--procs 2] [--stop 2026-12-04T07:45]
  python scripts/analysis/e8_robustness.py analyze

Jobs call scripts/analysis/e8_eval_job.py (counted by the "eval_job.py" slot gating).
Outputs: results/E8/<split>/<arm>/<cond>/seed_<s>/{episodes.csv,eval.csv,DONE}.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
OUT = os.path.join(R, "results", "E8")
REP = os.path.join(R, "docs", "reports", "2026-12-04", "e8")
PY = os.path.expanduser("~/.venvs/maps-resub/bin/python")
P10 = os.path.join(R, "results", "P10")
SPLITS = {"id": "eval_id", "all": "eval_all"}
SEEDS = {"M2_plain": range(100, 120), "C_zero_z": range(100, 120), "vdn": range(100, 110),
         "tarmac": range(100, 110)}
NOISE = {"L1": (1.0, 0.5), "L2": (3.0, 1.5)}
B = 10_000


def conditions(arm):
    """cond name -> extra CLI args."""
    c = {"clean": []}
    for lvl, (sp, sv) in NOISE.items():
        c[f"noise_all_{lvl}"] = ["--obs-noise-pos", str(sp), "--obs-noise-vel", str(sv)]
    if arm == "M2_plain":
        for k in (1, 2, 4):
            c[f"lat{k}"] = ["--z-latency", str(k)]
        for p in (0.1, 0.3, 0.5):
            c[f"loss{p}"] = ["--z-loss-p", str(p)]
        for tgt in ("workers", "master"):
            for lvl, (sp, sv) in NOISE.items():
                c[f"noise_{tgt}_{lvl}"] = ["--obs-noise-pos", str(sp), "--obs-noise-vel", str(sv),
                                           "--noise-target", tgt]
    return c


Q1_CONDS = ("loss0.3", "lat2")


def out_dir(split, arm, cond, s):
    return os.path.join(OUT, split, arm, cond, f"seed_{s}")


def job_list():
    jobs = []
    for split in SPLITS:
        for arm, seeds in SEEDS.items():
            for cond, extra in conditions(arm).items():
                for s in seeds:
                    prio = 0 if (cond == "clean" and arm in ("M2_plain", "C_zero_z")) or \
                        (arm == "M2_plain" and cond in Q1_CONDS) else (1 if split == "id" else 2)
                    jobs.append((prio, split, arm, cond, s, extra))
    jobs.sort(key=lambda j: (j[0], j[1] != "id"))
    return jobs


def log(msg):
    os.makedirs(OUT, exist_ok=True)
    line = f"{dt.datetime.now():%H:%M:%S} {msg}"
    print(line, flush=True)
    with open(os.path.join(OUT, "run.log"), "a") as f:
        f.write(line + "\n")


def run_one(job, stop):
    _, split, arm, cond, s, extra = job
    od = out_dir(split, arm, cond, s)
    if os.path.exists(os.path.join(od, "DONE")):
        return 0
    if stop and dt.datetime.now() > stop:
        return 2
    os.makedirs(od, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "P7_VARIANT": "egof",
           "MAPS_N_CTRL": "3", "MAPS_N_SLOTS": "5"}
    cmd = [PY, os.path.join(R, "scripts", "analysis", "e8_eval_job.py"),
           "--run", os.path.join(P10, arm, f"seed_{s}"),
           "--manifest", os.path.join(R, "eval_manifests", "SCH", f"{SPLITS[split]}.csv"), "--out", od] + extra
    with open(od + ".log", "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=R)
    if rc:
        log(f"FAIL rc={rc} {split}/{arm}/{cond}/seed_{s}")
    return rc


def cmd_run(a):
    jobs = job_list()
    stop = dt.datetime.fromisoformat(a.stop) if a.stop else None
    log(f"run start: {len(jobs)} jobs, procs={a.procs}, stop={stop}")
    t0 = time.time()
    done = [0]

    def wrap(j):
        rc = run_one(j, stop)
        done[0] += 1
        if done[0] % 20 == 0:
            log(f"{done[0]}/{len(jobs)} ({(time.time() - t0) / 60:.1f} min)")
        return rc

    with ThreadPoolExecutor(a.procs) as ex:
        rcs = list(ex.map(wrap, jobs))
    log(f"run end: ok={sum(r == 0 for r in rcs)} fail={sum(r == 1 for r in rcs)} "
        f"skipped(stop)={sum(r == 2 for r in rcs)}")
    open(os.path.join(OUT, "RUN_DONE"), "w").write(dt.datetime.now().isoformat() + "\n")


# ── analysis ─────────────────────────────────────────────────────────────────

def load_eps(split, arm, cond):
    fr = []
    for s in SEEDS[arm]:
        p = os.path.join(out_dir(split, arm, cond, s), "episodes.csv")
        if os.path.exists(os.path.join(os.path.dirname(p), "DONE")):
            d = pd.read_csv(p)
            d["seed"] = s
            fr.append(d)
    return pd.concat(fr, ignore_index=True) if fr else None


def seed_sr(split, arm, cond, metric="success"):
    d = load_eps(split, arm, cond)
    if d is None:
        return pd.Series(dtype=float)
    return d.groupby("seed")[metric].mean()


def boot_unpaired(a, b, rng):
    a, b = np.asarray(a, float), np.asarray(b, float)
    obs = a.mean() - b.mean()
    d = rng.choice(a, (B, len(a))).mean(1) - rng.choice(b, (B, len(b))).mean(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p_gt = max(float(np.mean((d - d.mean()) >= obs)), 1 / B)      # H1: Δ > 0
    p_lt = max(float(np.mean((d - d.mean()) <= obs)), 1 / B)      # opposite direction (descriptive)
    return obs, lo, hi, p_gt, p_lt


def boot_paired(x, rng):
    x = np.asarray(x, float)
    d = rng.choice(x, (B, len(x))).mean(1)
    return x.mean(), *np.percentile(d, [2.5, 97.5])


def hier_one_sided(a_df, b_df, rng):
    """compare.py hierarchical bootstrap (seeds per arm, scenarios shared), one-sided Δ > 0."""
    scen = sorted(set(a_df.scenario_id) & set(b_df.scenario_id))
    ma = a_df.groupby(["seed", "scenario_id"]).success.mean().unstack().reindex(columns=scen).to_numpy(float)
    mb = b_df.groupby(["seed", "scenario_id"]).success.mean().unstack().reindex(columns=scen).to_numpy(float)
    obs = np.nanmean(ma) - np.nanmean(mb)
    diffs = np.empty(B)
    for k in range(B):
        sc = rng.integers(0, len(scen), len(scen))
        sa = rng.integers(0, ma.shape[0], ma.shape[0])
        sb = rng.integers(0, mb.shape[0], mb.shape[0])
        diffs[k] = np.nanmean(ma[np.ix_(sa, sc)]) - np.nanmean(mb[np.ix_(sb, sc)])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return obs, lo, hi, max(float(np.mean((diffs - diffs.mean()) >= obs)), 1 / B)


def holm(p):
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj.tolist()


FAMILIES = {
    "z latency (steps)": [("clean", 0), ("lat1", 1), ("lat2", 2), ("lat4", 4)],
    "z loss p (held z)": [("clean", 0.0), ("loss0.1", 0.1), ("loss0.3", 0.3), ("loss0.5", 0.5)],
    "obs noise, all inputs": [("clean", 0), ("noise_all_L1", 1), ("noise_all_L2", 2)],
    "obs noise, Workers only": [("clean", 0), ("noise_workers_L1", 1), ("noise_workers_L2", 2)],
    "obs noise, Master only": [("clean", 0), ("noise_master_L1", 1), ("noise_master_L2", 2)],
}


def slope_boot(levels, mat, rng):
    """mat (seeds, levels) SR -> OLS slope of mean curve + seed-bootstrap CI."""
    x = np.asarray(levels, float)
    xc = x - x.mean()
    f = lambda m: float(np.dot(xc, m.mean(0) - m.mean()) / np.dot(xc, xc))
    obs = f(mat)
    bs = [f(mat[rng.integers(0, mat.shape[0], mat.shape[0])]) for _ in range(2000)]
    return obs, *np.percentile(bs, [2.5, 97.5])


def cmd_analyze(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(0)
    res = {"q1": {}, "drop": {}, "sanity": {}, "curves": {}, "slopes": {}, "lost_frac": {}}
    # sanity: clean == P10
    for split, name in SPLITS.items():
        bad = n = 0
        for arm in SEEDS:
            for s in SEEDS[arm]:
                p = os.path.join(out_dir(split, arm, "clean", s), "episodes.csv")
                q = os.path.join(P10, arm, f"seed_{s}", f"{name}_trained", "episodes.csv")
                if not (os.path.exists(p) and os.path.exists(q)):
                    continue
                x, y = pd.read_csv(p), pd.read_csv(q)
                cols = [c for c in y.columns if c not in ("wallclock_s", "eval_git_sha")]
                n += len(y)
                bad += int((x[cols].fillna(-9).astype(str).values != y[cols].fillna(-9).astype(str).values)
                           .any(1).sum())
        res["sanity"][split] = {"episodes_compared": n, "rows_differing": bad}

    for split in SPLITS:
        ref = seed_sr(split, "C_zero_z", "clean")
        ref_df = load_eps(split, "C_zero_z", "clean")
        m_clean = seed_sr(split, "M2_plain", "clean")
        rows = []
        for cond in Q1_CONDS:
            pert = seed_sr(split, "M2_plain", cond)
            if len(pert) == 0 or len(ref) == 0:
                continue
            d, lo, hi, p, p_lt = boot_unpaired(pert.values, ref.values, rng)
            hd, hlo, hhi, hp = hier_one_sided(load_eps(split, "M2_plain", cond), ref_df, rng)
            common = m_clean.index.intersection(pert.index)
            dd, dlo, dhi = boot_paired((m_clean[common] - pert[common]).values, rng)
            rows.append({"cond": cond, "n_m2": len(pert), "n_ref": len(ref), "sr_m2_pert": pert.mean(),
                         "sr_ref_clean": ref.mean(), "delta": d, "ci": [lo, hi], "p_one_sided": p,
                         "p_opposite": p_lt, "hier": {"delta": hd, "ci": [hlo, hhi], "p_one_sided": hp},
                         "paired_drop": {"mean": dd, "ci": [dlo, dhi]}})
        for r, ph in zip(rows, holm([r["p_one_sided"] for r in rows])):
            r["p_holm"] = ph
            r["confirmed"] = bool(r["delta"] > 0 and ph < 0.05)
        res["q1"][split] = rows

        # curves / slopes
        res["curves"][split], res["slopes"][split] = {}, {}
        for fam, conds in FAMILIES.items():
            for arm in SEEDS:
                avail = [(c, lv) for c, lv in conds if c in conditions(arm)]
                if len(avail) < 2:
                    continue
                srs = {c: seed_sr(split, arm, c) for c, _ in avail}
                if any(len(v) == 0 for v in srs.values()):
                    continue
                idx = sorted(set.intersection(*[set(v.index) for v in srs.values()]))
                mat = np.stack([srs[c].reindex(idx).values for c, _ in avail], 1)
                col = {c: seed_sr(split, arm, c, "collision").reindex(idx).mean() for c, _ in avail}
                pts = []
                for j, (c, lv) in enumerate(avail):
                    m, lo, hi = boot_paired(mat[:, j], rng)
                    pts.append({"cond": c, "level": lv, "sr": m, "ci": [lo, hi], "collision": col[c],
                                "drop_vs_clean": float((mat[:, 0] - mat[:, j]).mean())})
                res["curves"][split].setdefault(fam, {})[arm] = pts
                sl, slo, shi = slope_boot([lv for _, lv in avail], mat, rng)
                res["slopes"][split].setdefault(fam, {})[arm] = {"slope": sl, "ci": [slo, shi], "n_seeds": len(idx)}
        lf = {}
        for c in ("loss0.1", "loss0.3", "loss0.5"):
            d = load_eps(split, "M2_plain", c)
            if d is not None:
                lf[c] = float(d.z_packets_lost.sum() / d.steps.sum())
        res["lost_frac"][split] = lf

    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "analysis.json"), "w"), indent=1, default=float)

    # figures
    fig_dir = os.path.join(REP, "fig")
    os.makedirs(fig_dir, exist_ok=True)
    colors = {"M2_plain": "#2a6fdb", "C_zero_z": "#d1495b", "vdn": "#5c946e", "tarmac": "#8a6fb0"}
    for split in SPLITS:
        fams = list(res["curves"][split])
        if not fams:
            continue
        fig, axs = plt.subplots(1, len(fams), figsize=(3.6 * len(fams), 3.4), sharey=True)
        axs = np.atleast_1d(axs)
        for ax, fam in zip(axs, fams):
            for arm, pts in res["curves"][split][fam].items():
                x = [p["level"] for p in pts]
                y = [p["sr"] for p in pts]
                e = np.array([[p["sr"] - p["ci"][0], p["ci"][1] - p["sr"]] for p in pts]).T
                ax.errorbar(x, y, yerr=e, marker="o", capsize=3, label=arm, color=colors[arm])
            czc = res["curves"][split].get("obs noise, all inputs", {}).get("C_zero_z")
            if czc:
                ax.axhline(czc[0]["sr"], color=colors["C_zero_z"], ls=":", lw=1, label="C_zero_z clean")
            ax.set_title(fam, fontsize=9)
            if "noise" in fam:
                ax.set_xticks([0, 1, 2])
                ax.set_xticklabels(["0", "1m/0.5", "3m/1.5"], fontsize=8)
            ax.grid(alpha=0.3)
        axs[0].set_ylabel(f"success rate ({SPLITS[split]})")
        h, l = axs[0].get_legend_handles_labels()
        for ax in axs[1:]:
            for hh, ll in zip(*ax.get_legend_handles_labels()):
                if ll not in l:
                    h.append(hh); l.append(ll)
        fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        fig.savefig(os.path.join(fig_dir, f"e8_curves_{split}.png"), dpi=130)
        plt.close(fig)
    print(json.dumps({"q1": res["q1"], "sanity": res["sanity"], "lost_frac": res["lost_frac"]}, indent=1,
                     default=float))


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--procs", type=int, default=2)
    r.add_argument("--stop", default="2026-12-04T07:45")
    sp.add_parser("analyze")
    sp.add_parser("count")
    a = p.parse_args()
    if a.cmd == "run":
        cmd_run(a)
    elif a.cmd == "analyze":
        cmd_analyze(a)
    else:
        j = job_list()
        print(len(j), {k: sum(1 for x in j if x[0] == k) for k in (0, 1, 2)})


if __name__ == "__main__":
    main()
