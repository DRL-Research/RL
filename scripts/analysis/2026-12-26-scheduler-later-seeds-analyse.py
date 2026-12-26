"""Follow-up to round SD: MAPS's 25 later seeds (15 of DS10C, 10 of DS12C) under SD's six tested conditions, and all seeds together.

  MAPS_CLONES=<folder with the models> python scripts/analysis/2026-12-26-scheduler-later-seeds-analyse.py --verify
  MAPS_CLONES=<folder with the models> python scripts/analysis/2026-12-26-scheduler-later-seeds-analyse.py --run [--workers 2]
  python scripts/analysis/2026-12-26-scheduler-later-seeds-analyse.py            read-out, refuses while evaluations are missing

Plan: "Follow-up to SD" in docs/reports/2026-12-25/2026-12-25-preregistration-scheduler-new-patterns.md
--verify repeats one first seed at 10 and one at 12 cars and compares with the stored scores; --run refuses until that passed.
"""
import argparse
import glob
import importlib.util
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
OUT = os.path.join(R, "results/SS/SD")
P = os.path.expanduser(os.environ.get("MAPS_CLONES", "~/projects"))
_spec = importlib.util.spec_from_file_location("sd", os.path.join(R, "scripts/evaluation/2026-12-25-scheduler-under-disturbance.py"))
sd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sd)
# The flags the first seeds had (plans C7, C7z, C8R; script 2026-12-22-evals.py for ER). 10 repetitions is the default of these layouts.
FLAGS = {"noise2": ["--obs-noise-pos", "2", "--obs-noise-vel", "1"], "noise5": ["--obs-noise-pos", "5", "--obs-noise-vel", "2"],
         "lat1": ["--z-latency", "1"], "lat2": ["--z-latency", "2"], "loss25": ["--z-loss-p", "0.25"], "loss50": ["--z-loss-p", "0.5"]}
LATER = {10: ("RL-ds/results/SS/DS10C/d8", range(1030, 1045)), 12: ("RL-ds/results/SS/DS12C/d8", range(1080, 1090))}
FIRST = {8: ("RL-seq/results/SS/C9/q_both", range(120, 130)), 10: ("RL-qx/results/SS/C7/q_both", range(70, 100)),
         12: ("RL-c8/results/SS/C8/q_both", range(100, 120))}
VERIFY = [(n, s, c) for n, s in ((10, 98), (12, 113)) for c in ("lat1", "loss50", "noise5")]
ALPHA = 0.025


def evaluate(n, model, cond, out):
    if os.path.exists(os.path.join(out, "DONE")):
        return 0
    env = {**os.environ, "MAPS_N_CTRL": str(n), "MAPS_N_SLOTS": str(n), "MAPS_POS_RANGE": "200", "MAPS_VEL_RANGE": "30",
           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    return subprocess.call([sys.executable, os.path.join(R, "scripts/eval_job.py"), "--run", os.path.join(P, model), "--manifest",
                            os.path.join(R, f"eval_manifests/SC{n}RW/eval_id.csv"), "--out", out, *FLAGS[cond]],
                           env=env, cwd=R, stdout=subprocess.DEVNULL)


def score(folder):
    return float(pd.read_csv(os.path.join(folder, "eval.csv")).success_rate[0])


def verify(workers):
    dest = lambda n, s, c: os.path.join(OUT, "verify", str(n), f"seed_{s}", c)  # noqa: E731
    with ThreadPoolExecutor(workers) as ex:
        if any(ex.map(lambda t: evaluate(t[0], f"{FIRST[t[0]][0]}/seed_{t[1]}", t[2], dest(*t)), VERIFY)):
            sys.exit("evaluation failed")
    ok = True
    for n, s, c in VERIFY:
        old, new = float(sd.maps(n, c)[FIRST[n][1].index(s)]), score(dest(n, s, c))
        same = abs(old - new) < 1e-9
        ok &= same
        line = f"{n} cars, seed {s}, {c}: stored {100 * old:.3f}, now {100 * new:.3f} -> {'identical' if same else 'DIFFERENT'}"
        f = os.path.join(R, f"results/SS/C7/q_both/seed_{s}/eval_{c}_trained/eval.csv")
        if n == 10:
            sha = [pd.read_csv(x).episodes_sha256[0] for x in (f, os.path.join(dest(n, s, c), "eval.csv"))]
            line += f"; episode file {'identical' if sha[0] == sha[1] else 'not byte-identical'}"
        print(line)
    if ok:
        open(os.path.join(OUT, "verify", "PASSED"), "w").close()
    return ok


def later(n, s, c):
    return os.path.join(OUT, "later", str(n), f"seed_{s}", c)


def todo():
    return [(n, s, c) for c in ("loss50", "lat1", "lat2", "loss25", "noise5", "noise2") for n in LATER for s in LATER[n][1]]


def run(workers):
    if not os.path.exists(os.path.join(OUT, "verify", "PASSED")):
        sys.exit("run --verify first")
    with ThreadPoolExecutor(workers) as ex:
        return max(ex.map(lambda t: evaluate(t[0], f"{LATER[t[0]][0]}/seed_{t[1]}", t[2], later(*t)), todo()))


def first_episode_file(n, s, c):
    """Per-episode file of a first seed (they stayed on the cluster and are not in git)."""
    fs = [os.path.join(R, "results/SS", {8: "C9", 10: "C7", 12: "C8"}[n], f"q_both/seed_{s}/eval_{c}_trained/episodes.csv"),
          os.path.join(R, f"results/SS/ER/{n}/q_both/seed_{s}/{c}/episodes.csv")]
    return next((f for f in fs if os.path.exists(f)), None)


def success_by_episode(files):
    """files x episodes, all in one fixed order, and each episode's template."""
    frames = [pd.read_csv(f).sort_values(["scenario_id", "rep"]).reset_index(drop=True) for f in files]
    for e in frames:
        assert e[["scenario_id", "rep", "env_seed"]].equals(frames[0][["scenario_id", "rep", "env_seed"]])
    return np.array([e.success.to_numpy(float) for e in frames]), frames[0].scenario_id.map(lambda v: ":".join(v.split(":")[:2])).to_numpy()


def template_interval(n, c, files, B=4000):
    """Resamples MAPS's seeds and the scenario templates together, the scheduler on the same templates."""
    a, templates = success_by_episode(files)
    b, same = success_by_episode(sorted(glob.glob(os.path.join(OUT, str(n), f"{c}_*", "episodes.csv"))))
    assert (templates == same).all()
    names, rng = np.unique(templates), np.random.default_rng(0)
    d = np.stack([(a[:, templates == t] - b[:, templates == t].mean(0)).mean(1) for t in names], 1)     # seeds x templates of equal size
    v = [d[rng.integers(len(d), size=len(d))][:, rng.integers(len(names), size=len(names))].mean() for _ in range(B)]
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))]


def against(v, s):
    b = np.random.default_rng(0).choice(v, (100000, len(v))).mean(1) - s            # as in SD
    return dict(maps=float(v.mean()), n=len(v), diff=float(v.mean() - s), ci=[float(np.quantile(b, q)) for q in (.025, .975)],
                p_boot=float((b <= 0).mean()), p_t=float(stats.ttest_1samp(v, s, alternative="greater").pvalue))


def add_holm(rows):
    for k in ("p_boot", "p_t"):
        top = 0.0
        for i, c in enumerate(sorted(rows, key=lambda c: rows[c][k])):
            top = max(top, min(1.0, rows[c][k] * (len(rows) - i)))
            rows[c][k + "_holm"] = top
    for r in rows.values():
        r["passes"] = r["p_boot_holm"] < ALPHA and r["p_t_holm"] < ALPHA


def read():
    miss = [t for t in todo() if not os.path.exists(os.path.join(later(*t), "DONE"))]
    if miss:
        sys.exit(f"{len(miss)} evaluations missing, first: {miss[0]}")
    old, res = json.load(open(os.path.join(OUT, "SD.json"))), {}
    for n in FIRST:
        first, pooled, new = {}, {}, {}
        for c in sd.TESTED:
            s, v = old[str(n)][c]["scheduler"], sd.maps(n, c)
            assert len(v) == len(FIRST[n][1]) and abs(v.mean() - old[str(n)][c]["maps"]) < 1e-9
            w = np.array([score(later(n, k, c)) for k in LATER[n][1]]) if n in LATER else np.array([])
            first[c], pooled[c] = against(v, s), against(np.concatenate([v, w]), s)
            if len(w):
                new[c] = against(w, s)
            files = [first_episode_file(n, k, c) for k in FIRST[n][1]]
            if all(files):
                files += [os.path.join(later(n, k, c), "episodes.csv") for k in LATER[n][1]] if n in LATER else []
                pooled[c]["ci_seeds_templates"] = template_interval(n, c, files)
        add_holm(first)
        add_holm(pooled)
        res[n] = {c: dict(scheduler=old[str(n)][c]["scheduler"], first=first[c], all=pooled[c], later=new.get(c),
                          win=bool(old[str(n)][c]["p_holm"] < ALPHA and first[c]["passes"] and pooled[c]["passes"])) for c in sd.TESTED}
    pc, iv = lambda x: f"{100 * x:.1f}", lambda v: f"[{100 * v[0]:+.1f}, {100 * v[1]:+.1f}]"  # noqa: E731
    lines = ["# SD with all of MAPS's seeds", "", "Success %. Difference in points, 95% seed-bootstrap interval. One-sided p, Holm over the six rows per car count.",
             "A win needs p < 0.025 in SD (first seeds) and with all seeds, in the bootstrap and in the t-test.", "",
             "| cars | condition | scheduler | MAPS, all seeds | MAPS - scheduler | with templates resampled | p boot | p t | win? |",
             "|---|---|---:|---:|---|---|---:|---:|---|"]
    for n, rows in res.items():
        for c, r in rows.items():
            a = r["all"]
            lines.append(f"| {n} | {c} | {pc(r['scheduler'])} | {pc(a['maps'])} ({a['n']}) | {100 * a['diff']:+.1f} {iv(a['ci'])} | "
                         f"{iv(a['ci_seeds_templates']) if 'ci_seeds_templates' in a else 'no episode files'} | {a['p_boot_holm']:.4f} | "
                         f"{a['p_t_holm']:.2g} | {'yes' if r['win'] else 'no'} |")
    lines += ["", "## First and later seeds apart (description)", "", "| cars | condition | scheduler | first seeds | difference | p t (Holm) | later seeds | difference |",
              "|---|---|---:|---:|---|---:|---:|---|"]
    for n in LATER:
        for c, r in res[n].items():
            f, w = r["first"], r["later"]
            lines.append(f"| {n} | {c} | {pc(r['scheduler'])} | {pc(f['maps'])} ({f['n']}) | {100 * f['diff']:+.1f} {iv(f['ci'])} | {f['p_t_holm']:.2g} | "
                         f"{pc(w['maps'])} ({w['n']}) | {100 * w['diff']:+.1f} {iv(w['ci'])} |")
    json.dump(res, open(os.path.join(OUT, "SD_all_seeds.json"), "w"), indent=1)
    open(os.path.join(OUT, "SD_all_seeds.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    sys.exit(0 if verify(a.workers) else "NOT REPRODUCED") if a.verify else sys.exit(run(a.workers)) if a.run else read()
