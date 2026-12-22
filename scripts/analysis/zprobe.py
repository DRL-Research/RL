"""Z1: what does q_both's per-car message z_i encode? (eval-only, pre-registered 2026-12-17, SS_PLAN "Z1")

  # one trained q_both run -> <run>/zprobe/steps.npz (deterministic policy on the layout's eval_id manifest)
  python scripts/analysis/zprobe.py collect --run results/SS/C7/q_both/seed_70 --layout SC10RW
  # every collected run of a round -> results/SS/<round>/zprobe_analysis.{json,md}
  python scripts/analysis/zprobe.py analyse --round C7

Per step and per controlled car that is present and active we record:
  z_i (8 numbers, as the Worker receives it), the car's own Worker features (egof ego block: distance, radial speed,
  sideways speed, speed), and three targets computed from the true global state:
  rank  = the car's place in the arrival order (q_both's aux target 1, learner._aux_targets),
  gap   = clipped time gap to the previous arrival (aux target 1, second column),
  go    = the hand-built traffic scheduler's go/yield call for that car (aux target 2, FCFSReservationPolicy).
Probes (numpy only): ridge regression (lambda 1.0, standardised inputs), 5-fold cross-validation with folds by
episode, per run. rank/gap: out-of-fold R^2; go: balanced accuracy of the ridge score thresholded at 0.5.
Feature sets: own (4 ego numbers), z (8), own+z (12). The pre-registered read-out is the gain own+z minus own.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys

import numpy as np

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
sys.path.insert(0, R)

LAYOUT_ENV = {"SC8RW": ("8", "8"), "SC10RW": ("10", "10"), "SC12RW": ("12", "12")}


def _env_for(layout: str) -> None:
    n, s = LAYOUT_ENV[layout]
    os.environ.update({"MAPS_N_CTRL": n, "MAPS_N_SLOTS": s, "MAPS_POS_RANGE": "200", "MAPS_VEL_RANGE": "30",
                       "OMP_NUM_THREADS": "1"})


def collect(run: str, layout: str, limit: int = 0) -> str:
    _env_for(layout)
    import pandas as pd
    import torch
    from src.baseline.common import (N_CTRL, BaselineEnv, check_layout_n_ctrl, ego_features, env_config_for_layout,
                                     load_policy, run_episode)
    from src.baseline.fcfs import FCFSReservationPolicy
    from src.experiment.scenario_registry import scenario_set_for_layout

    cfg = json.load(open(os.path.join(run, "config.json")))
    if cfg.get("method") != "maps_q":
        raise SystemExit(f"{run}: not a maps_q run")
    a = cfg.get("args", {})
    check_layout_n_ctrl(layout)
    torch.set_num_threads(1)
    env = BaselineEnv(env_config_for_layout(layout, a), sees_background=not a.get("hide_background", False))
    torch.manual_seed(0)
    policy = load_policy(run, cfg)
    learner = policy.__self__
    fcfs = FCFSReservationPolicy(margin=float(a.get("aux_fcfs_margin") or 0.25), box=float(a.get("aux_fcfs_box") or 11.0))
    inner = env.inner
    man = pd.read_csv(os.path.join(R, "eval_manifests", layout, "eval_id.csv"))
    man = man[man["rep"] < 10].reset_index(drop=True)
    if limit:
        man = man.head(limit)
    rows = {k: [] for k in ("ep", "car", "z", "own", "rank", "gap", "go")}
    ep_id = [0]

    def act(gs, ctrl, active):
        acts = policy(gs, ctrl, active)
        g = np.asarray(gs, np.float32)
        z = np.asarray(learner.last_z, np.float32).reshape(N_CTRL, -1)
        tgt, pres = learner._aux_targets(torch.as_tensor(g).view(1, -1))
        go = np.asarray(fcfs.decide(gs, active), np.float32)
        own = ego_features(np.asarray(ctrl, np.float32).reshape(N_CTRL, -1)[:, :4])
        ok = np.asarray(active, bool) & pres[0].numpy()
        for i in np.where(ok)[0]:
            rows["ep"].append(ep_id[0]); rows["car"].append(i); rows["z"].append(z[i]); rows["own"].append(own[i])
            rows["rank"].append(float(tgt[0, i, 0])); rows["gap"].append(float(tgt[0, i, 1])); rows["go"].append(go[i])
        return acts

    for k, m in enumerate(man.itertuples(index=False)):
        seed = int(m.env_seed)
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        inner.config["scenario_set"] = scenario_set_for_layout(m.layout)
        inner.config["force_scenario_index"] = int(m.scenario_index)
        if inner.config.get("arrival_jitter"):
            inner.config["jitter_seed"] = seed
        fcfs.episode_reset()
        learner.episode_reset()
        ep_id[0] = k
        run_episode(env, act, team_mode=a.get("team_reward", "return_min"), softmin_beta=a.get("softmin_beta", 0.05),
                    cvar_alpha=a.get("cvar_alpha", 0.34))
    env.close()
    out = os.path.join(run, "zprobe")
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "steps.npz"), **{k: np.asarray(v) for k, v in rows.items()})
    open(os.path.join(out, "DONE"), "w").write(f"{len(rows['ep'])} rows\n")
    return out


def _cv_ridge(X, y, groups, lam=1.0, k=5, seed=0):
    """Out-of-fold predictions of a standardised ridge fit, folds by episode."""
    ug = np.unique(groups)
    rng = np.random.default_rng(seed)
    fold_of = dict(zip(rng.permutation(ug), np.arange(len(ug)) % k))
    f = np.array([fold_of[g] for g in groups])
    pred = np.empty(len(y))
    for j in range(k):
        tr, te = f != j, f == j
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
        A = np.c_[(X[tr] - mu) / sd, np.ones(tr.sum())]
        reg = lam * np.eye(A.shape[1]); reg[-1, -1] = 0.0
        w = np.linalg.solve(A.T @ A + reg, A.T @ y[tr])
        pred[te] = np.c_[(X[te] - mu) / sd, np.ones(te.sum())] @ w
    return pred


def _r2(y, p):
    return float(1.0 - ((y - p) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12))


def _bacc(y, p):
    yh = p >= 0.5
    pos, neg = y >= 0.5, y < 0.5
    tpr = (yh & pos).sum() / max(pos.sum(), 1)
    tnr = (~yh & neg).sum() / max(neg.sum(), 1)
    return float(0.5 * (tpr + tnr))


def probe_run(npz):
    d = np.load(npz)
    sets = {"own": d["own"], "z": d["z"], "own+z": np.c_[d["own"], d["z"]]}
    res = {}
    for name, X in sets.items():
        for t in ("rank", "gap"):
            res[f"{t}:{name}"] = _r2(d[t], _cv_ridge(X, d[t], d["ep"]))
        res[f"go:{name}"] = _bacc(d["go"], _cv_ridge(X, d["go"], d["ep"]))
    res["n_rows"] = int(len(d["ep"]))
    return res


def analyse(round_: str) -> None:
    sys.path.insert(0, os.path.join(R, "scripts", "nightly"))
    from ss_confirm import boot, holm  # noqa: E402
    base = os.path.join(R, "results/SS", round_)
    runs = sorted(glob.glob(os.path.join(base, "*", "seed_*", "zprobe", "steps.npz")))
    by_arm = {}
    for f in runs:
        arm = f.split(os.sep)[-4]
        r = probe_run(f)
        by_arm.setdefault(arm, []).append(r)
        json.dump(r, open(os.path.join(os.path.dirname(f), "probe.json"), "w"), indent=1)
    out = {"round": round_, "arms": {}}
    lines = [f"# Z1 probes, {round_}", "", "| arm | n | target | own | z | own+z | gain own+z − own [95% CI] | p | p Holm |",
             "|---|---:|---|---:|---:|---:|---|---:|---:|"]
    for arm, rs in by_arm.items():
        gains, ps = {}, []
        for t in ("rank", "gap", "go"):
            g = [r[f"{t}:own+z"] - r[f"{t}:own"] for r in rs]
            d, lo, hi, p = boot(g, [0.0] * len(g))
            gains[t] = {"own": float(np.mean([r[f"{t}:own"] for r in rs])), "z": float(np.mean([r[f"{t}:z"] for r in rs])),
                        "own+z": float(np.mean([r[f"{t}:own+z"] for r in rs])), "gain": d, "lo": lo, "hi": hi, "p": p}
            ps.append(p)
        for t, ph in zip(("rank", "gap", "go"), holm(ps)):
            gains[t]["p_holm"] = ph
            v = gains[t]
            lines.append(f"| {arm} | {len(rs)} | {t} | {v['own']:.3f} | {v['z']:.3f} | {v['own+z']:.3f} | "
                         f"{v['gain']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] | {v['p']:.4f} | {ph:.4f} |")
        out["arms"][arm] = {"n": len(rs), **gains}
    lines += ["", "rank/gap: out-of-fold R²; go: balanced accuracy. One-sided seed bootstrap of the per-seed gain vs 0, "
              "Holm over the 3 targets per arm, alpha 0.025 (pre-registered, SS_PLAN Z1)."]
    json.dump(out, open(os.path.join(base, "zprobe_analysis.json"), "w"), indent=1)
    open(os.path.join(base, "zprobe_analysis.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--run", required=True)
    c.add_argument("--layout", required=True, choices=sorted(LAYOUT_ENV))
    c.add_argument("--limit", type=int, default=0, help="first N manifest rows (smoke)")
    s = sub.add_parser("analyse")
    s.add_argument("--round", required=True)
    a = ap.parse_args()
    if a.cmd == "collect":
        if os.path.exists(os.path.join(a.run, "zprobe", "DONE")):
            print("[skip] already collected"); return
        print(collect(a.run, a.layout, a.limit))
    else:
        analyse(a.round)


if __name__ == "__main__":
    main()
