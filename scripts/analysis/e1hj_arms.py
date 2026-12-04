"""E1-hj: the jittered E1H episode set for the other P10 arms (descriptive, eval-only).

Note: docs/reports/2026-12-04/e1h/E1HJ_NOTE.md (written before running).

  # one (arm, seed) job
  ~/.venvs/maps-resub/bin/python scripts/analysis/e1hj_arms.py collect --arm vdn --seed 100
  # pipeline check: M2_plain seed 100 must reproduce results/E1H/M2_plain/seed_100 row for row
  ~/.venvs/maps-resub/bin/python scripts/analysis/e1hj_arms.py verify
  # all 50 jobs, strictly one at a time (skips jobs with DONE)
  ~/.venvs/maps-resub/bin/python scripts/analysis/e1hj_arms.py run
  # statistics -> results/E1HJ/analysis.json, tables.md
  ~/.venvs/maps-resub/bin/python scripts/analysis/e1hj_arms.py analyse

Episodes and per-row seeding are E1-h's (e1h_mechanism.episode_rows, arrival jitter U[-5, 5] m,
jitter_seed = 70M + row). The policy is the run's greedy policy as scripts/eval_job.py builds it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import subprocess
import sys
import time

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from scripts.analysis import e1_mechanism as E1  # noqa: E402  (sets the SCH layout env vars)
from scripts.analysis import e1h_mechanism as E1H  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.path.join(_REPO, "results", "E1HJ")
LAYOUT = "SCH"
NEW_ARMS = ["vdn", "vdn_full", "vdn_priv", "tarmac", "C_shuffled"]
OLD_ARMS = ["M2_plain", "C_zero_z", "C_randproj"]
ALL_ARMS = ["M2_plain", "C_zero_z", "C_randproj", "C_shuffled", "vdn", "vdn_full", "vdn_priv", "tarmac"]
NEW_SEEDS = list(range(100, 110))
OLD_SEEDS = list(range(100, 120))
CONTRAST_REFS = ["vdn", "vdn_full", "vdn_priv", "tarmac", "C_zero_z"]


def collect(arm: str, seed: int, out: str) -> dict:
    import torch
    from src.baseline.common import N_CTRL, BaselineEnv, env_config_for_layout, run_episode
    from src.experiment.scenario_registry import scenario_set_for_layout

    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    learner, cfg = E1.load_learner(arm, seed)          # torch.manual_seed(0) then load_policy, as eval_job
    policy = learner.greedy_act
    a = cfg["args"]
    env = BaselineEnv(env_config_for_layout(LAYOUT, a), sees_background=not a.get("hide_background", False))
    inner = env.inner
    team = dict(team_mode=a.get("team_reward", "return_min"), softmin_beta=a.get("softmin_beta", 0.05),
                cvar_alpha=a.get("cvar_alpha", 0.34))
    rows = []
    for k, m in enumerate(E1H.episode_rows().itertuples(index=False)):
        s_ = int(m.jitter_seed)
        random.seed(s_)
        np.random.seed(s_)
        torch.manual_seed(s_)
        inner.config["scenario_set"] = scenario_set_for_layout(LAYOUT)
        inner.config["force_scenario_index"] = int(m.scenario_index)
        inner.config["hidden_bg_index"] = int(m.h_index)
        inner.config["arrival_jitter"] = dict(E1H.JITTER)
        inner.config["jitter_seed"] = s_
        _, _, steps, crashed, _, _, info = run_episode(env, policy, obs_noise_pos=0.0, obs_noise_vel=0.0, **team)
        if info["scenario_index"] != int(m.scenario_index):
            raise RuntimeError(f"env played {info['scenario_index']}, manifest asked {m.scenario_index}")
        succ = int(info["arrived"] == N_CTRL)
        rows.append({"episode_idx": k, "scenario_id": m.scenario_id, "base": m.base, "h_index": int(m.h_index),
                     "hidden_h": info.get("hidden_h"), "jitter_draw": int(m.jitter_draw),
                     "jitter_seed": s_, "steps": int(steps), "success": succ, "collision": int(bool(crashed)),
                     "timeout": int(not succ and not crashed)})
    env.close()
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "episodes.csv"), index=False)
    job = {"arm": arm, "seed": seed, "method": cfg["method"], "n_episodes": len(df), "sr": float(df.success.mean()),
           "wallclock_s": round(time.time() - t0, 1)}
    json.dump(job, open(os.path.join(out, "job.json"), "w"), indent=2)
    open(os.path.join(out, "DONE"), "w").write("ok\n")
    print(json.dumps(job), flush=True)
    return job


def _sub(arm, seed, out):
    os.makedirs(out, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "P7_VARIANT": "egof",
           **E1.layout_env_vars(LAYOUT)}
    with open(os.path.join(out, "collect.log"), "w") as f:
        return subprocess.call([E1.PY, os.path.abspath(__file__), "collect", "--arm", arm, "--seed", str(seed),
                                "--out", out], stdout=f, stderr=subprocess.STDOUT, env=env, cwd=_REPO)


def verify() -> bool:
    out = os.path.join(OUT, "verify", "M2_plain", "seed_100")
    if not os.path.exists(os.path.join(out, "DONE")):
        _sub("M2_plain", 100, out)
    mine = pd.read_csv(os.path.join(out, "episodes.csv"))
    ref = pd.read_csv(os.path.join(E1H.OUT, "M2_plain", "seed_100", "episodes.csv"))
    same = (len(mine) == len(ref)) and all((mine[c].to_numpy() == ref[c].to_numpy()).all()
                                           for c in ("success", "collision", "steps", "jitter_seed", "h_index"))
    res = {"rows": len(mine), "sr_e1hj": float(mine.success.mean()), "sr_e1h": float(ref.success.mean()),
           "identical_success_collision_steps": bool(same)}
    json.dump(res, open(os.path.join(OUT, "verify", "verify.json"), "w"), indent=2)
    print(json.dumps(res), flush=True)
    return same


def run_all() -> None:
    specs = [(a, s) for s in NEW_SEEDS for a in NEW_ARMS]
    for a, s in specs:
        out = os.path.join(OUT, a, f"seed_{s}")
        if os.path.exists(os.path.join(out, "DONE")):
            continue
        rc = _sub(a, s, out)
        print(f"[{dt.datetime.now():%H:%M:%S}] {a} {s} rc={rc}", flush=True)
    n = sum(os.path.exists(os.path.join(OUT, a, f"seed_{s}", "DONE")) for a, s in specs)
    print(f"done: {n}/{len(specs)}", flush=True)


# ── statistics ───────────────────────────────────────────────────────────────────────────────

def per_seed() -> pd.DataFrame:
    rec = []
    for arm in ALL_ARMS:
        base = E1H.OUT if arm in OLD_ARMS else OUT
        for s in (OLD_SEEDS if arm in OLD_ARMS else NEW_SEEDS):
            d = os.path.join(base, arm, f"seed_{s}")
            if not os.path.exists(os.path.join(d, "DONE")):
                continue
            ep = pd.read_csv(os.path.join(d, "episodes.csv"))
            p10 = pd.read_csv(os.path.join(E1.P10, arm, f"seed_{s}", "eval_all_trained", "episodes.csv"))
            r = {"arm": arm, "seed": s, "n": len(ep), "sr_jit": ep.success.mean(), "sr_p10": p10.success.mean()}
            for hi, hv in enumerate(E1H.H_VALUES):
                r[f"sr_jit_h{hv:+.0f}"] = ep[ep.h_index == hi].success.mean()
                r[f"sr_p10_h{hv:+.0f}"] = p10[p10.rep % 3 == hi].success.mean() if "rep" in p10 else np.nan
            rec.append(r)
    df = pd.DataFrame(rec)
    df["change"] = df.sr_jit - df.sr_p10
    return df


def analyse() -> dict:
    ps = per_seed()
    ps.to_csv(os.path.join(OUT, "per_seed.csv"), index=False)
    rng = np.random.default_rng(20261204)
    v = lambda arm, col, seeds=None: ps[(ps.arm == arm) & (ps.seed.isin(seeds) if seeds else True)][col].to_numpy()
    res = {"arms": {}, "contrasts": []}
    for arm in ALL_ARMS:
        if not len(v(arm, "sr_jit")):
            continue
        res["arms"][arm] = {"n_seeds": int(len(v(arm, "sr_jit"))),
                            "sr_p10": E1.boot_mean(v(arm, "sr_p10"), rng)[:3],
                            "sr_jit": E1.boot_mean(v(arm, "sr_jit"), rng)[:3],
                            "change": E1.boot_mean(v(arm, "change"), rng),
                            "sr_jit_by_h": {f"{h:+.0f}": float(v(arm, f"sr_jit_h{h:+.0f}").mean()) for h in E1H.H_VALUES},
                            "sr_p10_by_h": {f"{h:+.0f}": float(v(arm, f"sr_p10_h{h:+.0f}").mean()) for h in E1H.H_VALUES}}
    for ref in CONTRAST_REFS:
        if ref not in res["arms"]:
            continue
        for label, seeds in (("M2_plain 100-119", None), ("M2_plain 100-109", NEW_SEEDS)):
            res["contrasts"].append({"contrast": f"M2_plain - {ref}", "m2_seeds": label,
                                     "jit": E1.boot_diff(v("M2_plain", "sr_jit", seeds), v(ref, "sr_jit"), rng),
                                     "p10": E1.boot_diff(v("M2_plain", "sr_p10", seeds), v(ref, "sr_p10"), rng)})
    json.dump(res, open(os.path.join(OUT, "analysis.json"), "w"), indent=2)
    open(os.path.join(OUT, "tables.md"), "w").write(tables_md(res))
    print(tables_md(res))
    return res


def tables_md(res) -> str:
    ci = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    sci = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
    L = ["| arm | seeds | SR P10 eval_all | SR jittered (E1H set) | change (paired by seed) | jit SR h=-40 / 0 / +30 | P10 SR h=-40 / 0 / +30 |",
         "|---|---:|---|---|---|---|---|"]
    for arm, d in res["arms"].items():
        jh, ph = d["sr_jit_by_h"], d["sr_p10_by_h"]
        L.append(f"| {arm} | {d['n_seeds']} | {ci(d['sr_p10'])} | {ci(d['sr_jit'])} | {sci(d['change'])} | "
                 f"{jh['-40']:.3f} / {jh['+0']:.3f} / {jh['+30']:.3f} | {ph['-40']:.3f} / {ph['+0']:.3f} / {ph['+30']:.3f} |")
    L += ["", "Contrasts (descriptive, unadjusted; independent seed bootstrap per arm):", "",
          "| contrast | M2_plain seeds | jittered Δ [95% CI] | p | P10 eval_all Δ [95% CI] | p |",
          "|---|---|---|---:|---|---:|"]
    for c in res["contrasts"]:
        L.append(f"| {c['contrast']} | {c['m2_seeds']} | {sci(c['jit'])} | {c['jit'][3]:.4f} | "
                 f"{sci(c['p10'])} | {c['p10'][3]:.4f} |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--arm", required=True)
    c.add_argument("--seed", type=int, required=True)
    c.add_argument("--out", default=None)
    sub.add_parser("verify")
    sub.add_parser("run")
    sub.add_parser("analyse")
    args = ap.parse_args(argv)
    if args.cmd == "collect":
        collect(args.arm, args.seed, args.out or os.path.join(OUT, args.arm, f"seed_{args.seed}"))
    elif args.cmd == "verify":
        sys.exit(0 if verify() else 1)
    elif args.cmd == "run":
        run_all()
    else:
        analyse()


if __name__ == "__main__":
    main()
