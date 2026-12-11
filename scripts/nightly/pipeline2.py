"""Unattended pipeline 2: stability confirmation -> equal tuning -> final comparison on layout SC.

  python scripts/nightly/pipeline2.py --ncores 8 [--dry-run]

Resumable: every job goes through scripts/run_job.py (idempotent via JOB_DONE), every extra
eval checks its DONE file, and stage decisions are written to results/P2/decisions.json and
re-used on restart. All selection rules are fixed in code below and in
docs/reports/2026-11-28b/PIPELINE2_PREREG.md, which is written before any result exists.

Stages
  S1  stability: 7 MAPS configs x seeds 100-107, 3600 episodes, train tune_train, eval eval_val
      at {1800, 3600} x {EMA, raw}. Rule R-S1 picks (config, budget, weights).
  T   equal tuning: the same 6-point grid for MAPS-fixed and each baseline, seeds 100-101,
      budget from S1, train tune_train, eval eval_val. Rule R-T picks one config per method.
      IDM: 4 headways, one deterministic run each.
  F   final: every tuned method + MAPS legacy (MAPS*, its 1800-episode canonical budget) +
      MAPS-fixed trained with z = 0, seeds 0-15, train id_train, eval eval_id and eval_all.
  R   reports: compare.py tables + REPORT.md with per-seed distributions and TOST.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# the active venv (cloud .venv) if any, else the Mac venv; MAPS_PY overrides
PY = os.environ.get("MAPS_PY") or (sys.executable if sys.prefix != sys.base_prefix else os.path.expanduser("~/.venvs/maps-resub/bin/python"))
OUT = os.path.join(R, "results", "P2")
MAN = os.path.join(R, "eval_manifests", "SC")
LOG = os.path.join(OUT, "pipeline.log")
DEC = os.path.join(OUT, "decisions.json")

MAPS_BASE = ("--agent-lr 3e-4 --ent-coef 0.05 --gamma 0.99 --gae-lambda 0.95 "
             "--master-reward return_min --worker-reward team")
S1_CONFIGS = {  # stability shortlist (results/stab_screen on S), each = MAPS_BASE + flags
    "legacy": "",
    "fixlp_rs": "--fix-worker-logprob --reward-scale 0.01",
    "ppo_rs": "--n-epochs 4 --batch-size 64 --target-kl 0.02 --reward-scale 0.01",
    "fixlp_lin": "--fix-worker-logprob --lr-schedule linear --lr-floor 0.1",
    "fixlp_rs_lin": "--fix-worker-logprob --reward-scale 0.01 --lr-schedule linear --lr-floor 0.1",
    "fixlp": "--fix-worker-logprob",
    "fixlp_wsample": "--fix-worker-logprob --worker-sample",
}
S1_SEEDS = list(range(100, 108))
S1_EPISODES = 3600
T_SEEDS = [100, 101]
F_SEEDS = list(range(16))
LR_GRID = [1e-4, 3e-4, 1e-3]
ENT_GRID = [0.01, 0.05]
Q_LR_GRID = [1e-4, 5e-4, 1e-3]
EPS_GRID = [450, 900]
IDM_HEADWAYS = [0.5, 1.0, 1.5, 2.5]
PPO_BASELINES = ["central_ppo", "mappo", "ippo", "uncompressed"]
Q_BASELINES = ["qmix", "vdn"]


def log(msg: str) -> None:
    line = f"[{dt.datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def load_dec() -> dict:
    return json.load(open(DEC)) if os.path.exists(DEC) else {}


def save_dec(d: dict) -> None:
    json.dump(d, open(DEC, "w"), indent=2)


# ---------------------------------------------------------------- job execution
def run_job(out, seed, episodes, train_split, evals, extra, eval_arms="trained"):
    if os.path.exists(os.path.join(out, "JOB_DONE")):
        return 0
    cmd = [PY, os.path.join(R, "scripts/run_job.py"), "--out", out, "--seed", str(seed),
           "--episodes", str(episodes), "--layout", "SC", "--train-split", train_split,
           "--eval", evals, "--eval-arms", eval_arms, "--"] + extra.split()
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "ALLOW_UNFROZEN": "1"}
    for attempt in range(2):
        t0 = time.time()
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "pipeline_run.log"), "a") as f:
            rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=R)
        log(f"{'ok ' if rc == 0 else 'FAIL'} rc={rc} {os.path.relpath(out, OUT)} ({(time.time()-t0)/60:.1f} min)")
        if rc == 0:
            return 0
        if rc == 3:  # config drift: never overwrite
            return rc
        # retry once from scratch (keep the failed attempt's log)
        for fn in ("job.json",):
            p = os.path.join(out, fn)
            if os.path.exists(p):
                os.remove(p)
    return rc


def eval_run(run_dir, manifest, ev_out):
    if os.path.exists(os.path.join(ev_out, "DONE")):
        return 0
    cmd = [PY, os.path.join(R, "scripts/eval_job.py"), "--run", run_dir, "--manifest", manifest,
           "--out", ev_out]
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with open(ev_out + ".log", "w") as f:
        rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=R)
    if rc != 0:
        log(f"FAIL eval {os.path.relpath(ev_out, OUT)} rc={rc}")
    return rc


def make_raw_dir(ckpt: str) -> str:
    raw = os.path.join(ckpt, "raw")
    os.makedirs(raw, exist_ok=True)
    for fn in ("config.json", "master_custom_params.pt"):
        if os.path.exists(os.path.join(ckpt, fn)):
            shutil.copy(os.path.join(ckpt, fn), raw)
    for part in ("agent", "master"):
        shutil.copy(os.path.join(ckpt, f"trained_model_raw_{part}.pth"),
                    os.path.join(raw, f"trained_model_{part}.pth"))
    return raw


def s1_job(name, seed):
    out = os.path.join(OUT, "S1", name, f"seed_{seed}")
    extra = f"{MAPS_BASE} {S1_CONFIGS[name]} --ema 0.995 --save-at 1800,3600 --diag-log"
    rc = run_job(out, seed, S1_EPISODES, "tune", "val", extra)
    if rc != 0:
        return rc
    val = os.path.join(MAN, "eval_val.csv")
    for k in (1800, 3600):
        ck = os.path.join(out, f"ckpt_ep{k}")
        if k == 1800:
            rc |= eval_run(ck, val, os.path.join(ck, "eval_val_trained"))
        rc |= eval_run(make_raw_dir(ck), val, os.path.join(ck, "raw", "eval_val_trained"))
    return rc


def pmap(ncores, fn, jobs, dry):
    if dry:
        for j in jobs:
            print("  would run", fn.__name__, j)
        return []
    with cf.ThreadPoolExecutor(ncores) as ex:
        futs = [ex.submit(fn, *j) for j in jobs]
        return [f.result() for f in futs]


# ---------------------------------------------------------------- reading results
def sr_of(ev_dir) -> float | None:
    p = os.path.join(ev_dir, "eval.csv")
    if not os.path.exists(p):
        return None
    return float(pd.read_csv(p)["success_rate"].iloc[0])


def ctt_of(ev_dir) -> float | None:
    p = os.path.join(ev_dir, "eval.csv")
    if not os.path.exists(p):
        return None
    return float(pd.read_csv(p)["censored_travel_time"].iloc[0])


# ---------------------------------------------------------------- rules
def rule_s1() -> dict:
    """R-S1. Candidates = (config, budget in {1800,3600}, weights in {ema,raw}); score = mean
    val SR over the 8 selection seeds (a missing run counts as SR 0).
      1. Reject a config if, for its better weights, mean SR(3600) < mean SR(1800) - 0.05
         and the config's best candidate is at 3600 (late collapse) -- such a config may still
         win at 1800.
      2. Within a config, prefer raw over EMA unless EMA is better by > 0.02; prefer 1800 over
         3600 unless 3600 is better by > 0.03.
      3. Across configs: highest score; if within 0.02 of the best, lower across-seed std;
         then fewer seeds with SR < 0.5; then the order in S1_CONFIGS (simpler first).
    """
    table = {}
    for name in S1_CONFIGS:
        cells = {}
        for k in (1800, 3600):
            for w in ("ema", "raw"):
                xs = []
                for s in S1_SEEDS:
                    run = os.path.join(OUT, "S1", name, f"seed_{s}")
                    if k == 3600 and w == "ema":
                        d = os.path.join(run, "eval_val_trained")
                    else:
                        d = os.path.join(run, f"ckpt_ep{k}", *(["raw"] if w == "raw" else []), "eval_val_trained")
                    v = sr_of(d)
                    xs.append(0.0 if v is None else v)
                cells[f"{k}_{w}"] = xs
        table[name] = cells

    def pick_within(cells):
        m = {c: float(np.mean(v)) for c, v in cells.items()}
        best = {}
        for k in (1800, 3600):
            e, r = m[f"{k}_ema"], m[f"{k}_raw"]
            best[k] = (f"{k}_ema" if e > r + 0.02 else f"{k}_raw")
        c18, c36 = best[1800], best[3600]
        choice = c36 if m[c36] > m[c18] + 0.03 else c18
        collapse = m[c36] < m[c18] - 0.05
        return choice, m, collapse

    ranked = []
    for i, (name, cells) in enumerate(table.items()):
        choice, m, collapse = pick_within(cells)
        xs = np.array(cells[choice])
        ranked.append({"config": name, "cell": choice, "score": m[choice], "std": float(xs.std(ddof=1)),
                       "n_below_0.5": int((xs < 0.5).sum()), "collapse_3600": bool(collapse),
                       "order": i, "means": m, "per_seed": cells})
    top = max(r["score"] for r in ranked)
    pool = [r for r in ranked if r["score"] >= top - 0.02]
    pool.sort(key=lambda r: (round(r["std"], 3), r["n_below_0.5"], r["order"]))
    win = pool[0]
    budget, weights = win["cell"].split("_")
    return {"winner": win["config"], "budget": int(budget), "weights": weights,
            "winner_flags": S1_CONFIGS[win["config"]], "ranked": ranked}


def t_grid(method):
    if method == "maps":
        return [(f"lr{lr:g}_ent{e:g}", f"--agent-lr {lr:g} --ent-coef {e:g}") for lr in LR_GRID for e in ENT_GRID]
    if method in PPO_BASELINES:
        return [(f"lr{lr:g}_ent{e:g}", f"--method {method} --lr {lr:g} --ent-coef {e:g}") for lr in LR_GRID for e in ENT_GRID]
    if method in Q_BASELINES:
        return [(f"lr{lr:g}_eps{k}", f"--method {method} --lr {lr:g} --eps-decay-episodes {k}") for lr in Q_LR_GRID for k in EPS_GRID]
    if method == "idm":
        return [(f"hw{h:g}", f"--method idm --idm-headway {h:g}") for h in IDM_HEADWAYS]
    raise ValueError(method)


def maps_fixed_extra(s1, grid_args):
    """MAPS-fixed args: the S1 winner's stability flags, with lr/ent taken from grid_args."""
    base = MAPS_BASE.replace("--agent-lr 3e-4 ", "").replace("--ent-coef 0.05 ", "")
    ema = "--ema 0.995" if s1["weights"] == "ema" else ""
    return f"{base} {grid_args} {s1['winner_flags']} {ema}".strip()


def rule_t(method) -> dict:
    """R-T. Highest mean val SR over the tuning seeds; within 0.02 of the best, lower mean
    censored travel time; then grid order."""
    rows = []
    seeds = [100] if method == "idm" else T_SEEDS
    for i, (tag, args) in enumerate(t_grid(method)):
        srs, ctts = [], []
        for s in seeds:
            d = os.path.join(OUT, "T", method, tag, f"seed_{s}", "eval_val_trained")
            v, c = sr_of(d), ctt_of(d)
            srs.append(0.0 if v is None else v)
            ctts.append(50.0 if c is None else c)
        rows.append({"tag": tag, "args": args, "sr": float(np.mean(srs)), "ctt": float(np.mean(ctts)),
                     "per_seed": srs, "order": i})
    top = max(r["sr"] for r in rows)
    pool = sorted([r for r in rows if r["sr"] >= top - 0.02], key=lambda r: (r["ctt"], r["order"]))
    return {"winner": pool[0]["tag"], "args": pool[0]["args"], "rows": rows}


# ---------------------------------------------------------------- stages
def stage_s1(a, dec):
    if "S1" in dec:
        log("S1 decided earlier; skipping")
        return
    log(f"S1 start: {len(S1_CONFIGS)} configs x {len(S1_SEEDS)} seeds x {S1_EPISODES} episodes")
    jobs = [(n, s) for s in S1_SEEDS for n in S1_CONFIGS]  # interleave configs
    pmap(a.ncores, s1_job, jobs, a.dry_run)
    if a.dry_run:
        return
    dec["S1"] = rule_s1()
    save_dec(dec)
    s = dec["S1"]
    log(f"S1 decision: {s['winner']} at {s['budget']} episodes, {s['weights']} weights")


def stage_t(a, dec):
    if "T" in dec:
        log("T decided earlier; skipping")
        return
    s1 = dec.get("S1", {"winner_flags": "<S1>", "budget": 3600, "weights": "ema"})
    budget = s1["budget"]
    methods = ["maps"] + PPO_BASELINES + Q_BASELINES + ["idm"]
    jobs = []
    for m in methods:
        for tag, args in t_grid(m):
            extra = maps_fixed_extra(s1, args) if m == "maps" else args
            for s in ([100] if m == "idm" else T_SEEDS):
                jobs.append((os.path.join(OUT, "T", m, tag, f"seed_{s}"), s, budget, "tune", "val", extra))
    log(f"T start: {len(jobs)} jobs at {budget} episodes")
    pmap(a.ncores, run_job, jobs, a.dry_run)
    if a.dry_run:
        return
    dec["T"] = {m: rule_t(m) for m in methods}
    save_dec(dec)
    log("T decisions: " + ", ".join(f"{m}={d['winner']}" for m, d in dec["T"].items()))


def f_arms(dec):
    s1 = dec.get("S1", {"winner_flags": "<S1>", "budget": 3600, "weights": "ema"})
    t = dec.get("T", {})
    budget = s1["budget"]
    arms = {}
    maps_args = t.get("maps", {}).get("args", "--agent-lr 3e-4 --ent-coef 0.05")
    arms["maps_fixed"] = (budget, maps_fixed_extra(s1, maps_args), F_SEEDS)
    arms["maps_fixed_zero_z"] = (budget, maps_fixed_extra(s1, maps_args) + " --proto-plan zero", F_SEEDS)
    arms["maps_legacy"] = (1800, MAPS_BASE, F_SEEDS)
    for m in PPO_BASELINES + Q_BASELINES:
        arms[m] = (budget, t.get(m, {}).get("args", f"--method {m}"), F_SEEDS)
    arms["idm"] = (budget, t.get("idm", {}).get("args", "--method idm"), [0])
    return arms


def stage_f(a, dec):
    arms = f_arms(dec)
    dec["F_arms"] = {k: {"episodes": v[0], "args": v[1], "seeds": v[2]} for k, v in arms.items()}
    if not a.dry_run:
        save_dec(dec)
    jobs = []
    for s in F_SEEDS:  # seed-major so every arm gets its early seeds first
        for arm, (ep, extra, seeds) in arms.items():
            if s in seeds:
                jobs.append((os.path.join(OUT, "F", arm, f"seed_{s}"), s, ep, "id", "id,all", extra))
    log(f"F start: {len(jobs)} jobs")
    pmap(a.ncores, run_job, jobs, a.dry_run)


def stage_r(a, dec):
    if a.dry_run:
        return
    rep = os.path.join(R, "docs", "reports", "2026-11-28b")
    os.makedirs(rep, exist_ok=True)
    for ev in ("eval_id_trained", "eval_all_trained"):
        subprocess.call([PY, os.path.join(R, "scripts/analysis/compare.py"), "--results",
                         os.path.join(OUT, "F"), "--eval", ev, "--reference", "maps_fixed",
                         "--out", os.path.join(rep, f"F_{ev}_stats.md")], cwd=R)
    subprocess.call([PY, os.path.join(R, "scripts/nightly/pipeline2_report.py")], cwd=R)
    log("R done")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ncores", type=int, default=8)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--stages", default="S1,T,F,R")
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dec = load_dec()
    log(f"pipeline2 start stages={a.stages} dry={a.dry_run}")
    for st in a.stages.split(","):
        {"S1": stage_s1, "T": stage_t, "F": stage_f, "R": stage_r}[st](a, dec)
    if not a.dry_run:
        open(os.path.join(OUT, "PIPELINE_DONE"), "w").write(dt.datetime.now().isoformat() + "\n")
    log("pipeline2 finished")


if __name__ == "__main__":
    sys.exit(main())
