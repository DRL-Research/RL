"""
E5: evaluate the rule-based infrastructure baselines (eval-only, deterministic, no training).

  rules: fcfs           AIM-style FCFS reservation manager (src/baseline/fcfs.py)
         traffic_light  fixed-time 2-phase light (src/baseline/traffic_light.py)
         idm            the existing "IDM" rule (src/baseline/idm.py), for reference

Uses scripts/eval_job.py's baseline loop unchanged (same manifest rows, seeds, hidden-value
reps, EpisodeProbe, episodes.csv / eval.csv / DONE), only the policy object is supplied here.

  python scripts/evaluation/eval_rules.py --rule fcfs --layout SC --split eval_val \\
      --param margin=0.5 --param box=11 --out results/E5/tune/fcfs/m0.5_b11/SC/eval_val
  python scripts/evaluation/eval_rules.py --rule fcfs --layout SCH --split eval_id   # -> results/E5/fcfs/SCH/eval_id
  python scripts/evaluation/eval_rules.py --tune fcfs      # the prereg grid on SC eval_val, writes tune.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
for _p in (_REPO, os.path.join(_REPO, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pandas as pd  # noqa: E402

# Pre-registered grids (docs/reports/2026-12-04/e5/E5_PREREG.md), in tie-break order.
GRIDS = {
    "fcfs": [{"margin": m, "box": b} for m, b in itertools.product((0.25, 0.75, 1.5), (11.0, 14.0, 18.0))],
    "traffic_light": [{"cycle": c, "split": s} for c, s in itertools.product((6.0, 10.0, 16.0), (0.35, 0.5, 0.65))],
}
E5_ROOT = os.path.join(_REPO, "results", "E5")


def make_policy(rule: str, params: dict):
    if rule == "fcfs":   # on the roundabout (MAPS_ROAD) the roundabout scheduler (src/baseline/rb_sched.py)
        from src.baseline.rb_sched import make_scheduler
        weak = {k[len("corrupt_"):]: params[k] for k in params if k.startswith("corrupt_")}
        base = make_scheduler(**{k: v for k, v in params.items() if not k.startswith("corrupt")})
        if params.get("corrupt"):   # the scheduler that makes the labels of --aux-corrupt, driving the cars itself
            from src.baseline.weak_sched import WeakScheduler
            return WeakScheduler(base, params["corrupt"], **weak)
        return base
    if rule == "traffic_light":
        from src.baseline.traffic_light import FixedTimeLightPolicy
        return FixedTimeLightPolicy(**params)
    if rule == "idm":
        from src.baseline.idm import IDMPolicy
        return IDMPolicy(**params)
    raise ValueError(rule)


def evaluate(rule: str, layout: str, split: str, params: dict, out: str, limit: int = 0, force: bool = False,
             manifest: str = "") -> dict:
    """Run one rule on one manifest via eval_job.run_baseline with the policy injected."""
    import eval_job
    import src.baseline.common as common

    out = os.path.abspath(out)
    if os.path.exists(os.path.join(out, "DONE")) and not force:
        print(f"[skip] {out} already has DONE")
        return pd.read_csv(os.path.join(out, "eval.csv")).iloc[0].to_dict()
    os.makedirs(out, exist_ok=True)
    cfg = {"method": rule, "args": {"seed": 0, "method": rule, **params}, "hierarchy_mode": "baseline",
           "env_id": "RELintersection-v0", "git_sha": eval_job._git_head(), "experiment": "E5"}
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    policy = make_policy(rule, params)
    orig = common.load_policy
    common.load_policy = lambda run_dir, c: policy.greedy_act
    try:
        args = argparse.Namespace(
            run=out, manifest=manifest or os.path.join(_REPO, "eval_manifests", layout, f"{split}.csv"), out=out,
            proto_plan="auto", method=rule, obs_noise_pos=0.0, obs_noise_vel=0.0, z_latency=0, z_loss_p=0.0,
            master_sampled=False, reps=0, limit=limit, force=True)
        return eval_job.run_baseline(args, cfg, out, out)
    finally:
        common.load_policy = orig


def tune(rule: str, force: bool = False) -> dict:
    """Prereg grid on SC eval_val; pick max SR, then min collisions, then min mean ATT, then grid order."""
    from_rows = []
    for k, params in enumerate(GRIDS[rule]):
        tag = "_".join(f"{a}{b:g}" for a, b in params.items())
        out = os.path.join(E5_ROOT, "tune", rule, tag, "SC", "eval_val")
        s = evaluate(rule, "SC", "eval_val", params, out, force=force)
        e = pd.read_csv(os.path.join(out, "episodes.csv"))
        att = att_own_successes(e)
        from_rows.append({"k": k, "params": params, "sr": float(e.success.mean()),
                          "coll": float(e.collision.mean()), "att": att, "n": len(e)})
    best = sorted(from_rows, key=lambda r: (-r["sr"], r["coll"], r["att"] if r["att"] == r["att"] else 1e9,
                                            r["k"]))[0]
    res = {"rule": rule, "grid": from_rows, "selected": best["params"]}
    with open(os.path.join(E5_ROOT, "tune", rule, "tune.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
    return res


def att_own_successes(e: pd.DataFrame) -> float:
    """ATT as in paper_table.py: mean per-vehicle arrival step over the successful episodes."""
    vals = []
    for s in e.loc[e.success == 1, "per_vehicle_arrival_step"]:
        vals += [x for x in json.loads(str(s).replace("None", "null").replace("nan", "null")) if x is not None]
    return float(sum(vals) / len(vals)) if vals else float("nan")


def selected_params(rule: str) -> dict:
    if rule == "idm":
        return {"headway": 1.5, "radius": 50.0, "box": 10.0}   # src/baseline/idm.py defaults (P2-tuned)
    path = os.path.join(E5_ROOT, "tune", rule, "tune.json")
    if not os.path.exists(path):
        raise SystemExit(f"{path} missing: run --tune {rule} first")
    return json.load(open(path))["selected"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rule", choices=("fcfs", "traffic_light", "idm"))
    ap.add_argument("--layout", default="SC")
    ap.add_argument("--split", default="eval_id")
    ap.add_argument("--param", action="append", default=[], help="k=v (float); default: the tuned values")
    ap.add_argument("--out", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--manifest", default="", help="explicit manifest (development smoke runs only)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--tune", choices=tuple(GRIDS))
    a = ap.parse_args(argv)
    if a.tune:
        tune(a.tune, a.force)
        return
    params = dict((kv.split("=")[0], float(kv.split("=")[1])) for kv in a.param) if a.param else selected_params(a.rule)
    out = a.out or os.path.join(E5_ROOT, a.rule, a.layout, a.split)
    evaluate(a.rule, a.layout, a.split, params, out, a.limit, a.force, a.manifest)


if __name__ == "__main__":
    main()
