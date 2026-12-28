"""Rounds RZ12, RW10 and RWD10: the realistic conditions of RW12 without MAPS's message, at 10 cars, and on the double intersection.
Round CMR12: HAMMER, COPA and central control in the same conditions (plan: 2026-12-26-make-plans-closest.py; "mix", new patterns and ideal only).
Round IMR12: MAPS's networks trained only to copy the scheduler, in the same conditions (docs/reports/2026-12-27/2026-12-27-preregistration-copying-realistic.md).
Round RM10: MAPS with and without its message at 10 cars again, 50 new seeds each (docs/reports/2026-12-27/2026-12-27-preregistration-message-realistic-10.md).

Rounds SA12, SA10 and SAD10: Social-Attention in the same conditions (docs/reports/2026-12-28/2026-12-28-preregistration-social-attention-realistic.md).
Rounds QT12, QT10, QTD10 (MAPS against QMIX trained in ideal conditions), CR10, CRD10 (COPA, central control and copying the scheduler) and HR10,
HR12, HRD10 (HAMMER): docs/reports/2026-12-29/2026-12-29-preregistration-gaps.md; their training plans come from 2026-12-29-make-plans-gaps.py.

  python scripts/cluster/2026-12-26-realistic-more.py --plan                    writes the three training plans
  python scripts/cluster/2026-12-26-realistic-more.py --test RW10 --workers W   every test evaluation of a round (skips finished ones)
  python scripts/cluster/2026-12-26-realistic-more.py --missing RW10
  python scripts/cluster/2026-12-26-realistic-more.py --read RW10               (refuses while evaluations are missing)

Plan: docs/reports/2026-12-26/2026-12-26-preregistration-realistic-more.md. Trained models: results/SS/<round>/<arm>/seed_<s> of this clone; RW12's
MAPS models: MAPS_RW12 (its clone); those of RW10 and RWD10 for the SA rounds: MAPS_RW10; RM10's: MAPS_RM10; MC12's QMIX models: MAPS_MC12; models trained in ideal conditions: MAPS_CLONES, as in round NP.
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
spec = importlib.util.spec_from_file_location("realistic", os.path.join(R, "scripts/cluster/2026-12-26-realistic.py"))
rw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rw)
CLONES = os.path.expanduser(os.environ.get("MAPS_CLONES", "~/projects"))
MARGIN = " --aux-fcfs-margin 1.0"      # the scheduler of the double intersection, as in D10


def conditions(pool, new):
    c = {"mix": (pool, "eval_id", "mix", 5), "mild": (pool, "eval_id", "mild", 5), "ideal": (pool, "eval_id", "", 1),
         **{w: (pool, "eval_id", w, 2) for w in rw.SINGLE}}
    return {**c, "new_patterns_mix": (new, "eval_all", "mix", 1)} if new else c


ROUNDS = {
    "RZ12": dict(n=12, layout="SC12RW", new="SC12NRW", seeds=range(4900, 4920), arms=("zero_real",), extra="", margin=0.25),
    "RW10": dict(n=10, layout="SC10RW", new="SC10NRW", seeds=range(4920, 4940), arms=("maps_real", "qmix_real", "zero_real"), extra="", margin=0.25),
    "RWD10": dict(n=10, layout="DI10RW", new=None, seeds=range(4940, 4960), arms=("maps_real", "qmix_real", "zero_real"), extra=MARGIN, margin=1.0),
    "RM10": dict(n=10, layout="SC10RW", new="SC10NRW", seeds=range(5500, 5550), arms=("maps_real", "zero_real"), extra="", margin=0.25),
    "IMR12": dict(n=12, layout="SC12RW", new="SC12NRW", seeds=range(5600, 5620), arms=("imitate_real",), extra="", margin=0.25),
    "SA12": dict(n=12, layout="SC12RW", new="SC12NRW", seeds=range(5700, 5720), arms=("social_real",), extra="", margin=0.25),
    "SA10": dict(n=10, layout="SC10RW", new="SC10NRW", seeds=range(5720, 5740), arms=("social_real",), extra="", margin=0.25),
    "SAD10": dict(n=10, layout="DI10RW", new=None, seeds=range(5740, 5760), arms=("social_real",), extra=MARGIN, margin=1.0),
    "CMR12": dict(n=12, layout="SC12RW", new="SC12NRW", seeds=None, arms=("hammer_real", "copa_real", "central_q_real"), margin=0.25,
                  arm_seeds={a: range(5100 + 20 * i, 5120 + 20 * i) for i, a in enumerate(("hammer_real", "copa_real", "central_q_real"))}),
}
# The rounds of 29 December. from_: {method: (round, folder, seeds, environment variable with its clone)}: models trained in another round.
_S = dict(layout="SC10RW", new="SC10NRW", extra="", margin=0.25, n=10, arms=(), seeds=())
_D = {**_S, "layout": "DI10RW", "new": None, "extra": MARGIN, "margin": 1.0}
_M = {12: {"maps_real": ("RW12", "maps_real", rw.SEEDS, "MAPS_RW12")}, 10: {"maps_real": ("RW10", "maps_real", range(4920, 4940), "MAPS_RW10")},
      "D": {"maps_real": ("RWD10", "maps_real", range(4940, 4960), "MAPS_RW10")}, 50: {"maps_real": ("RM10", "maps_real", range(5500, 5550), "MAPS_RM10")}}
_T = ("copa_real", "central_q_real", "imitate_real")
GAPS = {
    "QT12": {**_S, "n": 12, "layout": "SC12RW", "new": "SC12NRW", "from_": {**_M[12], "qmix_ideal": ("MC12", "qmix", range(4400, 4450), "MAPS_MC12")}},
    "QT10": {**_S, "arms": ("qmix_ideal",), "seeds": range(5960, 6000), "from_": _M[50]},
    "QTD10": {**_D, "arms": ("qmix_ideal",), "seeds": range(6000, 6020), "from_": _M["D"]},
    "CR10": {**_S, "arms": _T, "arm_seeds": {a: range(6020 + 20 * i, 6040 + 20 * i) for i, a in enumerate(_T)}, "from_": _M[10]},
    "CRD10": {**_D, "arms": _T, "arm_seeds": {a: range(6080 + 20 * i, 6100 + 20 * i) for i, a in enumerate(_T)}, "from_": _M["D"]},
    "HR12": {**_S, "n": 12, "layout": "SC12RW", "new": "SC12NRW", "arms": ("hammer_real",), "seeds": range(6300, 6320), "from_": _M[12]},
    "HR10": {**_S, "arms": ("hammer_real",), "seeds": range(6320, 6340), "from_": _M[10]},
    "HRD10": {**_D, "arms": ("hammer_real",), "seeds": range(6340, 6360), "from_": _M["D"]},
}
ROUNDS.update(GAPS)
SOCIAL = {"SA12": "RW12", "SA10": "RW10", "SAD10": "RWD10"}      # the round whose MAPS models each one is compared with
DAY = {"RM10": "2026-12-27", "IMR12": "2026-12-27", **{r: "2026-12-28" for r in SOCIAL}}


def plan():
    main = json.load(open(os.path.join(R, "docs/reports/2026-12-25/2026-12-25-MC12.json")))
    old = json.load(open(os.path.join(R, "docs/reports/2026-12-25/2026-12-25-OB10.json")))
    for rnd, c in ROUNDS.items():
        if rnd == "CMR12" or rnd in GAPS:
            continue
        real = {"maps_real": main["arms"]["q_both"] + c["extra"] + rw.WORLD + rw.CHANNEL, "qmix_real": main["arms"]["qmix"] + rw.WORLD}
        real["imitate_real"] = real["maps_real"] + " --imitate sched"
        real["zero_real"] = real["maps_real"] + " --z-override zero"
        real["social_real"] = old["arms"]["social_attention"] + rw.WORLD      # receives no messages, so no channel
        arms, seeds = {a: real[a] for a in c["arms"]}, list(c["seeds"])
        jobs = [(a, s) for s in seeds for a in arms]
        p = {**{k: main[k] for k in ("episodes", "train_split", "evals", "snapshot_at", "snapshot_evals")}, "round": rnd, "layout": c["layout"],
             "arms": arms, "seeds": seeds, "arm_seeds": {a: seeds for a in arms}, "alpha_one_sided": rw.ALPHA,
             "analyse": "scripts/cluster/2026-12-26-realistic-more.py", "families": [], "sources": {a: [[rnd, a, seeds]] for a in arms},
             "cpu_pin": "Gil's Mac only; never pooled with cluster runs", "shards": [jobs[k:k + 2] for k in range(0, len(jobs), 2)]}
        day = DAY.get(rnd, "2026-12-26")
        json.dump(p, open(os.path.join(R, f"docs/reports/{day}/{day}-{rnd}.json"), "w"), indent=1)
        print(rnd, len(jobs), "runs", len(p["shards"]), "tasks")


def models(rnd):
    """(method, seed, run folder, conditions)"""
    c, cond = ROUNDS[rnd], tuple(conditions(ROUNDS[rnd]["layout"], ROUNDS[rnd]["new"]))
    if rnd in ("CMR12", "RM10", "IMR12", *SOCIAL, *GAPS):
        cond = tuple(x for x in ("mix", "ideal", "new_patterns_mix") if x in cond)
    out = [("scheduler", 0, None, cond)]
    out += [(a, s, os.path.join(R, "results/SS", rnd, a, f"seed_{s}"), cond) for a in c["arms"] for s in c.get("arm_seeds", {}).get(a, c["seeds"])]
    for m, (src, arm, seeds, var) in c.get("from_", {}).items():
        base = os.path.expanduser(os.environ.get(var, R))
        out += [(m, s, os.path.join(base, "results/SS", src, arm, f"seed_{s}"), cond) for s in seeds]
    if rnd in ("SA10", "SAD10"):
        base, src = os.path.expanduser(os.environ.get("MAPS_RW10", R)), SOCIAL[rnd]
        out += [("maps_real", s, os.path.join(base, "results/SS", src, "maps_real", f"seed_{s}"), cond) for s in ROUNDS[src]["seeds"]]
    if rnd in ("RZ12", "CMR12", "IMR12", "SA12"):
        base = os.path.expanduser(os.environ.get("MAPS_RW12", R))
        out += [("maps_real", s, os.path.join(base, "results/SS/RW12/maps_real", f"seed_{s}"), cond) for s in rw.SEEDS]
    if rnd == "RW10":
        out += [({"q_both": "maps_ideal", "qmix": "qmix_ideal"}[m], s, run, ("mix", "new_patterns_mix"))
                for n, m, s, run in rw.load("2026-12-25-new-patterns").models() if n == 10 and m in ("q_both", "qmix")]
    return out


def evaluations(rnd):
    cond = conditions(ROUNDS[rnd]["layout"], ROUNDS[rnd]["new"])
    order = list(cond)
    return sorted([(m, s, run, c, d) for m, s, run, cs in models(rnd) for c in cs for d in range(cond[c][3])],
                  key=lambda t: (order.index(t[3]), t[4], t[1]))


def folder(rnd, m, s, c, d):
    return os.path.join(R, "results/SS", rnd + "T", m, f"seed_{s}", f"{c}_{d}")


def missing(rnd):
    return [t for t in evaluations(rnd) if not os.path.exists(os.path.join(folder(rnd, t[0], t[1], t[3], t[4]), "DONE"))]


def evaluate(rnd, t):
    sys.path[:0] = [p for p in (R,) if p not in sys.path]
    from src.experiment.scenario_registry import layout_env_vars
    m, s, run, c, d = t
    pool, split, world, _ = conditions(ROUNDS[rnd]["layout"], ROUNDS[rnd]["new"])[c]
    man, out = os.path.join(R, "eval_manifests", pool, split + ".csv"), folder(rnd, m, s, c, d)
    env = {**os.environ, **layout_env_vars(pool), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    if m == "scheduler":
        cmd = [sys.executable, os.path.abspath(__file__), "--one-scheduler", str(ROUNDS[rnd]["margin"]), world or "-", str(d), man, out]
    else:
        cmd = [sys.executable, os.path.join(R, "scripts/eval_job.py"), "--run", run, "--manifest", man, "--out", out,
               *(["--world", world, "--world-draw", str(d)] if world else [])]
    return subprocess.call(cmd, env=env, cwd=R, stdout=subprocess.DEVNULL)


def one_scheduler(margin, world, d, manifest, out):
    """The scheduler that makes MAPS's labels on this road. Nobody tells it about the conditions."""
    sys.path[:0] = [R, os.path.join(R, "scripts")]
    import eval_job
    import src.baseline.common as common
    from src.baseline.rb_sched import make_scheduler
    policy = make_scheduler(margin=float(margin), box=11.0)
    common.load_policy = lambda run_dir, cfg: policy.greedy_act
    os.makedirs(out, exist_ok=True)
    cfg = {"method": "fcfs", "args": {"seed": 0, "method": "fcfs"}, "env_id": "RELintersection-v0", "git_sha": eval_job._git_head()}
    args = argparse.Namespace(run=out, manifest=manifest, out=out, proto_plan="auto", method="fcfs", obs_noise_pos=0.0, obs_noise_vel=0.0,
                              z_latency=0, z_loss_p=0.0, master_sampled=False, reps=10, limit=0, force=True,
                              world="" if world == "-" else world, world_draw=int(d))
    eval_job.run_baseline(args, cfg, out, out)


def read(rnd):
    left = missing(rnd)
    if left:
        sys.exit(f"{len(left)} evaluations are missing; nothing is read")
    cond, ms = conditions(ROUNDS[rnd]["layout"], ROUNDS[rnd]["new"]), models(rnd)
    csv = lambda m, s, c, d: pd.read_csv(os.path.join(folder(rnd, m, s, c, d), "episodes.csv"))  # noqa: E731
    rw.scores = lambda m, c: np.array([np.concatenate([csv(m, s, c, d).success.to_numpy() for d in range(cond[c][3])])
                                       for mm, s, _, cs in ms if mm == m and c in cs], float)
    rw.templates = lambda c: np.tile(pd.factorize(csv("scheduler", 0, c, 0).scenario_id.astype(str).str.split(":").str[1])[0], cond[c][3])
    rng = np.random.default_rng(0)
    against = {"RZ12": ("zero_real",), "RM10": ("zero_real",), "IMR12": ("imitate_real",), "CMR12": ROUNDS["CMR12"]["arms"],
               **{r: ("social_real",) for r in SOCIAL}, **{r: c["arms"] or ("qmix_ideal",) for r, c in GAPS.items()}}.get(rnd, ("scheduler", "qmix_real", "zero_real"))
    used = [c for c in cond if any(c in m[3] for m in ms)]
    res, lines = {}, [f"# {rnd}: realistic conditions, {ROUNDS[rnd]['n']} cars, {ROUNDS[rnd]['layout']}", ""]
    for name, c in (("primary", "mix"), ("secondary", "new_patterns_mix")):
        if c not in cond:
            continue
        rows = [rw.compare(c, "maps_real", b, rng) for b in against]
        for r, hb, ht in zip(rows, rw.holm([r["p_boot"] for r in rows]), rw.holm([r["p_t"] for r in rows])):
            r.update(h_boot=hb, h_t=ht, significant=bool(hb < rw.ALPHA and ht < rw.ALPHA))
        res[name] = rows
        lines += [f"## {name} family (one-sided, alpha {rw.ALPHA}, Holm over {len(rows)})", "", *rw.table(rows, True), ""]
    rest = [rw.compare(c, "maps_real", b, rng) for c in used if c not in ("mix", "new_patterns_mix") for b in against]
    rest += [rw.compare(c, a, "scheduler", rng) for c in used for a in (against if rnd in ("CMR12", "IMR12", *SOCIAL, *GAPS) else ("zero_real",))]
    if rnd in ("RM10", "IMR12", *SOCIAL, *GAPS):
        rest += [rw.compare(c, "maps_real", "scheduler", rng) for c in used]
    if rnd == "RW10":
        rest += [rw.compare(c, "maps_real", b, rng) for c in ("mix", "new_patterns_mix") for b in ("maps_ideal", "qmix_ideal")]
    res["described"] = rest
    lines += ["## Everything else (described, no tests)", "", *rw.table(rest, False)]
    root = os.path.join(R, "results/SS", rnd + "T")
    json.dump(res, open(os.path.join(root, f"{rnd}T.json"), "w"), indent=1)
    open(os.path.join(root, f"{rnd}T.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    for x in ("test", "missing", "read"):
        ap.add_argument("--" + x, choices=tuple(ROUNDS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--one-scheduler", nargs=5)
    a = ap.parse_args()
    if a.one_scheduler:
        one_scheduler(*a.one_scheduler)
    elif a.plan:
        plan()
    elif a.test:
        absent = [t[2] for t in models(a.test) if t[2] and not os.path.exists(os.path.join(t[2], "model.pt"))]
        if absent:
            sys.exit(f"{len(absent)} models are missing, e.g. {absent[0]}")
        with ThreadPoolExecutor(a.workers) as ex:
            sys.exit(max(ex.map(lambda t: evaluate(a.test, t), missing(a.test)), default=0))
    elif a.missing:
        print(len(missing(a.missing)), "of", len(evaluations(a.missing)), "missing")
    elif a.read:
        read(a.read)
