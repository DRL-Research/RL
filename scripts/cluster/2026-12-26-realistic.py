"""Round RW12: MAPS and QMIX trained in realistic conditions, tested against the scheduler in realistic conditions.

  python scripts/cluster/2026-12-26-realistic.py --plan               writes the training plan (docs/reports/2026-12-26/2026-12-26-RW12.json)
  python scripts/cluster/2026-12-26-realistic.py --test --workers W   every test evaluation (after training; skips finished ones)
  python scripts/cluster/2026-12-26-realistic.py --missing            evaluations without a DONE file
  python scripts/cluster/2026-12-26-realistic.py --read               tests and tables (refuses while evaluations are missing)

Plan: docs/reports/2026-12-26/2026-12-26-preregistration-realistic.md
Trained models: results/SS/RW12/<arm>/seed_<s> of this clone. Models trained in ideal conditions: MAPS_CLONES, as in round NP.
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
from scipy import stats

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
OUT = os.path.join(R, "results/SS/RW12T")
PLAN = os.path.join(R, "docs/reports/2026-12-26/2026-12-26-RW12.json")
N, SEEDS, ALPHA, B = 12, list(range(4860, 4880)), 0.025, 100_000


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), os.path.join(R, "scripts/cluster", name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


WORLD = " --train-noise-pos 2 --train-noise-vel 1 --train-dyn 0.5 --train-uncontrolled 2"
CHANNEL = " --z-train-latency 2 --z-train-loss 0.5 --label-at-use"
SINGLE = ("noise", "dynamics", "uncontrolled", "delay", "loss")
# condition -> (manifest folder, manifest, --world, draws)
COND = {"mix": ("SC12RW", "eval_id", "mix", 5), "mild": ("SC12RW", "eval_id", "mild", 5), "ideal": ("SC12RW", "eval_id", "", 1),
        **{w: ("SC12RW", "eval_id", w, 2) for w in SINGLE}, "new_patterns_mix": ("SC12NRW", "eval_all", "mix", 1)}
IDEAL_COND = ("mix", "mild", "new_patterns_mix")      # what the models trained in ideal conditions are tested on


def plan():
    eq = load("2026-12-25-make-plans-accept").eq
    main = json.load(open(os.path.join(R, "docs/reports/2026-12-25/2026-12-25-MC12.json")))
    arms = {"maps_real": main["arms"]["q_both"] + WORLD + CHANNEL, "qmix_real": main["arms"]["qmix"] + WORLD}
    jobs = [(a, s) for s in SEEDS for a in arms]
    p = {**{k: main[k] for k in ("episodes", "train_split", "evals", "snapshot_at", "snapshot_evals")}, "round": "RW12", "layout": "SC12RW",
         "arms": arms, "seeds": SEEDS, "arm_seeds": {a: SEEDS for a in arms}, "alpha_one_sided": ALPHA,
         "analyse": "scripts/cluster/2026-12-26-realistic.py", "families": [[["maps_real", "qmix_real"]]],
         "sources": {a: [["RW12", a, SEEDS]] for a in arms}, "cpu_pin": "Gil's Mac only (both arms); never pooled with cluster runs",
         "shards": [jobs[k:k + 2] for k in range(0, len(jobs), 2)]}
    assert eq
    json.dump(p, open(PLAN, "w"), indent=1)
    print(len(jobs), "runs", len(p["shards"]), "tasks")


def models():
    """(method, seed, run folder, conditions)"""
    out = [("scheduler", 0, None, tuple(COND))]
    out += [(a, s, os.path.join(R, "results/SS/RW12", a, f"seed_{s}"), tuple(COND)) for a in ("maps_real", "qmix_real") for s in SEEDS]
    return out + [({"q_both": "maps_ideal", "qmix": "qmix_ideal"}[m], s, run, IDEAL_COND)
                  for n, m, s, run in load("2026-12-25-new-patterns").models() if n == N and m in ("q_both", "qmix")]


def evaluations():
    order = list(COND)
    e = [(m, s, run, c, d) for m, s, run, cs in models() for c in cs for d in range(COND[c][3])]
    return sorted(e, key=lambda t: (order.index(t[3]), t[4], t[1]))


def folder(m, s, c, d):
    return os.path.join(OUT, m, f"seed_{s}", f"{c}_{d}")


def flags(c, d):
    return ["--world", COND[c][2], "--world-draw", str(d)] if COND[c][2] else []


def evaluate(t):
    m, s, run, c, d = t
    out = folder(m, s, c, d)
    if os.path.exists(os.path.join(out, "DONE")):
        return 0
    man = os.path.join(R, "eval_manifests", COND[c][0], COND[c][1] + ".csv")
    env = {**os.environ, "MAPS_N_CTRL": str(N), "MAPS_N_SLOTS": str(N), "MAPS_POS_RANGE": "200", "MAPS_VEL_RANGE": "30",
           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    if m == "scheduler":
        cmd = [sys.executable, os.path.abspath(__file__), "--one-scheduler", c, str(d), man, out]
    else:
        cmd = [sys.executable, os.path.join(R, "scripts/eval_job.py"), "--run", run, "--manifest", man, "--out", out, *flags(c, d)]
    return subprocess.call(cmd, env=env, cwd=R, stdout=subprocess.DEVNULL)


def one_scheduler(c, d, manifest, out):
    """The scheduler that makes MAPS's labels, in the evaluation loop of the models. Nobody tells it about the conditions."""
    sys.path[:0] = [R, os.path.join(R, "scripts")]
    import eval_job
    import src.baseline.common as common
    from src.baseline.fcfs import FCFSReservationPolicy
    policy = FCFSReservationPolicy(margin=0.25, box=11.0)
    common.load_policy = lambda run_dir, cfg: policy.greedy_act
    os.makedirs(out, exist_ok=True)
    cfg = {"method": "fcfs", "args": {"seed": 0, "method": "fcfs"}, "env_id": "RELintersection-v0", "git_sha": eval_job._git_head()}
    args = argparse.Namespace(run=out, manifest=manifest, out=out, proto_plan="auto", method="fcfs", obs_noise_pos=0.0, obs_noise_vel=0.0,
                              z_latency=0, z_loss_p=0.0, master_sampled=False, reps=10, limit=0, force=True,
                              world=COND[c][2], world_draw=int(d))
    eval_job.run_baseline(args, cfg, out, out)


def scores(m, c):
    """Success by (training seed, episode)."""
    rows = [np.concatenate([pd.read_csv(os.path.join(folder(m, s, c, d), "episodes.csv")).success.to_numpy() for d in range(COND[c][3])])
            for mm, s, _, cs in models() if mm == m and c in cs]
    return np.array(rows, float)


def templates(c):
    ids = pd.read_csv(os.path.join(folder("scheduler", 0, c, 0), "episodes.csv")).scenario_id.astype(str).str.split(":").str[1]
    return np.tile(pd.factorize(ids)[0], COND[c][3])


def compare(c, a, b, rng):
    """a minus b over seeds; the second interval also resamples the scenario templates."""
    x, y, tpl = scores(a, c), scores(b, c), templates(c)
    xs, ys = x.mean(1), y.mean(1)
    pick = lambda v, size: v[rng.integers(0, len(v), (size, len(v)))].mean(1)  # noqa: E731
    boot = pick(xs, B) - (pick(ys, B) if len(ys) > 1 else ys[0])
    if len(ys) > 1:
        p_t = stats.ttest_ind(xs, ys, equal_var=False, alternative="greater").pvalue
    else:
        p_t = stats.ttest_1samp(xs, ys[0], alternative="greater").pvalue
    k = tpl.max() + 1
    size = np.bincount(tpl, minlength=k)
    by = lambda v: np.stack([np.bincount(tpl, r, k) for r in v])  # noqa: E731
    bx, bt, both = by(x), by(y), []
    for _ in range(10_000):
        t = rng.integers(0, k, k)
        i, j = rng.integers(0, len(x), len(x)), rng.integers(0, len(y), len(y))
        both.append((bx[i][:, t].sum() / len(x) - bt[j][:, t].sum() / len(y)) / size[t].sum())
    q = lambda v: [float(np.quantile(v, .025)), float(np.quantile(v, .975))]  # noqa: E731
    return dict(cond=c, a=a, b=b, a_mean=float(xs.mean()), b_mean=float(ys.mean()), n=[len(xs), len(ys)], diff=float(xs.mean() - ys.mean()),
                ci=q(boot), ci_templates=q(both), p_boot=float((boot <= 0).mean()), p_t=float(p_t))


def holm(ps):
    out, top = [0.0] * len(ps), 0.0
    for i, k in enumerate(np.argsort(ps)):
        top = max(top, min(1.0, ps[k] * (len(ps) - i)))
        out[k] = top
    return out


def table(rows, tested):
    head = "| condition | MAPS arm | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |"
    lines = [head + (" p Holm bootstrap | p Holm t | significant? |" if tested else ""), "|---|---|---|---:|---:|---|---|" + ("---:|---:|---|" if tested else "")]
    f = lambda v: f"[{100 * v[0]:+.1f}, {100 * v[1]:+.1f}]"  # noqa: E731
    for r in rows:
        lines.append(f"| {r['cond']} | {r['a']} ({r['n'][0]}) | {r['b']} ({r['n'][1]}) | {100 * r['a_mean']:.1f} | {100 * r['b_mean']:.1f} | "
                     f"{100 * r['diff']:+.1f} {f(r['ci'])} | {f(r['ci_templates'])} |"
                     + (f" {r['h_boot']:.4f} | {r['h_t']:.4f} | {'yes' if r['significant'] else 'no'} |" if tested else ""))
    return lines


def read():
    left = missing()
    if left:
        sys.exit(f"{len(left)} evaluations are missing; nothing is read")
    rng = np.random.default_rng(0)
    fams = {"primary": [("mix", "maps_real", b) for b in ("scheduler", "qmix_real")],
            "secondary": [("new_patterns_mix", "maps_real", b) for b in ("scheduler", "qmix_real")]}
    res, lines = {}, ["# RW12: trained and tested in realistic conditions, 12 cars", ""]
    for name, fam in fams.items():
        rows = [compare(*t, rng) for t in fam]
        for r, hb, ht in zip(rows, holm([r["p_boot"] for r in rows]), holm([r["p_t"] for r in rows])):
            r.update(h_boot=hb, h_t=ht, significant=bool(hb < ALPHA and ht < ALPHA))
        res[name] = rows
        lines += [f"## {name} family (one-sided, alpha {ALPHA}, Holm over {len(rows)})", "", *table(rows, True), ""]
    rest = [compare(c, "maps_real", b, rng) for c in COND if c not in ("mix", "new_patterns_mix") for b in ("scheduler", "qmix_real")]
    rest += [compare(c, "maps_real", b, rng) for c in IDEAL_COND for b in ("maps_ideal", "qmix_ideal")]
    rest += [compare(c, "maps_ideal", "scheduler", rng) for c in IDEAL_COND]
    res["described"] = rest
    lines += ["## Everything else (described, no tests)", "", *table(rest, False)]
    json.dump(res, open(os.path.join(OUT, "RW12T.json"), "w"), indent=1)
    open(os.path.join(OUT, "RW12T.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def missing():
    return [t for t in evaluations() if not os.path.exists(os.path.join(folder(t[0], t[1], t[3], t[4]), "DONE"))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for x in ("plan", "test", "missing", "read"):
        ap.add_argument("--" + x, action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--one-scheduler", nargs=4)
    a = ap.parse_args()
    if a.one_scheduler:
        one_scheduler(*a.one_scheduler)
    elif a.plan:
        plan()
    elif a.test:
        absent = [t[2] for t in models() if t[2] and not os.path.exists(os.path.join(t[2], "model.pt"))]
        if absent:
            sys.exit(f"{len(absent)} models are missing, e.g. {absent[0]}")
        with ThreadPoolExecutor(a.workers) as ex:
            sys.exit(max(ex.map(evaluate, evaluations()), default=0))
    elif a.missing:
        print(len(missing()), "of", len(evaluations()), "missing")
    else:
        read()
