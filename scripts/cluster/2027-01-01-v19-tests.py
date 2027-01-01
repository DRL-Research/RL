"""Tests of finished models that answer the professor's comments on v19. No training. Gil's Mac only, where the models are.

  python scripts/cluster/2027-01-01-v19-tests.py --test --workers W [--part delay|plan|single|patterns|brake|labels]
  python scripts/cluster/2027-01-01-v19-tests.py --missing
  python scripts/cluster/2027-01-01-v19-tests.py --read        (refuses while anything is missing)
  python scripts/cluster/2027-01-01-v19-tests.py --after       detached: waits for the training rounds of 2027-01-01-v19-rounds.py, then tests, reads and pushes

Plan: docs/reports/2027-01-01/2027-01-01-preregistration-v19-tests.md. CLONES (default ~/PycharmProjects) holds the clones named in MODELS.
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
OUT = os.path.join(R, "results/SS/V19T")
CLONES = os.path.expanduser(os.environ.get("CLONES", "~/PycharmProjects"))
spec = importlib.util.spec_from_file_location("realistic", os.path.join(R, "scripts/cluster/2026-12-26-realistic.py"))
rw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rw)

MODELS = {   # name -> (clone, round, arm, seeds)
    "maps_real": ("RL-rw12", "RW12", "maps_real", range(4860, 4880)), "qmix_real": ("RL-rw12", "RW12", "qmix_real", range(4860, 4880)),
    "copy_real": ("RL-im12", "IMR12", "imitate_real", range(5600, 5620)), "central_real": ("RL-mc12", "CMR12", "central_q_real", range(5140, 5160)),
    "copa_real": ("RL-mc12", "CMR12", "copa_real", range(5120, 5140)), "hammer_real": ("RL-mc12", "HR12", "hammer_real", range(6300, 6320)),
    "copy10": ("RL-guided", "IZ10", "imitate_real", range(7020, 7040)), "copyD10": ("RL-guided", "IZD10", "imitate_real", range(7040, 7060)),
    "maps": ("RL-mc12", "MC12", "q_both", range(4300, 4350)), "qmix": ("RL-mc12", "MC12", "qmix", range(4400, 4450)),
    "copy": ("RL-mc12", "IMM12", "imitate", range(5060, 5080)),
    "central": ("RL-mc12", "CMM12", "central_q", range(5040, 5060)), "copa": ("RL-mc12", "CMM12", "copa", range(5020, 5040)),
    "hammer": ("RL-mc12", "HM12", "hammer", range(6280, 6300)),
    "maps_flawed": ("RL-wt12", "WT12", "maps_weak", range(4800, 4820)), "copy_flawed": ("RL-wt12", "WT12", "copy_weak", range(4800, 4820)),
}
SCHED = ("scheduler", "sched_plan2", "sched_known")      # the original; plans for a delay of 2 steps, the largest in training; is told the real delay
S12, N12, S10, N10, D10 = ("SC12RW", "eval_id"), ("SC12NRW", "eval_all"), ("SC10RW", "eval_id"), ("SC10NRW", "eval_all"), ("DI10RW", "eval_id")


def tasks():
    """(part, model, seed, (pool, split), world, draw)"""
    seeds = lambda m, k=None: [0] if m in SCHED else list(MODELS[m][3])[:k]  # noqa: E731
    out = []
    for k in range(5):
        for m in ("maps_real", "copy_real", "central_real", *SCHED):
            out += [("delay", m, s, S12, w, d) for s in seeds(m) for w, n in ((f"only@{k}", 1), (f"mix@{k}", 2)) for d in range(n)]
    out += [("delay", "qmix_real", s, S12, w, d) for s in seeds("qmix_real") for w, n in (("only@0", 1), ("mix@0", 2)) for d in range(n)]
    for m, pools in (("maps_real", (S12, N12)), ("copy10", (S10, N10)), ("copyD10", (D10,))):
        for p in pools:
            out += [("plan", x, s, p, "mix", d) for x in (m, *SCHED) for s in seeds(x) for d in range(1 if p[1] == "eval_all" else 5)]
    out += [("single", m, s, S12, w, d) for w in rw.SINGLE for m in ("central_real", "copa_real", "hammer_real", "copy_real") for s in seeds(m) for d in range(2)]
    out += [("patterns", m, s, N12, "", 0) for m in ("maps", "central", "copa", "hammer") for s in seeds(m)]
    out += [("brake", m, s, S12, w, 0) for w in ("", "no_brake") for m in ("maps", "qmix", "copy", "central", "scheduler") for s in seeds(m, 20)]
    out += [("labels", m, s, S12, "labels", 0) for m in ("maps_flawed", "copy_flawed") for s in seeds(m)]
    return list(dict.fromkeys(out))


def folder(t):
    part, m, s, (pool, split), w, d = t
    return os.path.join(OUT, part, pool, m, f"seed_{s}", f"{w.replace('@', '_at_') or 'ideal'}_{d}")


def missing(part=None):
    return [t for t in tasks() if part in (None, t[0]) and not os.path.exists(os.path.join(folder(t), "DONE"))]


def run_dir(m, s):
    c, r, a, _ = MODELS[m]
    return os.path.join(CLONES, c, "results/SS", r, a, f"seed_{s}")


def evaluate(t):
    sys.path[:0] = [p for p in (R,) if p not in sys.path]
    from src.experiment.scenario_registry import layout_env_vars
    env = {**os.environ, **layout_env_vars(t[3][0]), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    return subprocess.call([sys.executable, os.path.abspath(__file__), "--one", json.dumps(t)], env=env, cwd=R, stdout=subprocess.DEVNULL)


def one(t):
    """One evaluation, in a process of its own."""
    sys.path[:0] = [R, os.path.join(R, "scripts")]
    import eval_job
    import src.baseline.common as common
    import src.baseline.realworld as real
    from src.baseline.delay_sched import Delay, DelayAwareScheduler, add_levels
    from src.baseline.rb_sched import make_scheduler
    part, m, s, (pool, split), world, draw = t
    add_levels()
    real.TestWorld = Delay
    out, log, limit = folder(t), {}, int(os.environ.get("V19_LIMIT", "0"))
    os.makedirs(out, exist_ok=True)
    if world == "no_brake":      # HighwayEnv's right-of-way rule: no vehicle ever yields by itself
        brake_off()
        world = ""
    if m in SCHED:
        p = make_scheduler(margin=1.0 if pool[0] == "D" else 0.25, box=11.0)
        if m != "scheduler":
            p = DelayAwareScheduler(p, 2 if m == "sched_plan2" else None)
        common.load_policy = lambda run, cfg: p.greedy_act
        run, cfg = out, {"method": "fcfs", "args": {"seed": 0, "method": "fcfs"}, "env_id": "RELintersection-v0", "git_sha": eval_job._git_head()}
    else:
        run = run_dir(m, s)
        cfg = eval_job.load_run_config(run)
    if world == "labels":
        world, load = "", common.load_policy
        common.load_policy = lambda run_dir, c: follow(load(run_dir, c), s, log)
    args = argparse.Namespace(run=run, manifest=os.path.join(R, "eval_manifests", pool, split + ".csv"), out=out, proto_plan="auto", method=cfg["method"], obs_noise_pos=0.0,
                              obs_noise_vel=0.0, z_latency=0, z_loss_p=0.0, master_sampled=False, reps=10, limit=limit, force=True, world=world, world_draw=int(draw))
    eval_job.run_baseline(args, cfg, run, out)
    if part == "labels":
        json.dump(log, open(os.path.join(out, "labels.json"), "w"))


def brake_off():
    from highway_env.road.regulation import RegulatedRoad
    from src import fastsim
    fastsim.install()          # first: it puts its own copy of the rule in place, once per process
    RegulatedRoad.enforce_road_rules = lambda self: None


def follow(act, seed, log):
    """Counts how often the policy does what its flawed teacher says, by whether the teacher is right (agrees with the correct scheduler)."""
    from src.baseline.fcfs import FCFSReservationPolicy, decode
    from src.baseline.weak_sched import WeakScheduler
    weak, owner = WeakScheduler(FCFSReservationPolicy(margin=0.25, box=11.0), 0.2, seed=seed, mode="fixed"), act.__self__
    log.update(right=0, right_followed=0, wrong=0, wrong_followed=0)
    reset = owner.episode_reset

    def episode_reset():
        reset()
        weak.episode_reset()

    def greedy(gs, ctrl, active):
        said = weak.decide(gs, active)
        did = act(gs, ctrl, active)
        here = np.asarray(active, bool) & decode(gs)[2][:len(said)]
        for i in np.flatnonzero(here):
            k = "wrong" if weak.wrong[i] else "right"
            log[k] += 1
            log[k + "_followed"] += int(said[i] == did[i])
        return did
    owner.episode_reset = episode_reset
    owner.greedy_act = greedy          # run_episode resets the policy's owner, found through __self__
    return Bound(owner, greedy)


class Bound:
    """A plain function that still has the learner as __self__, as a bound method has."""

    def __init__(self, owner, fn):
        self.__self__, self.fn = owner, fn

    def __call__(self, *a):
        return self.fn(*a)


# ── reading ──────────────────────────────────────────────────────────────────────────────────────────────────────

def read():
    left = missing()
    if left:
        sys.exit(f"{len(left)} evaluations are missing; nothing is read")
    T, rng, res, lines = {}, np.random.default_rng(0), {}, ["# V19T: tests of finished models for the comments on v19", ""]
    for t in tasks():
        T.setdefault((t[0], t[1], t[3][0], t[4]), {}).setdefault(t[2], []).append(folder(t))
    cache = {}

    def frames(key):
        if key not in cache:
            cache[key] = [pd.concat([pd.read_csv(os.path.join(f, "episodes.csv")) for f in fs], ignore_index=True) for fs in T[key].values()]
        return cache[key]

    def compare(part, pool, world, a, b):
        rw.scores = lambda m, c: np.array([e.success.to_numpy() for e in frames((part, m, pool, world))], float)
        rw.templates = lambda c: pd.factorize(frames((part, a, pool, world))[0].scenario_id.astype(str).str.split(":").str[1])[0]
        rw.COND = {world: (0, 0, 0, 1)}
        return rw.compare(world, a, b, rng)

    def family(title, rows):
        for r, hb, ht in zip(rows, rw.holm([r["p_boot"] for r in rows]), rw.holm([r["p_t"] for r in rows])):
            r.update(h_boot=hb, h_t=ht, significant=bool(max(hb, ht) < rw.ALPHA))
        res[title] = rows
        lines.extend([f"## {title} (one-sided, alpha {rw.ALPHA}, Holm over {len(rows)})", "", *rw.table(rows, True), ""])

    real = (("SC12RW", "maps_real"), ("SC10RW", "copy10"), ("DI10RW", "copyD10"))
    family("Delay-aware scheduler, all conditions", [compare("plan", p, "mix", m, "sched_plan2") for p, m in real])
    family("Delay-aware scheduler, new traffic patterns", [compare("plan", p, "mix", m, "sched_plan2") for p, m in (("SC12NRW", "maps_real"), ("SC10NRW", "copy10"))])
    family("New traffic patterns, 12 cars, no disturbances", [compare("patterns", "SC12NRW", "", "maps", b) for b in ("central", "copa", "hammer")])
    rest = [compare("plan", p, "mix", m, b) for p, m in (*real, ("SC12NRW", "maps_real"), ("SC10NRW", "copy10")) for b in ("sched_known", "scheduler")]
    res["described"] = rest
    lines += ["## Against the scheduler that knows the real delay, and the original (described)", "", *rw.table(rest, False), ""]
    mean = lambda *k: 100 * np.mean([e.success.mean() for e in frames(k)])  # noqa: E731
    sd = lambda *k: 100 * np.std([e.success.mean() for e in frames(k)], ddof=1) if len(frames(k)) > 1 else 0.0  # noqa: E731
    for w, title in (("only", "only the delay"), ("mix", "all other conditions drawn as in the main test")):
        ms = ("maps_real", "copy_real", "central_real", *SCHED)
        lines += [f"## Success against delay, 12 cars, {title} (described)", "", "| method | 0 s | 1 s | 2 s | 3 s | 4 s |", "|---|---:|---:|---:|---:|---:|"]
        lines += [f"| {m} | " + " | ".join(f"{mean('delay', m, 'SC12RW', f'{w}@{k}'):.1f} ± {sd('delay', m, 'SC12RW', f'{w}@{k}'):.1f}" for k in range(5)) + " |" for m in ms]
        lines += [f"| qmix_real (uses no channel) | {mean('delay', 'qmix_real', 'SC12RW', f'{w}@0'):.1f} | | | | |", ""]
        res[f"curve {w}"] = {m: [[float(e.success.mean()) for e in frames(("delay", m, "SC12RW", f"{w}@{k}"))] for k in range(5)] for m in ms}
    lines += ["## One disturbance at a time, 12 cars (described)", "", "| method | " + " | ".join(rw.SINGLE) + " |", "|---|" + "---:|" * len(rw.SINGLE)]
    for m in ("central_real", "copa_real", "hammer_real", "copy_real"):
        lines.append(f"| {m} | " + " | ".join(f"{mean('single', m, 'SC12RW', w):.1f} ± {sd('single', m, 'SC12RW', w):.1f}" for w in rw.SINGLE) + " |")
    lines += ["", "## HighwayEnv's right-of-way rule on and off, 12 cars, no disturbances, 20 seeds (described)", "", "| method | on | off |", "|---|---:|---:|"]
    for m in ("maps", "copy", "central", "qmix", "scheduler"):
        lines.append(f"| {m} | " + " | ".join(f"{mean('brake', m, 'SC12RW', w):.1f} ± {sd('brake', m, 'SC12RW', w):.1f}" for w in ("", "no_brake")) + " |")
    off = [compare("brake", "SC12RW", "no_brake", "maps", b) for b in ("qmix", "central", "copy", "scheduler")]
    res["brake off"] = off
    lines += ["", *rw.table(off, False), "", "## Travel time on the same solved episodes, 12 cars, no disturbances (described)", "",
              "MAPS and the other method, seed by seed in order, only episodes that both solve. Steps per car.", "", "| other | MAPS | other | difference | episodes per pair |", "|---|---:|---:|---:|---:|"]
    for m in ("qmix", "central", "copy", "scheduler"):
        a, b = frames(("brake", "maps", "SC12RW", "")), frames(("brake", m, "SC12RW", ""))
        b = b * len(a) if len(b) == 1 else b
        both = [(x.success.to_numpy() * y.success.to_numpy()) > 0 for x, y in zip(a, b)]
        ta, tb = (np.array([e[COL].to_numpy()[k].mean() for e, k in zip(z, both)]) for z in (a, b))
        res[f"time {m}"] = [ta.tolist(), tb.tolist()]
        lines.append(f"| {m} | {ta.mean():.2f} | {tb.mean():.2f} | {(ta - tb).mean():+.2f} | {np.mean([k.sum() for k in both]):.0f} |")
    lines += ["", "## What the networks do when their teacher is wrong (round WT12: wrong in 20% of the situations; described)", "",
              "| network | follows the teacher when it is right | follows it when it is wrong |", "|---|---:|---:|"]
    for m in ("maps_flawed", "copy_flawed"):
        js = [json.load(open(os.path.join(fs[0], "labels.json"))) for fs in T["labels", m, "SC12RW", "labels"].values()]
        x = np.array([[j[k + "_followed"] / j[k] for k in ("right", "wrong")] for j in js]) * 100
        res[f"labels {m}"] = x.tolist()
        lines.append(f"| {m} | {x[:, 0].mean():.1f} ± {x[:, 0].std(ddof=1):.1f} | {x[:, 1].mean():.1f} ± {x[:, 1].std(ddof=1):.1f} |")
    json.dump(res, open(os.path.join(OUT, "V19T.json"), "w"), indent=1)
    open(os.path.join(OUT, "V19T.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


COL = "censored_travel_time"


def test(part, workers):
    absent = sorted({run_dir(t[1], t[2]) for t in missing(part) if t[1] not in SCHED and not os.path.exists(os.path.join(run_dir(t[1], t[2]), "model.pt"))})
    if absent:
        sys.exit(f"{len(absent)} models are missing, e.g. {absent[0]}")
    with ThreadPoolExecutor(workers) as ex:
        return max(ex.map(evaluate, missing(part)), default=0)


def after(workers):
    spec_ = importlib.util.spec_from_file_location("rounds", os.path.join(R, "scripts/cluster/2027-01-01-v19-rounds.py"))
    rounds = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(rounds)
    while not all(rounds.trained(r) for r in ("TQ", "F14", *rounds.REAL)):
        time.sleep(120)
    print(time.strftime("%d %b %H:%M"), "training is done, testing", flush=True)
    for _ in range(3):
        if not test(None, workers):
            break
    if subprocess.call([sys.executable, os.path.abspath(__file__), "--read"], cwd=R):
        sys.exit("not read")
    fs = [os.path.join(OUT, f) for f in ("V19T.json", "V19T.md")]
    for i in range(12):
        for c in (["add", "-f", *fs], ["commit", "-q", "-m", "V19T: read-out", "--", *fs], ["pull", "-q", "--rebase", "--autostash", "origin", os.environ["BRANCH"]]):
            subprocess.run(["git", *c], cwd=R)
        if subprocess.run(["git", "push", "-q", "origin", f"HEAD:{os.environ['BRANCH']}"], cwd=R).returncode == 0:
            return print("pushed", flush=True)
        time.sleep(20)
    print("PUSH FAILED", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for x in ("test", "missing", "read", "after", "detached"):
        ap.add_argument("--" + x, action="store_true")
    ap.add_argument("--one")
    ap.add_argument("--part")
    ap.add_argument("--workers", type=int, default=9)
    a = ap.parse_args()
    if a.one:
        t = json.loads(a.one)
        one((*t[:3], tuple(t[3]), *t[4:]))
    elif a.test:
        sys.exit(test(a.part, a.workers))
    elif a.missing:
        n = [t[0] for t in missing()]
        print({p: n.count(p) for p in dict.fromkeys(t[0] for t in tasks())}, "missing of", len(tasks()))
    elif a.read:
        read()
    elif a.detached:
        after(a.workers)
    elif a.after:
        assert os.environ.get("BRANCH"), "set BRANCH"
        p = subprocess.Popen(["caffeinate", "-dims", sys.executable, os.path.abspath(__file__), "--detached", "--workers", str(a.workers)], cwd=R, stdin=subprocess.DEVNULL,
                             start_new_session=True, stdout=open(os.path.join(R, "results/SS/_mac/v19tests.out"), "a"), stderr=subprocess.STDOUT)
        print("started, pid", p.pid)
