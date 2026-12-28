"""Scenarios of the grid of one-way lanes (layout GR12): 12 cars, 32 templates, 2 variants each. First look only, not for the paper.

  python scripts/cluster/2026-12-29-grid-pool.py tune    how often the scheduler solves random scenarios, by margin and speed cap
  python scripts/cluster/2026-12-29-grid-pool.py build   writes the templates into src/experiment/scenarios.py

A template is kept if, in both variants, always driving ends in a crash, never driving does not finish in time, and the hand-built scheduler
solves it. Manifests then come from scripts/make_splits.py, make_val_split.py and make_hidden_manifests.py, as for the double intersection.
"""
import itertools
import os
import random
import sys
from multiprocessing import Pool

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R)
from src.experiment.scenario_registry import layout_env_vars  # noqa: E402

os.environ.update(layout_env_vars("GR12RW"), OMP_NUM_THREADS="1", MAPS_FAST_SIM="1")
N, OFFSETS, GAP = 12, list(range(-55, 1, 5)), 15
ENV = None


def candidate(rng):
    while True:
        cars = []
        for _ in range(N):
            a = rng.randrange(8)
            b = rng.choice([a, *(range(4, 8) if a < 4 else range(4))])
            cars.append(((f"E_o{a}", f"E_ir{a}", 0), f"X_o{b}", rng.choice(OFFSETS)))
        if all(x[0] != y[0] or abs(x[2] - y[2]) >= GAP for x, y in itertools.combinations(cars, 2)):
            return cars


def play(cars, act, jitter=None):
    global ENV
    import warnings
    warnings.filterwarnings("ignore")
    from src import fastsim
    from src.baseline.common import BaselineEnv, env_config_for_layout, run_episode
    if ENV is None:
        fastsim.install(force=True)
        cfg = env_config_for_layout("GR12W")
        cfg.update(custom_regular_only=True, custom_regular_scenarios=[{"agents": cars, "static": []}])
        ENV = BaselineEnv(cfg)
    c = ENV.inner.config
    c.update(custom_regular_scenarios=[{"agents": cars, "static": []}], custom_regular_episode_index=0)
    c["arrival_jitter"], c["jitter_seed"] = ({"lo": -40.0, "hi": 30.0}, jitter) if jitter is not None else (None, None)
    random.seed(0)
    _, _, steps, crashed, _, _, info = run_episode(ENV, act)
    return info["arrived"] == N and not crashed, crashed, steps


def scheduler(margin, cap):
    from src.baseline.di_sched import GridPolicy
    return GridPolicy(margin=margin, v_cap=cap).greedy_act


def _tune(job):
    seed, margin, cap = job
    cars = candidate(random.Random(seed))
    return (margin, cap), play(cars, scheduler(margin, cap), jitter=seed)


def _keep(seed):
    from highwayenv.roads import grid_half_turn_scenario
    cars = candidate(random.Random(seed))
    for v in (cars, grid_half_turn_scenario(cars)):
        if not play(v, lambda g, c, a: [1] * N)[1] or play(v, lambda g, c, a: [0] * N)[0] or not play(v, scheduler(0.25, 15.0))[0]:
            return seed, None
    return seed, cars


def tune():
    with Pool(4) as p:
        res = p.map(_tune, [(s, m, c) for s in range(24) for m in (0.25, 0.5, 1.0) for c in (10.0, 15.0, 20.0)], chunksize=2)
    for k in sorted({r[0] for r in res}):
        v = [r[1] for r in res if r[0] == k]
        print("margin %.2f cap %d: solved %.2f crashed %.2f steps %.0f" % (*k, sum(x[0] for x in v) / len(v), sum(x[1] for x in v) / len(v),
                                                                          sum(x[2] for x in v) / len(v)))


def build(n=32, tried=160):
    with Pool(4) as p:
        res = p.map(_keep, range(1000, 1000 + tried), chunksize=2)
    good = [c for _, c in res if c][:n]
    print(sum(c is not None for _, c in res), "of", tried, "kept, using", len(good))
    path = os.path.join(R, "src/experiment/scenarios.py")
    s = open(path).read()
    head = "conflict_scenarios_gr12 = [\n"
    s = s[:s.index(head) + len(head)] + "".join(f'    {{"agents": {c!r}, "static": []}},\n' for c in good) + "]\n"
    open(path, "w").write(s)


if __name__ == "__main__":
    {"tune": tune, "build": build}[sys.argv[1]]()
