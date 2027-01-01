"""The scheduler that plans for late commands (src/baseline/delay_sched.py)."""
import os
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
CODE = """
import numpy as np, json
from src.baseline import fcfs
from src.baseline.delay_sched import DelayAwareScheduler, Delay
from src.baseline.fcfs import FCFSReservationPolicy
N = fcfs.N_CTRL
rng = np.random.default_rng(0)
G = [np.concatenate([rng.uniform(-.5, .5, (N, 4)), np.zeros((N, 1))], 1).ravel().astype(np.float32) for _ in range(6)]
on = np.ones(N, bool)
a, b = DelayAwareScheduler(FCFSReservationPolicy(.25, 11.), 0), FCFSReservationPolicy(.25, 11.)
a.episode_reset()
assert [a.greedy_act(g, None, on) for g in G] == [b.decide(g, on) for g in G]          # K = 0: the original rule

s = DelayAwareScheduler(FCFSReservationPolicy(.25, 11.), 2)
s.episode_reset()
g = np.zeros((N, 5)); g[0, :4] = [-100 / fcfs.POS_SCALE, 0, 10 / fcfs.VEL_SCALE, 0]
assert np.array_equal(s.predict(g.ravel(), on), g.ravel())                             # first command: nothing is on the way
s.sent = [[1] * N, [0] * N]                                                             # acts at 0, 1, 2 (first one) and 3
q = s.predict(g.ravel(), on).reshape(N, 5)
want = fcfs.rollout_times                                                               # same controller: 10 -> 15 -> 10
v, x, t = 10., 0., 10.
for c in (1, -1):
    t += 5 * c
    for _ in range(10):
        v += (t - v) / .6 * .1; x += v * .1
assert abs(q[0, 0] * fcfs.POS_SCALE - (-100 + x)) < 1e-6 and abs(q[0, 2] * fcfs.VEL_SCALE - v) < 1e-6 and not q[1:].any()

class Inner: config = {}; controlled_vehicles = []
for name, k, lat in (("only@3", 2, 3), ("only@1", 2, 2), ("only@1", None, 1), ("mix@4", None, 4)):
    p = DelayAwareScheduler(FCFSReservationPolicy(.25, 11.), k)
    w = Delay(name, 0, p.greedy_act, has_master=False, scheduler=True)
    w.world.dyn = 0
    w.begin(1, Inner()); w.episode_reset()
    assert w.world.ep_latency == lat and w.row(None)["world_latency"] == int(name[-1])
base = Delay("mix", 0, FCFSReservationPolicy(.25, 11.).greedy_act, has_master=False, scheduler=True)
fixed = Delay("mix@4", 0, FCFSReservationPolicy(.25, 11.).greedy_act, has_master=False, scheduler=True)
for w in (base, fixed):
    w.world.dyn = 0; w.begin(1, Inner()); w.episode_reset()
assert base.world.level == fixed.world.level and base.world.cars == fixed.world.cars and np.array_equal(base.world.lost, fixed.world.lost)
print("ok")
"""


def test_all():
    from src.experiment.scenario_registry import layout_env_vars
    r = subprocess.run([sys.executable, "-c", CODE], cwd=REPO, env={**os.environ, **layout_env_vars("SC12RW"), "PYTHONPATH": REPO}, capture_output=True, text=True)
    assert r.stdout.strip() == "ok", r.stderr[-1500:]
