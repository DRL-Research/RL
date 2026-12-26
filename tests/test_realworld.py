"""Realistic conditions in training and testing (src/baseline/realworld.py)."""
from __future__ import annotations

import random
import types

import numpy as np
import pytest
import torch

from src.baseline.common import N_CTRL, N_SLOTS, build_learner
from src.baseline.realworld import LEVELS, TestWorld, TrainingWorld, World
from test_maps_q import _args


class Car:
    KP_A = 1 / 0.6


def _inner():
    r = {k: (-100, 100) for k in "xy"} | {k: (-20, 20) for k in ("vx", "vy")}
    return types.SimpleNamespace(controlled_vehicles=[Car() for _ in range(N_CTRL)], config={"observation": {"features_range": r}})


def _state(rng):
    gs = rng.uniform(-.9, .9, (N_SLOTS, 5)).astype(np.float32)
    gs[:, 4] = 0
    return gs


def _learner(method="maps_q", **kw):
    torch.manual_seed(0)
    a = _args(method=method)
    a.update(eps_final=0.0, seed=3, **kw)
    return build_learner(method, a), a


def test_nothing_requested_means_no_wrapper():
    L, a = _learner(per_agent_z=True)
    assert TrainingWorld.from_args(a, L) is None and L.label_gs is None and not L.label_at_use


def test_draws_stay_in_range_and_reach_the_ends():
    w, rng, ks, lats = World(2, 1, .5, 2, 2, .5), np.random.default_rng(0), set(), set()
    for _ in range(300):
        inner = _inner()
        w.draw(rng, inner)
        assert all(.5 <= v.KP_A / Car.KP_A <= 1.5 for v in inner.controlled_vehicles) and 0 <= w.level <= 1 and 0 <= w.ep_loss <= .5
        assert not w.lost[0]
        ks.add(len(w.cars)), lats.add(w.ep_latency)
    assert ks == lats == {0, 1, 2}


def test_noise_has_the_requested_size_and_leaves_gone_cars_alone():
    w = World(2, 1)
    w.draw(np.random.default_rng(0), _inner())
    w.level = 1.0
    gs = _state(np.random.default_rng(1)) * .5
    gs[1] = 0
    d = np.stack([w.sense(gs.reshape(-1), gs[:N_CTRL, :4])[0].reshape(N_SLOTS, 5) - gs for _ in range(3000)])
    assert (d[:, 1] == 0).all() and (d[..., 4] == 0).all()
    assert np.allclose(d[:, 0, :4].std(0) * [100, 100, 20, 20], [2, 2, 1, 1], rtol=.08)


@pytest.mark.parametrize("method", ["maps_q", "qmix"])
def test_training_records_what_was_sensed_and_done(method):
    random.seed(1)
    kw = dict(per_agent_z=True, master_aux=1.0, aux_target="both", z_train_latency=2, z_train_loss=.5, label_at_use=True) if method == "maps_q" else {}
    L, a = _learner(method, train_noise_pos=2., train_noise_vel=1., train_dyn=.5, train_uncontrolled=2, **kw)
    W = TrainingWorld.from_args(a, L)
    rng, T, seen = np.random.default_rng(5), 9, 0
    for _ in range(6):
        W.inner = _inner()
        true = np.stack([_state(rng) for _ in range(T + 1)])
        ctrl, on = true[:, :N_CTRL, :4], np.ones((T, N_CTRL), bool)
        W.episode_reset()
        acts, i0 = [W.act(true[t].reshape(-1), ctrl[t], on[t]) for t in range(T)], L.replay.n
        cars = W.world.cars
        for t in range(T):
            idm = W.world.idm.greedy_act(true[t].reshape(-1), ctrl[t], on[t])
            assert all(acts[t][c] == idm[c] for c in cars)
        if method == "maps_q":      # labels: the scheduler in the true state, told about the uncontrolled cars, for this step
            from src.baseline.fcfs import FCFSReservationPolicy
            ref = FCFSReservationPolicy(margin=.25, box=11.0)
            ref.uncontrolled = frozenset(cars)
            want = np.stack([ref.decide(true[t].reshape(-1), on[t]) for t in range(T)])
        traj = W.finish(dict(gs=true[:-1].reshape(T, -1), next_gs=true[1:].reshape(T, -1), ctrl=ctrl[:-1], next_ctrl=ctrl[1:],
                             act=np.array(acts), active=on, next_active=on, team_r=np.zeros(T, np.float32), done=True))
        assert np.array_equal(traj["next_gs"][:-1], traj["gs"][1:]) and not np.array_equal(traj["gs"], true[:-1].reshape(T, -1))
        assert not traj["active"][:, cars].any() and traj["active"].sum() == T * (N_CTRL - len(cars)) and on.all()
        L.observe(traj)
        if method == "maps_q":
            go, valid = L.replay.fgo[i0:i0 + T], L.replay.fvalid[i0:i0 + T]
            assert not np.asarray(valid)[:, cars].any()
            assert np.array_equal(np.asarray(go)[np.asarray(valid) > 0], want[np.asarray(valid) > 0])
        seen += len(cars)
    assert seen


def test_the_same_draw_for_every_policy_and_the_same_lost_steps():
    class P:
        def __init__(self):
            self.t = 0

        def episode_reset(self):
            self.t = 0

        def greedy_act(self, gs, ctrl, active):
            self.t += 1
            return [self.t] * N_CTRL      # the command tells when it was computed

    def play(seed, draw, scheduler):
        w = TestWorld("mix", draw, P().greedy_act, False, scheduler)
        w.begin(seed, _inner())
        w.episode_reset()
        s = _state(np.random.default_rng(0))
        return w.world, [w.greedy_act(s.reshape(-1), s[:N_CTRL, :4], np.ones(N_CTRL, bool)) for _ in range(20)]
    a, _ = play(7, 0, False)
    late = 0
    for seed in range(30):
        w, acts = play(seed, 0, True)
        car = next(i for i in range(N_CTRL) if i not in w.cars)
        held = None
        for t, x in enumerate(acts):
            if not w.lost[t]:
                held = max(0, t - w.ep_latency) + 1
            assert x[car] == held
        late += w.ep_latency > 0 and w.lost[:20].any()
    b, _ = play(7, 0, True)
    c, _ = play(7, 1, True)
    assert late and a.level == b.level and a.cars == b.cars and (a.lost == b.lost).all() and c.level != b.level


def test_messages_pass_the_same_channel_as_commands():
    L, _ = _learner(per_agent_z=True)
    L.eval_mode()
    for seed in range(20):
        w = TestWorld("mix", 0, L.greedy_act, True, False)
        w.begin(seed, _inner())
        w.episode_reset()
        w.world.noise_pos = w.world.noise_vel = 0.0
        rng, zs, held = np.random.default_rng(seed), [], None
        for t in range(12):
            s = _state(rng)
            w.greedy_act(s.reshape(-1), s[:N_CTRL, :4], np.ones(N_CTRL, bool))
            zs.append(L._z_hist[-1][0].numpy())
            if not w.world.lost[t]:
                held = zs[max(0, t - w.world.ep_latency)]
            assert np.array_equal(L.last_z, held)


def test_levels():
    assert all(m <= x for m, x in zip(LEVELS["mild"], LEVELS["mix"]))


def test_double_intersection_scheduler_and_drivers():
    """Both junction boxes learn which cars do not obey, and a driver yields at the junction ahead, not at the origin."""
    import os
    import subprocess
    import sys
    code = """
import numpy as np
from src.baseline import di_sched, fcfs
from src.baseline.realworld import World
p = di_sched.DoubleIntersectionPolicy(margin=1.0)
p.uncontrolled = frozenset({1})
assert all(b.uncontrolled == {1} for b in p.boxes) and p.uncontrolled == {1}
gs = np.zeros((fcfs.N_SLOTS, 5), np.float32)
c = di_sched._centres()[1]
gs[0, :4] = (c[0] + 45) / fcfs.POS_SCALE, 0, -10 / fcfs.VEL_SCALE, 0        # westbound towards junction B, second to arrive
gs[1, :4] = c[0] / fcfs.POS_SCALE, 40 / fcfs.POS_SCALE, 0, -10 / fcfs.VEL_SCALE    # southbound towards the same junction
w = World(uncontrolled=1)
on = [True] * fcfs.N_CTRL
w.cars = [0]
a = w.override([9] * fcfs.N_CTRL, gs.reshape(-1), None, on)
assert a[0] == 0 and a[1:] == [9] * (fcfs.N_CTRL - 1), a
w.cars = [1]
assert w.override([9] * fcfs.N_CTRL, gs.reshape(-1), None, on)[1] == 1
"""
    env = {**os.environ, "MAPS_N_CTRL": "8", "MAPS_N_SLOTS": "8", "MAPS_POS_RANGE": "250", "MAPS_VEL_RANGE": "30", "MAPS_ROAD": "double"}
    subprocess.run([sys.executable, "-c", code], check=True, env=env)
