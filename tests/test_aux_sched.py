"""MAPS-Q --aux-target sched/both (FCFS scheduler decision as a training-time aux target on z_i),
--aux-pretrain-episodes (TD loss does not reach the Master) and --aux-warmup-episodes."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from test_maps_q import _args


def _L(**kw):
    from src.baseline.common import build_learner
    torch.manual_seed(0)
    flags = {k: kw.pop(k) for k in list(kw) if isinstance(kw[k], bool)}
    a = _args(method="maps_q", master_aux=1.0, **kw)
    a.update(flags)
    a["per_agent_z"] = True
    return build_learner("maps_q", a)


def _episode(L, T=60, seed=0):
    """Act T steps through learner.act (as run_episode does) and observe the trajectory."""
    rng = np.random.default_rng(seed)
    f = lambda *s: rng.uniform(-0.6, 0.6, size=(T, *s)).astype(np.float32)
    traj = {"gs": f(25), "ctrl": f(3, 4), "next_gs": f(25), "next_ctrl": f(3, 4),
            "act": rng.integers(0, 2, (T, 3)), "active": np.ones((T, 3), bool),
            "next_active": np.ones((T, 3), bool), "team_r": rng.normal(size=T).astype(np.float32),
            "done": False}
    traj["active"][:, 2] = rng.uniform(size=T) > 0.3
    L.episode_reset()
    for t in range(T):
        L.act(traj["gs"][t], traj["ctrl"][t], traj["active"][t])
    L.learning_starts = 10 ** 9
    L.observe(traj)
    return traj


def test_default_is_order_only():
    L = _L()
    assert L.aux_target == "order" and L.aux_head is not None and L.sched_head is None and L._fcfs is None


def test_sched_targets_stored_and_match_fcfs():
    from src.baseline.fcfs import FCFSReservationPolicy
    L = _L(aux_target="sched")
    assert L.aux_head is None and L.sched_head is not None
    traj = _episode(L)
    T = len(traj["team_r"])
    ref = FCFSReservationPolicy(margin=0.25, box=11.0)
    for t in range(T):
        go = ref.decide(traj["gs"][t], traj["active"][t])
        assert np.array_equal(L.replay.fgo[t], np.asarray(go, np.float32))
        pres = np.any(traj["gs"][t].reshape(5, 5)[:3, :4] != 0, axis=1)
        assert np.array_equal(L.replay.fvalid[t], traj["active"][t] & pres)
    assert not L.replay.fvalid[:T, 2].all()
    L._aux_log = []
    L._train_step()
    assert "aux_sched" in L._aux_log[0] and "aux_order" not in L._aux_log[0]
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in L.sched_head.parameters())
    assert all(p.grad is not None for p in L.master.parameters())
    # sched head lives in the Master's param group (uses --master-lr)
    mg = {id(p) for p in L.opt.param_groups[1]["params"]}
    assert all(id(p) in mg for p in L.sched_head.parameters())


def test_both_two_heads():
    L = _L(aux_target="both")
    assert L.aux_head is not None and L.sched_head is not None
    _episode(L)
    L._aux_log = []
    L._train_step()
    assert {"aux_order", "aux_sched"} <= set(L._aux_log[0])


def test_eval_never_calls_scheduler():
    L = _L(aux_target="sched")
    L.eval_mode()
    calls = []
    L._fcfs.decide = lambda *a: calls.append(1) or [1, 1, 1]
    g = np.zeros(25, np.float32)
    L.greedy_act(g, np.zeros((3, 4), np.float32), np.ones(3, bool))
    L.act(g, np.zeros((3, 4), np.float32), np.ones(3, bool))
    assert calls == []


def test_pretrain_master_gets_aux_gradient_only():
    L = _L(aux_target="sched", aux_pretrain_episodes=10)
    _episode(L)
    assert L.episodes < L.aux_pretrain
    L2 = copy.deepcopy(L)
    np.random.seed(0)
    L._train_step()
    g_full = [p.grad.clone() for p in L.master.parameters()]
    # aux-only gradient on the same batch
    np.random.seed(0)
    L2.replay.sample(L2.batch)
    sp, _ = L2.replay.sample_plan()
    L2.opt.zero_grad()
    (L2.master_aux * L2._sched_loss(L2._z(L2.master, sp))).backward()
    for a, p in zip(g_full, L2.master.parameters()):
        assert torch.allclose(a, p.grad, atol=1e-6)
    # Workers still learn from TD
    assert all(p.grad is not None for p in L.q.parameters())


def test_warmup_ramps_weight():
    L = _L(aux_warmup_episodes=4)
    _episode(L)                       # episodes == 1
    L._aux_log = []
    L._train_step()
    assert L._aux_log[0]["aux_w"] == pytest.approx(0.25)
    L.episodes = 10
    L._aux_log = []
    L._train_step()
    assert L._aux_log[0]["aux_w"] == pytest.approx(1.0)


def test_pretrain_needs_aux():
    from src.baseline.common import build_learner
    a = _args(method="maps_q", aux_pretrain_episodes=5)
    a["per_agent_z"] = True
    with pytest.raises(ValueError):
        build_learner("maps_q", a)
