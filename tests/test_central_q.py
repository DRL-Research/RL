"""central_q: one attention network over all vehicles outputs every vehicle's Q-values; trained by the same
learner (replay, double Q, target net, mixer, --agent-aux labels) as qmix / maps_q."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from test_agent_aux import _train
from test_aux_sched import _L as _maps
from test_aux_sched import _episode
from test_maps_q import _args

BASE = {"master_arch": "attn", "mixer": "qmix"}


def _L(canon=True, **kw):
    from src.baseline.common import build_learner
    torch.manual_seed(0)
    a = _args(method="central_q", **{**BASE, **kw})
    a["master_canon"] = canon
    return build_learner("central_q", a)


def test_at_least_as_large_as_maps_q():
    M = _maps(master_arch="attn", mixer="qmix", embedding_size=8, hidden="128,128")
    assert _L().param_counts()["execution"] >= M.param_counts()["execution"]
    assert _L(central_width=32).param_counts()["execution"] >= 0.9 * M.param_counts()["execution"]


def test_every_vehicle_sees_every_vehicle():
    L = _L()
    s = torch.rand(1, 25).requires_grad_(True)
    for i in range(3):
        g, = torch.autograd.grad(L.q(s)[0, i].sum(), s, retain_graph=True)
        assert (g.view(5, 5).abs().sum(1) > 0).all()


def test_quarter_turn_of_the_scene_changes_nothing():
    from src.baseline.common import canon_gs
    L = _L()
    gs = np.random.default_rng(0).uniform(-0.6, 0.6, 25).astype(np.float32)
    qs = []
    for k in range(4):
        L.episode_reset()
        qs.append(L._qvals(canon_gs(gs, k), np.zeros((3, 4), np.float32)))
    assert all(torch.allclose(q, qs[0]) for q in qs[1:])


def test_own_obs_flag_gives_the_readout_the_cars_ego_features():
    from src.baseline.common import ego_features
    L = _L(own_obs="egof")
    s = torch.rand(4, 25) - 0.5
    s.view(4, 5, 5)[0, 1] = 0                                      # an arrived car
    got = []
    L.q.head[0].register_forward_hook(lambda m, i, o: got.append(i[0]))
    assert torch.isfinite(L.q(s)).all()
    want = ego_features(s.view(4, 5, 5)[:, :3, :4].reshape(-1, 4).numpy())
    assert np.allclose(got[0][:, :, -5:-1].reshape(-1, 4).numpy(force=True), want, atol=1e-5)


def test_replay_input_is_what_the_network_acted_on():
    L = _L()
    seen, f = [], L._master_input
    L._master_input = lambda gs: seen.append(f(gs)) or seen[-1]
    traj = _episode(L, T=20)
    assert np.array_equal(np.stack(seen), L.replay.sp[:20])
    assert np.array_equal(traj["gs"], L.replay.s[:20])          # the mixer keeps the raw state, as in maps_q


def test_learning_updates_and_target_net():
    L = _L()
    before = [p.detach().clone() for p in L.q.parameters()]
    _train(L)
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in L.q.parameters())
    assert all(not torch.equal(b, p) for b, p in zip(before, L.q.parameters()))
    assert all(torch.equal(b, p) for b, p in zip(before, L.q_t.parameters()))
    L._sync()
    assert all(torch.equal(p, t) for p, t in zip(L.q.parameters(), L.q_t.parameters()))


def test_same_labels_as_maps_q():
    L, M = _L(canon=False, agent_aux=1.0, aux_target="both"), _maps(aux_target="both")
    T = len(_episode(L)["team_r"])
    _episode(M)
    assert np.array_equal(L.replay.fgo[:T], M.replay.fgo[:T]) and np.array_equal(L.replay.fvalid[:T], M.replay.fvalid[:T])
    assert L.replay.fvalid[:T].any()
    w = L.sched_head.weight.clone(), L.aux_head.weight.clone()
    L._train_step()
    assert not torch.equal(w[0], L.sched_head.weight) and not torch.equal(w[1], L.aux_head.weight)


def test_labels_are_optional_and_off_by_default():
    L = _L()
    assert L.aux_head is None and L.sched_head is None and len(L.opt.param_groups) == 1


def test_wrong_flags_are_refused():
    with pytest.raises(ValueError):
        _L(master_arch="mlp")
    with pytest.raises(ValueError):
        _L(master_aux=1.0)
