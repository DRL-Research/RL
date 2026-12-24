"""COMA, VN-MADDPG, MA-GA-DDPG and Social-Attention (src/baseline/classic.py)."""

import numpy as np
import pytest
import torch

from src.baseline.classic import CLASSIC_METHODS, Inspector, PriorityReplay, _joint
from src.baseline.common import N_CTRL, N_SLOTS, STATE_DIM, build_learner


def _L(method, **kw):
    from scripts.training.train_baseline import parse_args
    torch.manual_seed(0), np.random.seed(0)
    flags = ["--method", method, "--out", "x", "--seed", "0", "--episodes", "40", "--own-obs", "egof", "--q-batch", "16",
             "--learning-starts", "1"]
    return build_learner(method, {**vars(parse_args(flags)), **kw})


def _traj(T=6, done=True, seed=0):
    rng = np.random.default_rng(seed)
    gs = rng.uniform(-1, 1, (T + 1, N_SLOTS, STATE_DIM + 1)).astype(np.float32)
    gs[..., 4] = 0
    active = np.ones((T + 1, N_CTRL), bool)
    active[T // 2:, 0] = False                       # car 0 arrives half-way
    gs[T // 2:, 0] = 0
    f, c = gs.reshape(T + 1, -1), gs[:, :N_CTRL, :STATE_DIM]
    return dict(gs=f[:-1], ctrl=c[:-1], next_gs=f[1:], next_ctrl=c[1:], act=rng.integers(0, 2, (T, N_CTRL)),
                active=active[:-1], next_active=active[1:], team_r=rng.normal(size=T).astype(np.float32),
                per_vehicle=np.zeros((T, N_CTRL), np.float32), done=done, truncated=not done)


@pytest.mark.parametrize("method", CLASSIC_METHODS)
def test_trains_acts_and_reloads(method):
    L = _L(method)
    before = [p.clone() for p in L.actor.parameters()]
    for k in range(6):
        t = _traj(done=k % 2 == 0, seed=k)
        assert len(L.act(t["gs"][0], t["ctrl"][0], t["active"][0])) == N_CTRL
        L.observe(t)
    L.finish()
    assert any(not torch.equal(a, b) for a, b in zip(before, L.actor.parameters()))
    assert all(torch.isfinite(p).all() for p in L.actor.parameters())
    M = _L(method)
    M.load_state_dict(L.state_dict())
    L.eval_mode(), M.eval_mode()
    assert L.greedy_act(t["gs"][0], t["ctrl"][0], t["active"][0]) == M.greedy_act(t["gs"][0], t["ctrl"][0], t["active"][0])


@pytest.mark.parametrize("method", ("coma", "vn_maddpg"))
def test_own_state_methods_do_not_see_other_cars(method):
    L, t = _L(method), _traj()
    gs = t["gs"][0].reshape(N_SLOTS, -1).copy()
    a = L._out(gs.reshape(-1), t["ctrl"][0])
    gs[1:] = 0.3
    assert torch.equal(a[0], L._out(gs.reshape(-1), t["ctrl"][0])[0])


def test_social_attention_ignores_the_order_of_the_other_cars_and_absent_ones():
    L, t = _L("social_attention"), _traj()
    from src.baseline.common import NBR_FEAT, local_obs
    x = torch.as_tensor(local_obs(t["gs"][0], t["ctrl"][0], L.kind, False))[:1]
    nb = x[:, STATE_DIM:].view(1, N_SLOTS - 1, NBR_FEAT)
    y = torch.cat([x[:, :STATE_DIM], nb.flip(1).reshape(1, -1)], 1)
    assert torch.allclose(L.actor(x), L.actor(y), atol=1e-5)
    nb = nb.clone()
    nb[:, -1, -1] = 0
    z = nb.clone()
    z[:, -1, :4] = 9.0
    f = lambda n: L.actor(torch.cat([x[:, :STATE_DIM], n.reshape(1, -1)], 1))
    assert torch.allclose(f(nb), f(z), atol=1e-5)


def test_coma_critic_input_hides_the_own_action():
    L, t = _L("coma"), _traj()
    s, a, m = (torch.as_tensor(t[k]) for k in ("gs", "act", "active"))
    b = a.clone()
    b[:, 1] = 1 - b[:, 1]
    x, y = L._critic_in(s, a, m), L._critic_in(s, b, m)
    assert torch.equal(x[:, 1], y[:, 1]) and not torch.equal(x[0, 2], y[0, 2])


def test_priority_replay_prefers_large_errors_and_reweights():
    R = PriorityReplay(8, 4)
    z = lambda *s: np.zeros((4, *s), np.float32)
    R.add(z(N_CTRL, 4), z(R.s.shape[1]), z(N_CTRL).astype(int), z(N_CTRL).astype(bool), z(), z(N_CTRL, 4), z(R.s.shape[1]),
          z(N_CTRL).astype(bool), z())
    R._idx = np.arange(4)
    R.update(np.array([0.0, 0.0, 0.0, 5.0]))
    np.random.seed(0)
    _, w = R.sample_weighted(500, 1.0)
    assert (R._idx == 3).mean() > 0.95 and w[R._idx == 3].max() <= w.max() == 1.0


def test_inspector_yields_the_later_car_and_leaves_free_cars_alone():
    from src.baseline.fcfs import POS_SCALE, VEL_SCALE
    gs = np.zeros((N_SLOTS, STATE_DIM + 1), np.float32)
    gs[0, :4] = -40 / POS_SCALE, 0, 10 / VEL_SCALE, 0
    gs[1, :4] = 0, -42 / POS_SCALE, 0, 10 / VEL_SCALE
    active = np.zeros(N_CTRL, bool)
    active[:2] = True
    out = Inspector()(gs.reshape(-1), active, [1] * N_CTRL)
    assert out[0] == 1 and out[1] == 0
    active[1], gs[1] = False, 0
    assert Inspector()(gs.reshape(-1), active, [1] * N_CTRL)[0] == 1


def test_joint_actions_mask_arrived_cars():
    a, m = torch.ones(1, N_CTRL, dtype=torch.long), torch.ones(1, N_CTRL, dtype=torch.bool)
    m[0, 0] = False
    assert _joint(a, m)[0, 0].sum() == 0 and _joint(a, m)[0, 1, 1] == 1
