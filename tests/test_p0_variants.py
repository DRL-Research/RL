"""P0 (z-coordination plan): local-sensing observations, MAPS-Q Master variants and z controls."""
import random

import numpy as np
import pytest
import torch

from src.baseline import common as C
from src.baseline.qmix import AttnMaster, Master, QMixLearner

N, S, D = C.N_CTRL, C.N_SLOTS, C.STATE_DIM


def _gs(rows):
    """Global state from a list of [x, y, vx, vy] per slot (normalised units; rest empty)."""
    g = np.zeros((S, D + 1), np.float32)
    for i, r in enumerate(rows):
        g[i, :D] = r
    return g.reshape(-1)


def test_sense_kind():
    assert C.sense_kind("local", None) == "local"
    assert C.sense_kind("local", 30) == "nbr:30"
    assert C.sense_kind("local", float("inf")) == "nbr:inf"
    with pytest.raises(ValueError):
        C.sense_kind("full", 30)


def test_neighbours_radius_order_and_padding():
    # car 0 at (-30 m, 0) moving; car 1 20 m away, car 2 50 m away, background 10 m away; one empty slot
    rows = [[-0.3, 0, 0.05, 0], [-0.1, 0, 0.05, 0], [-0.3, 0.5, 0.05, 0], [-0.2, 0, 0.15, 0]]
    gs = _gs(rows)
    ctrl = np.array(rows[:N], np.float32)
    o = C.local_obs(gs, ctrl, "nbr:30", False)
    assert o.shape == (N, C.local_obs_dim("nbr:30", False))
    f0 = o[0, D:].reshape(S - 1, D + 1)
    # within 30 m of car 0: background (10 m) then car 1 (20 m); car 2 (50 m) not sensed
    np.testing.assert_allclose(f0[0], [0.1, 0, 0.1, 0, 1], atol=1e-6)
    np.testing.assert_allclose(f0[1], [0.2, 0, 0, 0, 1], atol=1e-6)
    assert np.all(f0[2:] == 0)
    oi = C.local_obs(gs, ctrl, "nbr:inf", False)[0, D:].reshape(S - 1, D + 1)
    assert oi[:, -1].sum() == 3            # every other present car, never itself or empty slots


def test_arrived_car_senses_nothing_and_is_not_sensed():
    rows = [[0, 0, 0, 0], [0.1, 0.1, 0.05, 0], [0.05, 0, 0.05, 0]]
    gs = _gs(rows)
    ctrl = np.array(rows[:N], np.float32)   # car 0 all-zero = arrived (and its slot is all-zero)
    o = C.local_obs(gs, ctrl, "nbr:inf", False)
    assert np.all(o[0, D:] == 0)
    f1 = o[1, D:].reshape(S - 1, D + 1)
    assert f1[:, -1].sum() == 1            # only car 2; arrived car 0 is not a neighbour


@pytest.mark.parametrize("arch", [Master, AttnMaster])
@pytest.mark.parametrize("per_agent", [False, True])
@pytest.mark.parametrize("K", [0, 6])
def test_master_shapes(arch, per_agent, K):
    d = 4
    m = arch(C.GLOBAL_DIM, d * (N if per_agent else 1), discrete=K, n_plans=N if per_agent else 1)
    z = m(torch.randn(7, C.GLOBAL_DIM))
    assert z.shape == (7, d * (N if per_agent else 1))
    if K:
        # every plan is one codebook row
        rows = z.view(7, -1, d)
        for b in range(7):
            for r in rows[b]:
                assert torch.isclose((m.codebook - r).abs().sum(-1), torch.tensor(0.0), atol=1e-6).any()


def test_discrete_straight_through_gradient():
    m = Master(C.GLOBAL_DIM, 4, discrete=5)
    m.stochastic = True
    m(torch.randn(16, C.GLOBAL_DIM)).sum().backward()
    assert m.net[-1].weight.grad is not None and m.net[-1].weight.grad.abs().sum() > 0
    assert m.codebook.grad is not None


def test_attn_per_agent_z_is_addressed():
    """Swapping two controlled slots swaps their z_i (slot embeddings aside, the readout is per slot)."""
    torch.manual_seed(0)
    m = AttnMaster(C.GLOBAL_DIM, 4 * N, n_plans=N)
    with torch.no_grad():
        m.pos.zero_()
    s = torch.randn(1, S, D + 1)
    s2 = s.clone()
    s2[:, [0, 1]] = s[:, [1, 0]]
    z, z2 = m(s.view(1, -1)).view(N, 4), m(s2.view(1, -1)).view(N, 4)
    torch.testing.assert_close(z[0], z2[1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(z[1], z2[0], atol=1e-5, rtol=1e-5)


def _args(**kw):
    a = dict(lr=5e-4, hidden="32,32", embedding_size=4, episodes=10, q_batch=8, learning_starts=0,
             updates_per_episode=1)
    a.update(kw)
    return a


def _traj(T=6):
    rng = np.random.default_rng(0)
    gs = rng.uniform(-1, 1, (T, C.GLOBAL_DIM)).astype(np.float32)
    ctrl = rng.uniform(-1, 1, (T, N, D)).astype(np.float32)
    return {"gs": gs, "ctrl": ctrl, "next_gs": np.roll(gs, -1, 0), "next_ctrl": np.roll(ctrl, -1, 0),
            "act": rng.integers(0, 2, (T, N)), "active": np.ones((T, N), bool),
            "next_active": np.ones((T, N), bool), "team_r": rng.normal(size=T).astype(np.float32),
            "per_vehicle": np.zeros((T, N), np.float32), "done": True, "truncated": False}


def test_randproj_master_stays_frozen():
    torch.manual_seed(0)
    L = QMixLearner("maps_q", _args(z_control="randproj"))
    w0 = [p.clone() for p in L.master.parameters()]
    q0 = [p.clone() for p in L.q.parameters()]
    for _ in range(3):
        L.observe(_traj())
    assert all(torch.equal(a, b) for a, b in zip(w0, L.master.parameters()))
    assert not all(torch.equal(a, b) for a, b in zip(q0, L.q.parameters()))


def test_trained_master_does_learn():
    torch.manual_seed(0)
    L = QMixLearner("maps_q", _args())
    w0 = [p.clone() for p in L.master.parameters()]
    for _ in range(3):
        L.observe(_traj())
    assert not all(torch.equal(a, b) for a, b in zip(w0, L.master.parameters()))


def test_shuffled_z_uses_only_earlier_episodes():
    random.seed(0)
    L = QMixLearner("maps_q", _args(z_control="shuffled"))
    tr = _traj()
    L.episode_reset()
    # first episode: no bank yet -> the Master reads zeros, whatever the current state
    assert np.all(L._master_input(tr["gs"][0]) == 0)
    L._master_input(tr["gs"][1])
    L.episode_reset()            # episode 1's states move into the bank
    cur = np.full(C.GLOBAL_DIM, 0.123, np.float32)
    got = L._master_input(cur)
    assert any(np.array_equal(got, g) for g in tr["gs"][:2]) and not np.array_equal(got, cur)
    L.observe(tr)                # TD step with permuted plan states runs


def test_discrete_eval_is_deterministic():
    torch.manual_seed(0)
    L = QMixLearner("maps_q", _args(z_discrete=4, per_agent_z=True))
    assert L.master.stochastic and not L.master_t.stochastic
    L.observe(_traj())
    L.eval_mode()
    g, c = _traj()["gs"][0], _traj()["ctrl"][0]
    a1 = L.greedy_act(g, c, None); z1 = L.last_z.copy()
    L.episode_reset()
    a2 = L.greedy_act(g, c, None)
    assert a1 == a2 and np.array_equal(z1, L.last_z)


@pytest.mark.parametrize("kw", [dict(sense_radius=30.0), dict(sense_radius=float("inf")),
                                dict(master_arch="attn", per_agent_z=True)])
def test_value_learners_train(kw):
    torch.manual_seed(0)
    method = "maps_q" if "master_arch" in kw else "vdn"
    L = QMixLearner(method, _args(**kw))
    L.observe(_traj())
    L2 = QMixLearner(method, _args(**kw))
    L2.load_state_dict(L.state_dict())
    L.eval_mode(); L2.eval_mode()
    g, c = _traj()["gs"][2], _traj()["ctrl"][2]
    assert L.greedy_act(g, c, None) == L2.greedy_act(g, c, None)


def test_ppo_local_sensing_dims():
    from src.baseline.ppo import PPOLearner
    L = PPOLearner("mappo", {"sense_radius": 15.0, "hidden": "16"})
    assert L.kind == "nbr:15"
    acts = L.greedy_act(_traj()["gs"][0], _traj()["ctrl"][0], None)
    assert len(acts) == N
