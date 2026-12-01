"""--own-obs ego: rotation-invariant own-state block for every agent input."""
import numpy as np
import pytest
import torch

from src.baseline import common as C

N, S, D = C.N_CTRL, C.N_SLOTS, C.STATE_DIM


def _rot(a, k):
    """Rotate [x, y, vx, vy] rows by k * 90 degrees."""
    a = np.asarray(a, np.float32).copy()
    for _ in range(k):
        a = np.stack([-a[:, 1], a[:, 0], -a[:, 3], a[:, 2]], 1)
    return a


def test_ego_features_rotation_invariant_and_values():
    ctrl = np.array([[-0.8, 0.02, 0.5, 0.0], [0.03, 0.6, 0.0, -0.5], [0.1, 0.1, 0.3, 0.2]], np.float32)
    e = C.ego_features(ctrl)
    for k in range(1, 4):
        np.testing.assert_allclose(C.ego_features(_rot(ctrl, k)), e, atol=1e-6)
    # car 0: 0.8 from the centre, moving straight at it
    np.testing.assert_allclose(e[0, 0], np.hypot(0.8, 0.02), atol=1e-6)
    assert e[0, 1] < -0.49 and abs(e[0, 3] - 0.5) < 1e-6


def test_arrived_car_stays_zero():
    assert np.all(C.ego_features(np.zeros((N, D))) == 0)


@pytest.mark.parametrize("base", ["local", "nbr:inf", "nbr:30", "full"])
def test_ego_only_replaces_own_block(base):
    rng = np.random.default_rng(0)
    gs = rng.uniform(-1, 1, C.GLOBAL_DIM).astype(np.float32)
    ctrl = rng.uniform(-1, 1, (N, D)).astype(np.float32)
    k = C.with_own_obs(base, "ego")
    a, b = C.local_obs(gs, ctrl, base, True), C.local_obs(gs, ctrl, k, True)
    assert a.shape == b.shape == (N, C.local_obs_dim(k, True))
    np.testing.assert_array_equal(a[:, D:], b[:, D:])
    np.testing.assert_allclose(b[:, :D], C.ego_features(ctrl))


def test_with_own_obs():
    assert C.with_own_obs("local", None) == C.with_own_obs("local", "abs") == "local"
    with pytest.raises(ValueError):
        C.with_own_obs("local", "polar")


@pytest.mark.parametrize("method,kw", [("vdn", {}), ("vdn", {"sense_radius": float("inf")}),
                                       ("maps_q", {"per_agent_z": True}), ("commnet", {}), ("mappo", {})])
def test_learners_accept_ego(method, kw):
    from src.baseline.common import build_learner
    torch.manual_seed(0)
    a = dict(lr=5e-4, hidden="16,16", embedding_size=4, episodes=10, q_batch=4, learning_starts=0,
             updates_per_episode=1, own_obs="ego", **kw)
    L = build_learner(method, a)
    k = getattr(L, "obs_kind", None) or getattr(L, "kind")
    assert k.startswith(C.EGO)
    gs = np.random.default_rng(1).uniform(-1, 1, C.GLOBAL_DIM).astype(np.float32)
    ctrl = np.random.default_rng(2).uniform(-1, 1, (N, D)).astype(np.float32)
    assert len(L.greedy_act(gs, ctrl, np.ones(N, bool))) == N


def _rot_gs(gs, k):
    g = np.asarray(gs, np.float32).reshape(S, D + 1).copy()
    g[:, :D] = _rot(g[:, :D], k)
    return g.reshape(-1)


@pytest.mark.parametrize("base", ["nbr:inf", "nbr:30", "full", "local"])
def test_egof_rotation_invariant(base):
    rng = np.random.default_rng(1)
    gs = rng.uniform(-0.5, 0.5, (S, D + 1)).astype(np.float32)
    gs[:, D] = 0
    ctrl = gs[:N, :D].copy()
    gs = gs.reshape(-1)
    k = C.with_own_obs(base, "egof")
    o = C.local_obs(gs, ctrl, k, True)
    assert o.shape == (N, C.local_obs_dim(k, True))
    for r in range(1, 4):
        np.testing.assert_allclose(C.local_obs(_rot_gs(gs, r), _rot(ctrl, r), k, True), o, atol=1e-5)
    if base != "local":   # the absolute-frame version is not invariant
        assert np.abs(C.local_obs(_rot_gs(gs, 1), _rot(ctrl, 1), C.with_own_obs(base, "ego"), True)
                      - C.local_obs(gs, ctrl, C.with_own_obs(base, "ego"), True)).max() > 1e-2


def test_egof_own_frame_values():
    """A neighbour 0.1 further out on the same radial line maps to (+0.1, 0) relative."""
    gs = np.zeros((S, D + 1), np.float32)
    gs[0, :D] = [0.0, 0.5, 0.0, -0.3]
    gs[1, :D] = [0.0, 0.6, 0.0, -0.3]
    ctrl = gs[:N, :D].copy()
    o = C.local_obs(gs.reshape(-1), ctrl, "egof/nbr:inf", False)
    np.testing.assert_allclose(o[0, D:D + 5], [0.1, 0.0, 0.0, 0.0, 1.0], atol=1e-6)


def test_learner_accepts_egof():
    from src.baseline.common import build_learner
    a = dict(lr=5e-4, hidden="16,16", embedding_size=4, episodes=10, q_batch=4, learning_starts=0,
             updates_per_episode=1, own_obs="egof", sense_radius=float("inf"))
    assert build_learner("vdn", a).obs_kind == "egof/nbr:inf"


def test_canon_gs_rotation_invariant():
    rng = np.random.default_rng(2)
    g = rng.uniform(-0.5, 0.5, (S, D + 1)).astype(np.float32)
    g[0, :2] = [0.03, 0.7]           # car 0 starts near the +y axis
    gs = g.reshape(-1)
    c0 = C.canon_gs(gs, C.canon_k(gs))
    assert abs(c0.reshape(S, D + 1)[0, 1]) < 0.1 and c0.reshape(S, D + 1)[0, 0] > 0.6
    for r in range(1, 4):
        gr = _rot_gs(gs, r)
        np.testing.assert_allclose(C.canon_gs(gr, C.canon_k(gr)), c0, atol=1e-6)
    np.testing.assert_array_equal(C.canon_gs(gs, 0), gs)
    np.testing.assert_array_equal(C.canon_gs(np.stack([gs, gs]), 1)[1], C.canon_gs(gs, 1))


def test_master_canon_z_invariant():
    """Same scene at 4 rotations -> identical z from a canonicalising Master."""
    from src.baseline.common import build_learner
    torch.manual_seed(0)
    a = dict(lr=5e-4, hidden="16,16", embedding_size=4, episodes=10, q_batch=4, learning_starts=0,
             updates_per_episode=1, own_obs="egof", master_canon=True)
    L = build_learner("maps_q", a)
    rng = np.random.default_rng(3)
    g = rng.uniform(-0.5, 0.5, (S, D + 1)).astype(np.float32)
    g[0, :2] = [0.03, 0.7]
    zs = []
    for r in range(4):
        gr = _rot_gs(g.reshape(-1), r)
        L.episode_reset(); L._plan_step, L._plan_z = 0, None
        L.greedy_act(gr, gr.reshape(S, D + 1)[:N, :D], np.ones(N, bool))
        zs.append(L.last_z)
    for z in zs[1:]:
        np.testing.assert_allclose(z, zs[0], atol=1e-5)
