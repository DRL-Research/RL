"""One broadcast z with aux heads, and training on mixed car counts. N_CTRL is read once at import, so run alone:
  MAPS_N_CTRL=12 MAPS_N_SLOTS=12 MAPS_POS_RANGE=200 MAPS_VEL_RANGE=30 pytest tests/test_shared_z_mixed.py
"""
import os
import random

import numpy as np
import pytest

import torch

from src.baseline.common import N_CTRL, canon_k
from src.baseline.qmix import QMixLearner

pytestmark = pytest.mark.skipif(N_CTRL != 12, reason="needs its own 12-row process, see the docstring")

A = dict(own_obs="egof", master_canon=True, master_arch="attn", mixer="qmix", master_aux=1.0, aux_target="both",
         hidden="128,128", lr=1e-3, episodes=10, learning_starts=1, updates_per_episode=1, q_batch=8)
ROOT = os.path.join(os.path.dirname(__file__), "..", "eval_manifests")


def test_shared_aux_shapes_and_gradient():
    ln = QMixLearner("maps_q", {**A, "embedding_size": 8, "shared_aux": True, "agent_id": True})
    s = torch.rand(5, 60)
    z = ln._z(ln.master, s)
    assert z.shape == (5, 8)
    assert ln._per_car(ln.aux_head, z, 2).shape == (5, 12, 2)
    ln._aux_loss(z, s).backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in ln.master.net.parameters())
    with pytest.raises(ValueError):
        QMixLearner("maps_q", {**A, "embedding_size": 8})
    with pytest.raises(ValueError):
        QMixLearner("maps_q", {**A, "per_agent_z": True, "shared_aux": True})


def test_canon_uses_first_present_row():
    gs = np.zeros((12, 5), np.float32)
    gs[3, :4] = [0.0, 0.5, 0.0, -0.3]
    assert canon_k(gs.reshape(-1)) == 1
    gs[0, :4] = [-0.5, 0.0, 0.3, 0.0]
    assert canon_k(gs.reshape(-1)) == 2


def test_mixed_episodes():
    from src.baseline.mixed import MixedEnv
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    env = MixedEnv(["SC8RW", "SC10RW"], {}, os.path.join(ROOT, "SC12RW", "id_train.csv"))
    ln = QMixLearner("maps_q", {**A, "embedding_size": 8, "per_agent_z": True})
    used = np.zeros(12, bool)
    for _ in range(12):
        _, _, T, crashed, _, tr, info = env.run_episode(ln.act)
        n, act = info["n_cars"], tr["active"][0]
        assert act.sum() == n
        assert np.all((np.abs(tr["ctrl"][0]).sum(1) > 0) == act)
        assert not tr["active"][:, ~act].any() and np.all(tr["gs"].reshape(T, 12, 5)[:, ~act] == 0)
        G = np.zeros(n)
        for t in range(T):
            G += tr["per_vehicle"][t][act] * tr["active"][t][act]
        assert tr["team_r"].sum() == pytest.approx(G.min(), abs=1e-3)
        if crashed:
            assert tr["team_r"].sum() < -200
        used |= act
        ln.observe(tr)
    assert used.all() and set(env.counts) == {8, 10}
    env.close()
