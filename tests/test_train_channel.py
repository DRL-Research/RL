"""--z-train-latency / --z-train-loss: replay must hold the state whose message each step's Workers acted on."""
from __future__ import annotations

import random

import numpy as np
import torch

from src.baseline.common import N_CTRL, build_learner
from test_maps_q import _args


def _learner(**kw):
    torch.manual_seed(0)
    a = _args(method="maps_q")
    a.update(per_agent_z=True, eps_final=0.0, **kw)
    return build_learner("maps_q", a)


def _play(L, T=12):
    """One episode of random states; returns the states and the messages the Workers used."""
    L.episode_reset()
    gs = np.random.default_rng(1).uniform(-1, 1, (T + 1, 25)).astype(np.float32)
    ctrl = gs.reshape(T + 1, -1, 5)[:, :N_CTRL, :4]
    act, used = np.ones((T, N_CTRL), bool), []
    for t in range(T):
        L.act(gs[t], ctrl[t], act[t])
        used.append(L.last_z)
    src = list(L._z_src)
    L.observe(dict(gs=gs[:-1], next_gs=gs[1:], ctrl=ctrl[:-1], next_ctrl=ctrl[1:], act=np.zeros((T, N_CTRL), int), active=act,
                   next_active=act, team_r=np.zeros(T, np.float32), done=True))
    return gs, np.array(used), src


def test_replay_reproduces_the_received_messages():
    random.seed(3)
    L = _learner(z_train_latency=2, z_train_loss=0.5)
    seen = set()
    for _ in range(8):
        i0 = L.replay.n
        with torch.no_grad():
            gs, used, src = _play(L)
            sp, nsp = L.replay.sp[i0:i0 + 12], L.replay.nsp[i0:i0 + 12]
            again = L._z(L.master, torch.as_tensor(np.asarray(sp))).numpy()
        assert np.allclose(again, used, atol=1e-6)
        assert np.allclose(np.asarray(nsp)[:-1], np.asarray(sp)[1:])
        assert all(s <= t for t, s in enumerate(src)) and src == sorted(src)
        seen.add(L._ep_latency)
        last = 12 - L._ep_latency
        assert np.allclose(np.asarray(nsp)[-1], gs[last])
    assert len(seen) > 1


def test_off_by_default():
    L = _learner()
    assert not L.z_train_channel
    _play(L)
    assert L._z_src == []
