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


def _episode(L, T=11, seed=1):
    """Random states with the actions that were taken; returns the trajectory and the messages the cars held."""
    L.episode_reset()
    gs = np.random.default_rng(seed).uniform(-1, 1, (T + 1, 25)).astype(np.float32)
    ctrl = gs.reshape(T + 1, -1, 5)[:, :N_CTRL, :4]
    on, acts = np.ones((T, N_CTRL), bool), [L.act(gs[t], ctrl[t], np.ones(N_CTRL, bool)) for t in range(T)]
    return dict(gs=gs[:-1], next_gs=gs[1:], ctrl=ctrl[:-1], next_ctrl=ctrl[1:], act=np.array(acts), active=on, next_active=on,
                team_r=np.zeros(T, np.float32), per_vehicle=np.zeros((T, N_CTRL), np.float32), done=True)


CHANNEL = dict(z_train_latency=2, z_train_loss=0.5)


def test_central_commands_come_from_the_received_state():
    random.seed(3)
    a = {**_args(method="central_q"), "master_arch": "attn", "eps_final": 0.0, "eps_decay_episodes": 1, **CHANNEL}
    L = build_learner("central_q", a)
    L.eps = 0.0
    for _ in range(6):
        i0 = L.replay.n
        tr = _episode(L)
        L.observe(tr)
        with torch.no_grad():
            assert (L.q(torch.as_tensor(L.replay.sp[i0:i0 + 11])).argmax(-1).numpy() == tr["act"]).all()


def test_hammer_learns_from_the_messages_the_cars_held():
    random.seed(3)
    L = build_learner("hammer", {**_args(method="hammer"), "msg_dim": 3, "batch_episodes": 100, **CHANNEL})
    held, act_logits, late = [], L.actor.forward, 0
    L.actor.forward = lambda x: (held.append(x[..., -3:].detach().numpy().copy()), act_logits(x))[1]
    for _ in range(6):
        held.clear()
        tr, kept = _episode(L), []
        L._update = lambda trajs: kept.extend(trajs)
        L.n_episodes, L.batch_episodes = 0, 1
        used, late = np.stack(held), late + (L.channel.sources(11)[:-1] != np.arange(11)).sum()
        src, eps, prevs = L.channel.sources(11), np.stack(L._eps), np.stack(L._prevs)
        full = {**tr, "src": src, "eps": eps, "prev": prevs, "go": np.zeros((11, N_CTRL)), "go_ok": np.zeros((11, N_CTRL), bool)}
        D = L._samples([full])
        with torch.no_grad():
            again = L._local_input(D, torch.arange(11 * N_CTRL))[1].view(N_CTRL, 11, 3).transpose(0, 1).numpy()
        assert np.allclose(again, used, atol=1e-5)
    assert late > 0


def test_copa_windows_keep_the_state_behind_the_strategy():
    random.seed(3)
    L = build_learner("copa", {**_args(method="copa"), "z_period": 4, "learning_starts": 3, **CHANNEL})
    for _ in range(6):
        i0 = L.replay.n
        tr = _episode(L)
        src, states = L.channel.sources(11), np.concatenate([tr["gs"], tr["next_gs"][-1:]])
        log = L.observe(tr)
        for w, t0 in enumerate((0, 4, 8)):
            assert np.allclose(L.replay.sp[i0 + w], states[src[[t0, min(t0 + 4, 11)]]])
    assert np.isfinite(log["td_loss"])
