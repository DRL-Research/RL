"""MAPS-Q v3 options: residual zero-init z path, z dropout, z warm-up, per-agent z,
z-conditioned mixer, z refresh period, z bottleneck penalty."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import torch

from test_maps_q import SC_TRAIN, SC_VAL, _REPO, _args, _fill

PY = sys.executable


def _L(**kw):
    from src.baseline.common import build_learner
    torch.manual_seed(0)
    flags = {k: kw.pop(k) for k in list(kw) if isinstance(kw[k], bool)}
    a = _args(method="maps_q", **kw)
    a.update(flags)
    return build_learner("maps_q", a)


def test_residual_starts_as_own_state_agent():
    L = _L(z_residual=True)
    o = torch.randn(7, 4)
    for z in (torch.zeros(7, 4), torch.rand(7, 4) * 2 - 1):
        x = torch.cat([o, z], -1)
        assert torch.allclose(L.q(x), L.q.base(o))
    _fill(L)
    L._train_step()
    assert all(p.grad is not None for p in L.master.parameters())


def test_per_agent_z_shapes_and_gradient():
    L = _L(per_agent_z=True)
    s = torch.randn(5, 25)
    z = L._z(L.master, s)
    assert z.shape == (5, 3 * 4)
    x = L._with_z(torch.randn(5, 3, 4), z)
    assert x.shape == (15, 8)
    assert torch.equal(x.view(5, 3, 8)[:, 1, 4:], z.view(5, 3, 4)[:, 1])   # car i gets z_i
    _fill(L)
    L._train_step()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in L.master.parameters())


def test_mixer_z_master_gets_mixer_gradient():
    L = _L(mixer="qmix", mixer_z=True, per_agent_z=True)
    assert L.mixer.b1.in_features == 12
    _fill(L)
    L._train_step()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in L.master.parameters())


def test_mixer_z_requires_qmix():
    import pytest
    with pytest.raises(ValueError):
        _L(mixer="vdn", mixer_z=True)


def test_warmup_zero_z_in_training_only():
    L = _L(z_warmup_frac=0.5, episodes=100)
    assert L.z_warmup_eps == 50
    _fill(L)   # 1 episode observed
    L._train_step()
    assert all(p.grad is None for p in L.master.parameters())
    assert torch.equal(L._z(L.master, torch.ones(2, 25)), torch.zeros(2, 4))
    L.eval_mode()
    assert not torch.equal(L._z(L.master, torch.ones(2, 25)), torch.zeros(2, 4))


def test_dropout_zeroes_whole_samples():
    L = _L(z_dropout=0.5)
    z = torch.ones(1000, 4)
    zd = L._drop(z)
    rows = zd.sum(-1)
    assert set(rows.unique().tolist()) <= {0.0, 4.0}
    assert 300 < int((rows == 0).sum()) < 700


def test_z_period_holds_z_and_plan_states():
    L = _L(z_period=3)
    gs = [np.random.default_rng(t).uniform(-1, 1, 25).astype(np.float32) for t in range(7)]
    ctrl = np.zeros((3, 4), np.float32)
    L.episode_reset()
    zs = []
    for g in gs:
        L.greedy_act(g, ctrl, None)
        zs.append(L.last_z.copy())
    for t in range(7):
        assert np.allclose(zs[t], zs[(t // 3) * 3])
    assert not np.allclose(zs[0], zs[3])
    # replay plan states: s_plan[t] = gs[3*(t//3)], ns_plan follows the refresh rule
    T = 7
    rng = np.random.default_rng(0)
    traj = {"gs": np.stack(gs), "ctrl": np.zeros((T, 3, 4), np.float32),
            "next_gs": np.stack(gs[1:] + [gs[0] * 0 + 9]), "next_ctrl": np.zeros((T, 3, 4), np.float32),
            "act": rng.integers(0, 2, (T, 3)), "active": np.ones((T, 3), bool),
            "next_active": np.ones((T, 3), bool), "team_r": np.zeros(T, np.float32), "done": True}
    L.learning_starts = 10 ** 9
    L.observe(traj)
    sp, nsp = L.replay.sp[:T], L.replay.nsp[:T]
    for t in range(T):
        assert np.allclose(sp[t], gs[(t // 3) * 3])
    assert np.allclose(nsp[1], gs[0]) and np.allclose(nsp[2], gs[3]) and np.allclose(nsp[6], gs[6])
    L2 = _L(z_period=1)
    L2.learning_starts = 10 ** 9
    L2.observe(traj)
    assert np.allclose(L2.replay.sp[:T], L2.replay.s[:T]) and np.allclose(L2.replay.nsp[:T], L2.replay.ns[:T])


def test_z_ib_adds_penalty():
    a = _L(z_ib=0.0); _fill(a)
    b = _L(z_ib=10.0); _fill(b)
    np.random.seed(0); la = a._train_step()
    np.random.seed(0); lb = b._train_step()
    assert lb > la


def test_end_to_end_all_options(tmp_path):
    out = tmp_path / "run"
    cmd = [PY, os.path.join(_REPO, "scripts/training/train_baseline.py"), "--method", "maps_q", "--mixer", "qmix",
           "--out", str(out), "--seed", "0", "--episodes", "24", "--learning-starts", "4", "--log-every", "0",
           "--train-manifest", SC_TRAIN, "--z-residual", "--z-dropout", "0.3", "--z-warmup-frac", "0.25",
           "--per-agent-z", "--mixer-z", "--z-period", "2", "--z-ib", "0.01", "--master-lr", "1e-4"]
    subprocess.run(cmd, check=True, cwd=_REPO, capture_output=True)
    assert (out / "model.pt").exists()
    from src.baseline.common import load_policy
    import json
    cfg = json.load(open(out / "config.json"))
    act = load_policy(str(out), cfg)
    assert len(act(np.zeros(25, np.float32), np.zeros((3, 4), np.float32), None)) == 3
