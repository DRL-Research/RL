"""COPA (src/baseline/copa.py), and end-to-end runs (resume identity, snapshots, eval) of copa and central_q."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from test_ckpt_resume import _tensors
from test_maps_q import _REPO, _args

from src.experiment.scenario_registry import layout_env_vars


def _L(canon=False, **kw):
    from src.baseline.common import build_learner
    torch.manual_seed(0)
    a = _args(method="copa", **{"z_period": 4, "copa_hidden": 32, "learning_starts": 10 ** 9, **kw})
    a["master_canon"] = canon
    return build_learner("copa", a)


def _traj(T=10, seed=0, done=True):
    """Consistent episode (next state = state at t + 1); car 2 arrives at step 5 (row becomes zero)."""
    rng = np.random.default_rng(seed)
    gs = rng.uniform(-0.6, 0.6, (T + 1, 25)).astype(np.float32)
    gs.reshape(T + 1, 5, 5)[:, :, 4] = 0
    active = np.ones((T + 1, 3), bool)
    gs.reshape(T + 1, 5, 5)[5:, 2] = 0
    active[5:, 2] = False
    ctrl = gs.reshape(T + 1, 5, 5)[:, :3, :4].copy()
    return {"gs": gs[:-1], "next_gs": gs[1:], "ctrl": ctrl[:-1], "next_ctrl": ctrl[1:],
            "act": rng.integers(0, 2, (T, 3)), "active": active[:-1], "next_active": active[1:],
            "team_r": rng.normal(size=T).astype(np.float32), "done": done}


def _batch(L):
    r = L.replay
    return tuple(torch.as_tensor(x[:r.n]) for x in (r.o, r.s, r.m, r.a, r.r, r.d, r.valid))


def test_z_is_held_for_T_steps_sampled_in_training_mean_at_eval():
    L, tr = _L(), _traj(12)
    def run(f):
        L.episode_reset()
        out = []
        for t in range(12):
            f(tr["gs"][t], tr["ctrl"][t], tr["active"][t])
            out.append(L.last_z.copy())
        return np.stack(out)
    for f in (L.act, L.greedy_act):
        z = run(f)
        for t in range(12):
            assert np.array_equal(z[t], z[t - t % 4])
        assert not np.array_equal(z[0], z[4]) and not np.array_equal(z[4], z[8])
    assert np.array_equal(run(L.greedy_act), run(L.greedy_act))
    assert not np.array_equal(run(L.act), run(L.act))
    mu = L.coach.mean(L.coach.enc(torch.as_tensor(tr["gs"][4:5])))[0].reshape(-1).detach().numpy()
    assert np.allclose(run(L.greedy_act)[5], mu, atol=1e-6)


def test_replay_windows():
    L, tr = _L(), _traj(10)
    L.observe(tr)
    r = L.replay
    assert r.n == 3 and r.valid[:3].sum(1).tolist() == [4, 4, 2]
    assert np.array_equal(r.s[0], tr["gs"][:5]) and np.array_equal(r.s[1, 4], tr["gs"][8])
    assert np.array_equal(r.s[2, 2], tr["next_gs"][9]) and not r.s[2, 3:].any()
    assert r.d[:3].sum() == 1 and r.d[2, 1] == 1
    assert np.array_equal(r.m[1, :4], tr["active"][4:8])
    L2 = _L()
    L2.observe(_traj(10, done=False))
    assert L2.replay.d.sum() == 0                    # time limit: bootstrapped


@pytest.mark.parametrize("canon", [False, True])
def test_training_unroll_equals_acting(canon):
    """The replayed window reproduces the Q-values of the acting pass (same z: strategy without noise)."""
    L, tr = _L(canon), _traj(10)
    qs, f = [], L.q.forward
    L.q.forward = lambda *x: (lambda out: qs.append(out[0].detach()) or out)(f(*x))
    L.episode_reset()
    acts = [L.greedy_act(tr["gs"][t], tr["ctrl"][t], tr["active"][t]) for t in range(10)]
    L.q.forward = f
    L.observe({**tr, "act": np.array(acts)})
    o, s, m, a, r, d, valid = _batch(L)
    orig = L.coach.strategy
    L.coach.strategy = lambda h, sample=True: orig(h, False)
    q, _, _ = L._unroll(L.q, L.coach, o, s, torch.nn.functional.one_hot(a, 2).float())
    for t in range(10):
        assert torch.allclose(q[t // 4, t % 4], qs[t], atol=1e-5)
    assert torch.allclose(q[0, 4], qs[4], atol=1e-5)         # state after a full window = start of the next one


def test_variational_loss_reaches_coach_and_posterior_only():
    L = _L()
    L.observe(_traj(12))
    nets = (L.coach, L.posterior, L.q, L.mixer)
    grads = lambda n: sum(float(p.grad.abs().sum()) for p in n.parameters() if p.grad is not None)
    L._losses(_batch(L))["vi_nll"].backward()
    assert grads(L.coach.enc) > 0 and grads(L.coach.mean) > 0 and grads(L.coach.logvar) > 0
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in L.posterior.mean.parameters())
    assert grads(L.posterior.first) > 0 and grads(L.posterior.later) > 0
    assert grads(L.q) == 0 and grads(L.mixer) == 0
    for n in nets:
        n.zero_grad()
    L._losses(_batch(L))["z_entropy"].backward()
    assert grads(L.coach.logvar) > 0 and grads(L.coach.mean) == 0 and grads(L.posterior) == 0
    for n in nets:
        n.zero_grad()
    L._losses(_batch(L))["td_loss"].backward()
    assert grads(L.coach.mean) > 0 and grads(L.q) > 0 and grads(L.mixer) > 0 and grads(L.posterior) == 0


def test_absent_cars_do_not_matter():
    """Losses are finite with arrived cars, and what is stored in an inactive car's action has no effect."""
    L = _L()
    L.observe(_traj(12))
    b = _batch(L)
    a2 = b[3].clone()
    a2[b[2][:, :-1] == 0] ^= 1
    torch.manual_seed(3); x = L._losses(b)
    torch.manual_seed(3); y = L._losses((*b[:3], a2, *b[4:]))
    assert all(torch.isfinite(v) for v in x.values())
    assert all(torch.allclose(x[k], y[k]) for k in x)


def test_mixer_is_monotonic():
    L = _L()
    q = torch.randn(6, 3, requires_grad=True)
    L.mixer(q, torch.randn(6, 3, 32), torch.ones(6, 3)).sum().backward()
    assert (q.grad >= 0).all()


def test_learning_updates_all_networks_not_the_targets():
    L = _L(learning_starts=1)
    nets = (L.coach, L.q, L.mixer, L.posterior)
    before = [[p.detach().clone() for p in n.parameters()] for n in nets]
    out = L.observe(_traj(12))
    assert {"td_loss", "vi_nll", "z_entropy"} <= set(out) and np.isfinite(list(out.values())).all()
    for n, b in zip(nets, before):
        assert any(not torch.equal(x, y) for x, y in zip(b, n.parameters()))
    assert all(torch.equal(x, y) for x, y in zip(before[1], L.q_t.parameters()))


def test_neighbour_observation():
    L = _L(sense_radius=50, learning_starts=1)
    tr = _traj(12)
    assert len(L.act(tr["gs"][0], tr["ctrl"][0], tr["active"][0])) == 3
    assert np.isfinite(L.observe(tr)["td_loss"])


def test_no_labels_and_period_required():
    for kw in ({"master_aux": 1.0}, {"agent_aux": 1.0}, {"z_period": 1}):
        with pytest.raises(ValueError):
            _L(**kw)


COMMON = ("--master-canon --mixer qmix --target-update-episodes 2 --learning-starts 1 --buffer-transitions 5000 "
          "--log-every 0 --episodes 6 --seed 3 ")
FLAGS = {"copa": COMMON + "--method copa --own-obs egof --z-period 4 --embedding-size 8 --copa-hidden 32",
         "central_q": COMMON + "--method central_q --master-arch attn --agent-aux 1.0 --aux-target both --hidden 32,32"}


def _run(script, args, layout, env=None):
    return subprocess.run([sys.executable, os.path.join(_REPO, "scripts", script)] + args, cwd=_REPO, capture_output=True,
                          text=True, env={**os.environ, "OMP_NUM_THREADS": "1", **layout_env_vars(layout), **(env or {})})


def _train(out, method, layout, env=None):
    return _run("training/train_baseline.py", ["--out", out, "--train-manifest", f"eval_manifests/{layout}/id_train.csv"]
                + FLAGS[method].split(), layout, env)


def _eval(run, out, layout):
    r = _run("eval_job.py", ["--run", run, "--manifest", f"eval_manifests/{layout}/eval_id.csv", "--out", out,
                             "--limit", "2"], layout)
    assert r.returncode == 0, r.stderr
    return pd.read_csv(os.path.join(out, "eval.csv")).episodes_sha256[0]


@pytest.mark.parametrize("method", sorted(FLAGS))
def test_resume_snapshot_and_eval(tmp_path, method):
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    r = _train(a, method, "SC8RW", {"MAPS_SNAPSHOT_AT": "3"})
    assert r.returncode == 0, r.stderr
    assert _train(b, method, "SC8RW", {"MAPS_CKPT_EVERY": "3", "MAPS_CKPT_EXIT_AT": "3"}).returncode == 75
    assert _train(b, method, "SC8RW", {"MAPS_CKPT_EVERY": "3"}).returncode == 0
    assert os.path.exists(os.path.join(b, "resumed.json"))
    assert open(os.path.join(a, "episode_metrics.csv")).read() == open(os.path.join(b, "episode_metrics.csv")).read()
    wa, wb = (dict(_tensors(torch.load(os.path.join(x, "model.pt"), weights_only=True))) for x in (a, b))
    assert wa.keys() == wb.keys() and all(torch.equal(wa[k], wb[k]) for k in wa)
    e = str(tmp_path / "e")
    assert _eval(a, e + "1", "SC8RW") == _eval(a, e + "2", "SC8RW")      # deterministic
    _eval(os.path.join(a, "snap_3"), e + "3", "SC8RW")


@pytest.mark.parametrize("layout", ["SC10RW", "SC12RW", "DI8RW", "DI10RW", "DI12RW"])
@pytest.mark.parametrize("method", sorted(FLAGS))
def test_other_layouts(tmp_path, method, layout):
    out = str(tmp_path / "r")
    r = _train(out, method, layout)
    assert r.returncode == 0, r.stderr
    _eval(out, str(tmp_path / "e"), layout)
