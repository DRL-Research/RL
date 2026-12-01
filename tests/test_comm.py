"""
CommNet / TarMAC communication baselines (src/baseline/comm.py).

* shapes for N_CTRL agents (and a 4-car net); the learner works with MAPS_N_CTRL=4
* an inactive agent's message does not change the other agents' Q
* permutation equivariance of the shared network
* state_dict round trip; observe() on a synthetic trajectory runs TD steps that update the net
"""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from src.baseline.comm import CommAgentQ, CommLearner  # noqa: E402
from src.baseline.common import GLOBAL_DIM, N_CTRL, STATE_DIM  # noqa: E402

KINDS = ("commnet", "tarmac")


def _args(**kw):
    a = {"hidden": "32,32", "msg_dim": 4, "comm_rounds": 1, "q_batch": 16, "learning_starts": 1,
         "updates_per_episode": 2, "target_update_episodes": 1}
    a.update(kw)
    return a


def _traj(T=12, rng=None):
    rng = rng or np.random.default_rng(0)
    active = np.ones((T, N_CTRL), bool)
    active[T // 2:, 0] = False                       # agent 0 arrives mid-episode
    nxt = np.concatenate([active[1:], active[-1:]], 0)
    return {
        "gs": rng.normal(size=(T, GLOBAL_DIM)).astype(np.float32),
        "ctrl": rng.normal(size=(T, N_CTRL, STATE_DIM)).astype(np.float32),
        "next_gs": rng.normal(size=(T, GLOBAL_DIM)).astype(np.float32),
        "next_ctrl": rng.normal(size=(T, N_CTRL, STATE_DIM)).astype(np.float32),
        "act": rng.integers(0, 2, size=(T, N_CTRL)).astype(np.int64),
        "active": active, "next_active": nxt,
        "team_r": rng.normal(size=T).astype(np.float32), "done": True, "truncated": False,
    }


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n", [N_CTRL, 4])
@pytest.mark.parametrize("rounds", [1, 2])
def test_shapes(kind, n, rounds):
    torch.manual_seed(0)
    net = CommAgentQ(kind, STATE_DIM, [32, 32], msg_dim=4, rounds=rounds)
    q = net(torch.randn(5, n, STATE_DIM), torch.ones(5, n, dtype=torch.bool))
    assert q.shape == (5, n, 2) and torch.isfinite(q).all()


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("rounds", [1, 2])
def test_inactive_message_masked(kind, rounds):
    torch.manual_seed(0)
    n = max(N_CTRL, 3)
    net = CommAgentQ(kind, STATE_DIM, [32, 32], msg_dim=4, rounds=rounds)
    o = torch.randn(1, n, STATE_DIM)
    act = torch.ones(1, n, dtype=torch.bool)
    act[0, 0] = False
    q1 = net(o, act)
    o2 = o.clone()
    o2[0, 0] = torch.randn(STATE_DIM) * 10.0         # change the inactive agent's state
    q2 = net(o2, act)
    assert torch.allclose(q1[0, 1:], q2[0, 1:], atol=1e-6)
    # ...whereas the same change from an active agent does reach the others
    q3, q4 = net(o, torch.ones(1, n, dtype=torch.bool)), net(o2, torch.ones(1, n, dtype=torch.bool))
    assert not torch.allclose(q3[0, 1:], q4[0, 1:], atol=1e-6)


@pytest.mark.parametrize("kind", KINDS)
def test_lone_agent_no_peers(kind):
    net = CommAgentQ(kind, STATE_DIM, [16], msg_dim=4)
    act = torch.zeros(2, N_CTRL, dtype=torch.bool)
    act[:, 1] = True
    q = net(torch.randn(2, N_CTRL, STATE_DIM), act)
    assert torch.isfinite(q).all()


@pytest.mark.parametrize("kind", KINDS)
def test_permutation_equivariance(kind):
    torch.manual_seed(1)
    net = CommAgentQ(kind, STATE_DIM, [32, 32], msg_dim=4, rounds=2)
    n = 4
    o = torch.randn(3, n, STATE_DIM)
    act = torch.tensor([[1, 1, 0, 1]] * 3, dtype=torch.bool)
    perm = torch.tensor([2, 0, 3, 1])
    q = net(o, act)
    qp = net(o[:, perm], act[:, perm])
    assert torch.allclose(q[:, perm], qp, atol=1e-5)


@pytest.mark.parametrize("kind", KINDS)
def test_state_dict_round_trip_and_params(kind):
    torch.manual_seed(0)
    l1 = CommLearner(kind, _args())
    torch.manual_seed(1)
    l2 = CommLearner(kind, _args())
    l2.load_state_dict(l1.state_dict())
    gs = np.zeros(GLOBAL_DIM, np.float32)
    ctrl = np.random.default_rng(0).normal(size=(N_CTRL, STATE_DIM)).astype(np.float32)
    act = np.ones(N_CTRL, bool)
    assert torch.equal(l1._qvals(gs, ctrl, act), l2._qvals(gs, ctrl, act))
    assert len(l1.greedy_act(gs, ctrl, act)) == N_CTRL and len(l1.act(gs, ctrl, act)) == N_CTRL
    pc = l1.param_counts()
    assert pc["agent_q"] == pc["execution"] > 0


@pytest.mark.parametrize("kind", KINDS)
def test_observe_trains(kind):
    torch.manual_seed(0)
    np.random.seed(0)
    learner = CommLearner(kind, _args(agent_id=True))
    before = [p.detach().clone() for p in learner.q.parameters()]
    out = learner.observe(_traj())
    assert out is not None and np.isfinite(out["td_loss"])
    after = list(learner.q.parameters())
    assert any(not torch.equal(b, p) for b, p in zip(before, after))
    # the message layer itself receives gradient through the TD loss
    assert learner.q.msg[0].weight.grad is not None and learner.q.msg[0].weight.grad.abs().sum() > 0


def test_four_cars_learner():
    code = ("import numpy as np, torch\n"
            "from src.baseline.comm import CommLearner\n"
            "from src.baseline.common import N_CTRL, GLOBAL_DIM\n"
            "assert N_CTRL == 4\n"
            "for k in ('commnet', 'tarmac'):\n"
            "    l = CommLearner(k, {'hidden': '16,16', 'learning_starts': 1, 'q_batch': 8})\n"
            "    T = 6\n"
            "    tr = dict(gs=np.zeros((T, GLOBAL_DIM), np.float32), next_gs=np.zeros((T, GLOBAL_DIM), np.float32),\n"
            "              ctrl=np.random.randn(T, 4, 4).astype(np.float32), next_ctrl=np.random.randn(T, 4, 4).astype(np.float32),\n"
            "              act=np.zeros((T, 4), np.int64), active=np.ones((T, 4), bool), next_active=np.ones((T, 4), bool),\n"
            "              team_r=np.ones(T, np.float32), done=False, truncated=True)\n"
            "    assert l.observe(tr) is not None\n"
            "    assert len(l.greedy_act(np.zeros(GLOBAL_DIM), np.zeros((4, 4)), np.ones(4, bool))) == 4\n")
    env = dict(os.environ, MAPS_N_CTRL="4", MAPS_N_SLOTS="6")
    r = subprocess.run([sys.executable, "-c", code], cwd=_REPO, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
