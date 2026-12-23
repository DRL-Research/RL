"""--agent-aux: QMIX with MAPS's arrival-order targets on the last hidden layer of the car's own Q-net."""

import pytest
import torch

from test_aux_sched import _episode
from test_maps_q import _args


def _L(method="qmix", **kw):
    from src.baseline.common import build_learner
    torch.manual_seed(0)
    return build_learner(method, _args(method=method, **kw))


def _train(L, n=3):
    _episode(L)
    torch.manual_seed(1)
    import numpy as np
    np.random.seed(1)
    for _ in range(n):
        L._train_step()
    return L


def test_off_by_default_and_identical_to_zero():
    a, b = _train(_L()), _train(_L(agent_aux=0.0))
    assert a.aux_head is None and len(a.opt.param_groups) == 1
    assert all(torch.equal(x, y) for x, y in zip(a.q.parameters(), b.q.parameters()))


def test_trains_the_q_net_and_leaves_the_policy_input_alone():
    plain, L = _L(), _L(agent_aux=1.0)
    assert all(torch.equal(x, y) for x, y in zip(plain.q.parameters(), L.q.parameters()))   # same start
    before = L.aux_head.weight.clone()
    _train(plain), _train(L)
    assert not torch.equal(before, L.aux_head.weight)
    assert not torch.equal(plain.q[0].weight, L.q[0].weight)
    assert [p.shape for p in L.q.parameters()] == [p.shape for p in plain.q.parameters()]


def test_not_applied_to_a_master_method():
    assert _L("maps_q", agent_aux=1.0).agent_aux == 0.0


def test_needs_mlp_worker():
    with pytest.raises(ValueError):
        _L(agent_aux=1.0, worker_arch="attn")


def test_saved_model_loads_for_acting(tmp_path):
    L = _train(_L(agent_aux=1.0))
    M = _L(agent_aux=1.0)
    M.load_state_dict(L.state_dict())
    assert all(torch.equal(x, y) for x, y in zip(L.q.parameters(), M.q.parameters()))
