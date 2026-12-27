"""--imitate sched: MAPS's networks trained only to copy the scheduler (DAgger; docstring of src/baseline/qmix.py)."""
import copy
import os
import random
import subprocess
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from test_aux_sched import _episode
from test_maps_q import _args
from test_weak_teacher import REPO


def _L(label_at_use=False, **kw):
    from src.baseline.common import build_learner
    torch.manual_seed(0)
    a = _args(method="maps_q", mixer="qmix", imitate="sched", **kw)
    a["per_agent_z"], a["label_at_use"] = True, label_at_use
    return build_learner("maps_q", a)


def test_loss_is_cross_entropy_on_the_scheduler_and_ignores_the_reward():
    L = _L()
    _episode(L)
    L2 = copy.deepcopy(L)
    L2.replay.r[:] = 1e6                                   # no reward, no recorded action, no next state enters
    L2.replay.a[:], L2.replay.no[:], L2.replay.ns[:] = 1 - L2.replay.a, 7.0, 7.0
    np.random.seed(0)
    o, s, *_ = L.replay.sample(L.batch)
    go, valid = L.replay.sample_sched()
    q = L.q(L._with_z(o, L.master(s))).view(-1, 3, 2)
    want = F.cross_entropy(q[valid], go[valid].long())
    mixer = copy.deepcopy(L.mixer.state_dict())
    before = copy.deepcopy(L.state_dict())
    np.random.seed(0)
    got = L._train_step()
    np.random.seed(0)
    assert got == pytest.approx(float(want.detach()), abs=1e-6) and L2._train_step() == got
    a, b = L.state_dict(), L2.state_dict()
    assert all(torch.equal(a[k][n], b[k][n]) for k in a for n in a[k])
    assert all(torch.equal(mixer[n], a["mixer"][n]) for n in mixer)
    for k in ("q", "master"):                              # Worker and, through the message, Master both learn
        assert any(not torch.equal(before[k][n], a[k][n]) for n in a[k])


def test_who_drives():
    """beta = 1 at the start: the scheduler; beta = 0 after the decay: the learner, whose labels are still recorded."""
    from src.baseline.fcfs import FCFSReservationPolicy
    L, G, C, act = _L(eps_final=0.0), *(np.random.default_rng(0).uniform(-.9, .9, s).astype(np.float32) for s in ((60, 25), (60, 3, 4))), np.ones(3, bool)
    ref = FCFSReservationPolicy(0.25, 11.0)
    sched = [ref.decide(g, act) for g in G]
    L.episode_reset()
    assert [L.act(g, c, act) for g, c in zip(G, C)] == sched
    L.eps = L.eps_final
    L.episode_reset()
    own = [L.act(g, c, act) for g, c in zip(G, C)]
    assert own == [L.greedy_act(g, c, act) for g, c in zip(G, C)] != sched
    assert np.array_equal([b[0] for b in L._sched_buf], sched)


def test_learns_to_copy():
    L = _L(lr=0.003)
    _episode(L, T=300)
    random.seed(0), np.random.seed(0)
    for _ in range(400):
        L._aux_log = []
        L._train_step()
    assert L._aux_log[0]["agree"] > 0.95


def test_labels_of_the_message_can_stay_on():
    L = _L(master_aux=1.0, aux_target="both")
    _episode(L)
    L._aux_log = []
    L._train_step()
    assert {"imitation", "agree", "aux_order", "aux_sched"} <= set(L._aux_log[0]) and len(L._aux_log) == 1


def test_copies_the_weak_scheduler_too():
    from src.baseline.weak_sched import WeakScheduler
    assert isinstance(_L(aux_corrupt=0.4)._fcfs, WeakScheduler)


def test_rejects_unsupported():
    from src.baseline.common import build_learner
    with pytest.raises(ValueError):
        _L(z_period=2)
    a = _args(method="qmix")
    a["imitate"] = "sched"
    with pytest.raises(ValueError):
        build_learner("qmix", a)


@pytest.mark.parametrize("layout", ["SC8RW", "SC10RW", "SC12RW", "DI8RW"])
def test_train_resume_and_eval(tmp_path, layout):
    from src.experiment.scenario_registry import layout_env_vars
    from test_ckpt_resume import FLAGS
    base = {**os.environ, **layout_env_vars(layout), "OMP_NUM_THREADS": "1", "MAPS_SNAPSHOT_AT": "2"}

    def train(out, **env):
        return subprocess.run([sys.executable, f"{REPO}/scripts/training/train_baseline.py", "--out", out, "--seed", "3",
                               "--episodes", "4", "--log-every", "0", "--buffer-transitions", "5000", "--train-manifest",
                               f"{REPO}/eval_manifests/{layout}/id_train.csv", *FLAGS["maps_q"].split(), "--imitate", "sched",
                               "--eps-decay-episodes", "3"], env={**base, **env}, cwd=REPO).returncode
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    assert train(a) == 0
    assert train(b, MAPS_CKPT_EVERY="2", MAPS_CKPT_EXIT_AT="2") == 75 and train(b, MAPS_CKPT_EVERY="2") == 0
    assert open(a + "/episode_metrics.csv").read() == open(b + "/episode_metrics.csv").read()
    wa, wb = (torch.load(x + "/model.pt", weights_only=True) for x in (a, b))
    assert all(torch.equal(wa[k][n], wb[k][n]) for k in wa for n in wa[k])
    for run in (a, a + "/snap_2"):
        assert subprocess.run([sys.executable, f"{REPO}/scripts/eval_job.py", "--run", run, "--manifest",
                               f"{REPO}/eval_manifests/{layout}/eval_val.csv", "--out", run + "/ev", "--limit", "1"],
                              env=base, cwd=REPO).returncode == 0
        assert os.path.exists(run + "/ev/DONE")


def test_channel_copies_the_decision_of_the_step_in_which_it_is_used():
    """With late and lost messages: the plan state is the one behind the held message, the label is the scheduler's at the current step."""
    from src.baseline.fcfs import FCFSReservationPolicy
    with pytest.raises(ValueError):
        _L(z_train_latency=2)
    random.seed(0)
    L = _L(z_train_latency=2, z_train_loss=0.5, label_at_use=True)
    act, ref, delayed = np.ones(3, bool), FCFSReservationPolicy(0.25, 11.0), 0
    for ep in range(6):
        rng = np.random.default_rng(ep)
        G, C = rng.uniform(-.9, .9, (12, 25)).astype(np.float32), rng.uniform(-.9, .9, (12, 3, 4)).astype(np.float32)
        L.episode_reset(); ref.episode_reset()
        want = [ref.decide(g, act) for g in G]
        for g, c in zip(G, C):
            L.act(g, c, act)
        src, n0 = list(L._z_src), L.replay.n
        delayed += src != list(range(12))
        on = np.ones((12, 3), bool)
        L.observe(dict(gs=G, ctrl=C, act=np.zeros((12, 3), int), active=on, team_r=np.zeros(12, np.float32), next_gs=np.roll(G, -1, 0),
                       next_ctrl=np.roll(C, -1, 0), next_active=on, done=True))
        assert np.array_equal(L.replay.sp[n0:n0 + 12], G[src]) and np.array_equal(L.replay.fgo[n0:n0 + 12], np.asarray(want, np.float32))
    assert delayed
