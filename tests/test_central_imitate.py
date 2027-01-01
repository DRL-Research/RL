"""central_q --imitate sched, and central_q with a flawed scheduler (--aux-corrupt)."""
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
from test_central_q import _L as _central
from test_weak_teacher import REPO

FLAGS = ("--method central_q --own-obs egof --master-canon --master-arch attn --mixer qmix --agent-aux 1.0 --aux-target both --central-width 16 "
         "--hidden 32,32 --target-update-episodes 2 --learning-starts 1 --eps-decay-episodes 3 --aux-corrupt-mode fixed")


def _L(**kw):
    kw = {"imitate": "sched", **kw}
    use = kw.pop("label_at_use", False)
    from src.baseline.common import build_learner
    from test_maps_q import _args
    torch.manual_seed(0)
    a = _args(method="central_q", master_arch="attn", mixer="qmix", **kw)
    a["master_canon"], a["label_at_use"] = True, use
    return build_learner("central_q", a)


def test_loss_is_cross_entropy_and_ignores_the_reward():
    L = _L()
    _episode(L)
    L2 = copy.deepcopy(L)
    L2.replay.r[:], L2.replay.a[:], L2.replay.ns[:] = 1e6, 1 - L2.replay.a, 7.0
    np.random.seed(0)
    L.replay.sample(L.batch)
    sp, _ = L.replay.sample_plan()
    go, valid = L.replay.sample_sched()
    want = F.cross_entropy(L.q(sp)[valid], go[valid].long())
    before = copy.deepcopy(L.state_dict())
    np.random.seed(0)
    got = L._train_step()
    np.random.seed(0)
    assert got == pytest.approx(float(want.detach()), abs=1e-6) and L2._train_step() == got
    a, b = L.state_dict(), L2.state_dict()
    assert all(torch.equal(a[k][n], b[k][n]) for k in a for n in a[k])
    assert all(torch.equal(before["mixer"][n], a["mixer"][n]) for n in a["mixer"])
    assert any(not torch.equal(before["q"][n], a["q"][n]) for n in a["q"])


def test_learns_to_copy_with_the_labels_on():
    L = _L(lr=0.003, agent_aux=1.0, aux_target="both")
    _episode(L, T=300)
    random.seed(0), np.random.seed(0)
    for _ in range(400):
        L._aux_log = []
        L._train_step()
    assert L._aux_log[0]["agree"] > 0.95


def test_scheduler_drives_first():
    L = _L(eps_final=0.0)
    g, c, on = np.random.default_rng(0).uniform(-.9, .9, 25).astype(np.float32), np.zeros((3, 4), np.float32), np.ones(3, bool)
    L.episode_reset()
    assert L.act(g, c, on) == [int(x) for x in L._sched_buf[-1][0]]
    L.eps = 0.0
    L.episode_reset()
    assert L.act(g, c, on) == L._qvals(g, c).argmax(-1).tolist() and len(L._sched_buf) == 1


def test_flawed_scheduler_reaches_the_labels():
    from src.baseline.weak_sched import WeakScheduler
    assert isinstance(_central(agent_aux=1.0, aux_target="sched", aux_corrupt=0.2, aux_corrupt_mode="fixed")._fcfs, WeakScheduler)


def test_rejects():
    with pytest.raises(ValueError):
        _L(z_train_latency=2)
    _L(z_train_latency=2, label_at_use=True)
    with pytest.raises(SystemExit):
        _L(imitate="none", guide_weight=1.0)


@pytest.mark.parametrize("extra", ["--aux-corrupt 0.1", "--imitate sched --train-noise-pos 2 --train-noise-vel 1 --train-dyn 0.5 --train-uncontrolled 2 "
                                   "--z-train-latency 2 --z-train-loss 0.5 --label-at-use"])
def test_train_resume_and_eval(tmp_path, extra):
    from src.experiment.scenario_registry import layout_env_vars
    base = {**os.environ, **layout_env_vars("SC10RW"), "OMP_NUM_THREADS": "1"}

    def train(out, **env):
        return subprocess.run([sys.executable, f"{REPO}/scripts/training/train_baseline.py", "--out", out, "--seed", "3", "--episodes", "4", "--log-every",
                               "0", "--buffer-transitions", "5000", "--train-manifest", f"{REPO}/eval_manifests/SC10RW/id_train.csv", *FLAGS.split(),
                               *extra.split()], env={**base, **env}, cwd=REPO).returncode
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    assert train(a) == 0
    assert train(b, MAPS_CKPT_EVERY="2", MAPS_CKPT_EXIT_AT="2") == 75 and train(b, MAPS_CKPT_EVERY="2") == 0
    assert open(a + "/episode_metrics.csv").read() == open(b + "/episode_metrics.csv").read()
    assert subprocess.run([sys.executable, f"{REPO}/scripts/eval_job.py", "--run", a, "--manifest", f"{REPO}/eval_manifests/SC10RW/eval_val.csv",
                           "--out", a + "/ev", "--limit", "1", "--world", "mix", "--world-draw", "0"], env=base, cwd=REPO).returncode == 0
    assert os.path.exists(a + "/ev/DONE")
