"""--guide-weight (guided MAPS): the TD loss plus a fading large-margin loss on the scheduler's action (docstring of src/baseline/qmix.py)."""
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
    a = _args(method="maps_q", mixer="qmix", **{"guide_weight": 1.0, "guide_final": 0.0, "guide_episodes": 100, "guide_margin": 0.1, **kw})
    a["per_agent_z"], a["label_at_use"] = True, label_at_use
    return build_learner("maps_q", a)


def _step(L, episodes):
    L = copy.deepcopy(L)
    L.episodes, L._aux_log = episodes, []
    np.random.seed(0)
    loss = L._train_step()
    return loss, L


def test_loss_is_td_plus_weighted_margin():
    L = _L()
    _episode(L)
    np.random.seed(0)
    o, s, *_ = L.replay.sample(L.batch)
    go, valid = L.replay.sample_sched()
    q = L.q(L._with_z(o, L.master(s))).view(-1, 3, 2).detach()
    g = F.one_hot(go.long(), 2)
    want = ((q + 0.1 * (1 - g)).max(-1).values - (q * g).sum(-1))[valid].mean()      # DQfD's form
    plain, _ = _step(_with(L, 0.0), 0)
    for ep, w in ((0, 1.0), (50, 0.5), (100, 0.0), (500, 0.0)):
        got, M = _step(L, ep)
        assert M._aux_log[0]["guide"] == pytest.approx(float(want), abs=1e-6)
        assert got == pytest.approx(plain + w * float(want), abs=1e-5)


def _with(L, w):
    L = copy.deepcopy(L)
    L.guide = L.guide_final = w
    return L


def test_after_fading_the_update_is_exactly_maps():
    L = _L()
    _episode(L)
    a, b = _step(L, 100)[1].state_dict(), _step(_with(L, 0.0), 100)[1].state_dict()
    assert all(torch.equal(a[k][n], b[k][n]) for k in a for n in a[k])
    c = _step(L, 0)[1].state_dict()
    for k in ("q", "master"):
        assert any(not torch.equal(a[k][n], c[k][n]) for n in a[k])


def test_floor():
    L = _L(guide_final=0.1)
    for ep, w in ((0, 1.0), (50, 0.55), (100, 0.1), (9999, 0.1)):
        L.episodes = ep
        assert L.guide_now() == pytest.approx(w)


def test_who_drives():
    from src.baseline.fcfs import FCFSReservationPolicy
    L, act = _L(eps_final=0.0), np.ones(3, bool)
    G, C = (np.random.default_rng(0).uniform(-.9, .9, s).astype(np.float32) for s in ((60, 25), (60, 3, 4)))
    ref = FCFSReservationPolicy(0.25, 11.0)
    sched = [ref.decide(g, act) for g in G]
    L.episode_reset()
    assert [L.act(g, c, act) for g, c in zip(G, C)] == sched
    L.eps = L.eps_final
    L.episode_reset()
    assert [L.act(g, c, act) for g, c in zip(G, C)] == [L.greedy_act(g, c, act) for g, c in zip(G, C)] != sched


def test_learns_to_copy_and_uses_the_weak_teacher():
    from src.baseline.weak_sched import WeakScheduler
    assert isinstance(_L(aux_corrupt=0.2)._fcfs, WeakScheduler)
    L = _L(lr=0.003, guide_final=1.0)
    _episode(L, T=300)
    L.replay.r[:] = 0.0
    random.seed(0), np.random.seed(0)
    for _ in range(400):
        L._aux_log = []
        L._train_step()
    assert L._aux_log[0]["agree"] > 0.9


def test_rejects_unsupported():
    for kw in (dict(imitate="sched"), dict(z_period=2), dict(z_train_latency=2), dict(guide_weight=0.0, guide_final=0.1), dict(guide_margin=-1.0)):
        with pytest.raises(ValueError):
            _L(**kw)


@pytest.mark.parametrize("layout,extra", [("SC10RW", "--train-noise-pos 2 --train-uncontrolled 2 --z-train-latency 2 --z-train-loss 0.5 --label-at-use"),
                                          ("SC12RW", "--aux-corrupt 0.2 --aux-corrupt-mode fixed")])
def test_train_resume_and_eval(tmp_path, layout, extra):
    from src.experiment.scenario_registry import layout_env_vars
    from test_ckpt_resume import FLAGS
    base = {**os.environ, **layout_env_vars(layout), "OMP_NUM_THREADS": "1", "MAPS_SNAPSHOT_AT": "2"}

    def train(out, **env):
        return subprocess.run([sys.executable, f"{REPO}/scripts/training/train_baseline.py", "--out", out, "--seed", "3",
                               "--episodes", "4", "--log-every", "0", "--buffer-transitions", "5000", "--train-manifest",
                               f"{REPO}/eval_manifests/{layout}/id_train.csv", *FLAGS["maps_q"].split(), "--guide-weight", "1",
                               "--guide-episodes", "3", "--eps-decay-episodes", "3", *extra.split()], env={**base, **env}, cwd=REPO).returncode
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    assert train(a) == 0
    assert train(b, MAPS_CKPT_EVERY="2", MAPS_CKPT_EXIT_AT="2") == 75 and train(b, MAPS_CKPT_EVERY="2") == 0
    wa, wb = (torch.load(x + "/model.pt", weights_only=True) for x in (a, b))
    assert all(torch.equal(wa[k][n], wb[k][n]) for k in wa for n in wa[k])
    assert subprocess.run([sys.executable, f"{REPO}/scripts/eval_job.py", "--run", a, "--manifest", f"{REPO}/eval_manifests/{layout}/eval_val.csv",
                           "--out", a + "/ev", "--limit", "1", "--world", "mix", "--world-draw", "0"], env=base, cwd=REPO).returncode == 0


def test_gate():
    import importlib.util
    spec = importlib.util.spec_from_file_location("ga", f"{REPO}/scripts/cluster/2026-12-30-guided-maps.py")
    ga = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ga)
    t = {"GA10": {"maps": [78], "copy": [85], **{g: [80] for g in ga.GUIDED}}, "GA12": {"maps": [80], "copy": [70], **{g: [80] for g in ga.GUIDED}}}
    assert ga.gate(t)[2] is False
    t["GA10"]["guided_3"], t["GA12"]["guided_3"] = [84], [78]        # exactly at both limits
    assert ga.gate(t)[0] == "guided_3" and ga.gate(t)[2] is True
    t["GA12"]["guided_3"] = [77.9]
    assert ga.gate(t)[2] is False
