"""--aux-corrupt: a scheduler that makes mistakes, as label maker and as a policy (src/baseline/weak_sched.py)."""
import os
import pickle
import random
import subprocess
import sys

import numpy as np
import pytest
import torch

from test_aux_sched import _L, _episode

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))


class _Go:
    """A scheduler that always says go."""

    def episode_reset(self):
        pass

    def decide(self, gs, active):
        return [1, 1, 1]


def _weak(**kw):
    from src.baseline.weak_sched import WeakScheduler
    return WeakScheduler(_Go(), **kw)


def _states(T, seed=0):
    return np.random.default_rng(seed).uniform(-0.9, 0.9, (T, 25)).astype(np.float32)


def test_random_mistakes_are_held_and_have_the_right_rate():
    w = _weak(p=0.3, seed=1, hold=4)
    g, act = _states(1)[0], np.ones(3, bool)
    d = np.array([w.decide(g, act) for _ in range(8000)])
    blocks = d.reshape(-1, 4, 3)
    assert (blocks == blocks[:, :1]).all()                       # constant within a block of 4 steps
    assert abs((d == 0).mean() - 0.3) < 0.02
    assert abs(np.corrcoef(blocks[:, 0, 0], blocks[:, 0, 1])[0, 1]) < 0.06   # cars independent


def test_an_episode_starts_with_a_new_draw():
    w = _weak(p=0.5, seed=0, hold=100)
    g, act, seen = _states(1)[0], np.ones(3, bool), set()
    for _ in range(30):
        w.episode_reset()
        seen.add(tuple(w.decide(g, act)))
    assert len(seen) > 4


def test_fixed_mistakes_repeat():
    w, same, other = _weak(p=0.4, seed=3, mode="fixed"), _weak(p=0.4, seed=3, mode="fixed"), _weak(p=0.4, seed=4, mode="fixed")
    G, act = _states(300), np.ones(3, bool)
    d = [w.decide(g, act) for g in G]
    w.episode_reset()
    assert d == [w.decide(g, act) for g in G] == [same.decide(g, act) for g in G]
    assert d != [other.decide(g, act) for g in G]
    assert w.table.sum() == round(0.4 * w.table.size)


def test_labels_are_the_executable_weak_scheduler():
    """The labels in replay are what the same corrupted scheduler does when it drives (same seed, same states)."""
    from src.baseline.fcfs import FCFSReservationPolicy
    from src.baseline.weak_sched import WeakScheduler
    for mode in ("random", "fixed"):
        L = _L(aux_target="both", aux_corrupt=0.4, aux_corrupt_mode=mode)
        traj = _episode(L)
        clean, weak = FCFSReservationPolicy(0.25, 11.0), WeakScheduler(FCFSReservationPolicy(0.25, 11.0), 0.4, seed=0, mode=mode)
        T = len(traj["team_r"])
        c = np.array([clean.decide(g, a) for g, a in zip(traj["gs"], traj["active"])])
        w = np.array([weak.greedy_act(g, None, a) for g, a in zip(traj["gs"], traj["active"])])
        assert np.array_equal(L.replay.fgo[:T], w) and (w != c).any()


def test_order_labels_stay_clean():
    a, b = _L(aux_target="both"), _L(aux_target="both", aux_corrupt=0.4)
    sp = torch.as_tensor(_states(20))
    assert torch.equal(a._aux_targets(sp)[0], b._aux_targets(sp)[0])


def test_off_builds_no_wrapper_and_on_uses_no_global_random_numbers():
    from src.baseline.weak_sched import WeakScheduler
    assert not isinstance(_L(aux_target="both")._fcfs, WeakScheduler)
    trajs, states = [], []
    for p in (0.0, 0.4):
        L = _L(aux_target="both", aux_corrupt=p)
        random.seed(5), np.random.seed(5), torch.manual_seed(5)
        trajs.append(_episode(L))
        states.append((random.getstate(), np.random.get_state()[1].tolist(), torch.get_rng_state().tolist()))
    assert states[0] == states[1]


def test_generator_survives_pickling():
    w = _weak(p=0.5, seed=2)
    g, act = _states(1)[0], np.ones(3, bool)
    [w.decide(g, act) for _ in range(7)]
    v = pickle.loads(pickle.dumps(w))
    assert [w.decide(g, act) for _ in range(50)] == [v.decide(g, act) for _ in range(50)]


def test_needs_scheduler_labels():
    with pytest.raises(ValueError):
        _L(aux_target="order", aux_corrupt=0.2)


@pytest.mark.parametrize("layout", ["SC8RW", "SC10RW", "SC12RW", "DI8RW"])
def test_train_resume_and_eval(tmp_path, layout):
    """Resume equals an uninterrupted run, and eval_job scores the final model and a snapshot."""
    from src.experiment.scenario_registry import layout_env_vars
    from test_ckpt_resume import FLAGS
    base = {**os.environ, **layout_env_vars(layout), "OMP_NUM_THREADS": "1", "MAPS_SNAPSHOT_AT": "2"}
    tr = os.path.join(REPO, "scripts/training/train_baseline.py")

    def train(out, **env):
        return subprocess.run([sys.executable, tr, "--out", out, "--seed", "3", "--episodes", "4", "--log-every", "0",
                               "--buffer-transitions", "5000", "--train-manifest", f"{REPO}/eval_manifests/{layout}/id_train.csv",
                               *FLAGS["maps_q"].split(), "--aux-corrupt", "0.4"], env={**base, **env}, cwd=REPO).returncode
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
