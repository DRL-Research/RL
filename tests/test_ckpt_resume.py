"""A run killed after a checkpoint and resumed must equal an uninterrupted run bit for bit
(episode metrics and final weights). Covers the replay-based and the PPO learners."""
import os
import subprocess
import sys

import pytest
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, REPO)
from src.experiment.scenario_registry import layout_env_vars  # noqa: E402

FLAGS = {
    "qmix": "--method qmix --own-obs egof --hidden 32,32 --target-update-episodes 2 --learning-starts 1",
    "maps_q": "--method maps_q --own-obs egof --master-canon --master-arch attn --per-agent-z --embedding-size 4 "
              "--mixer qmix --master-aux 1.0 --aux-target both --hidden 32,32 --target-update-episodes 2 "
              "--learning-starts 1",
    "mappo": "--method mappo --own-obs egof --hidden 32,32 --batch-episodes 2",
}


def _train(out, flags, extra_env):
    env = {**os.environ, **layout_env_vars("SC8RW"), **extra_env}
    cmd = [sys.executable, os.path.join(REPO, "scripts/training/train_baseline.py"), "--out", out, "--seed", "3",
           "--episodes", "6", "--log-every", "0", "--buffer-transitions", "5000",
           "--train-manifest", os.path.join(REPO, "eval_manifests/SC8RW/id_train.csv")] + flags.split()
    return subprocess.run(cmd, env=env, cwd=REPO, capture_output=True).returncode


def _tensors(m, pre=""):
    if isinstance(m, dict):
        for k, v in m.items():
            yield from _tensors(v, f"{pre}/{k}")
    elif torch.is_tensor(m):
        yield pre, m


@pytest.mark.parametrize("method", sorted(FLAGS))
def test_resume_is_bit_identical(tmp_path, method):
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    assert _train(a, FLAGS[method], {}) == 0
    assert _train(b, FLAGS[method], {"MAPS_CKPT_EVERY": "3", "MAPS_CKPT_EXIT_AT": "3"}) == 75
    assert os.path.exists(os.path.join(b, "ckpt.pt"))
    assert _train(b, FLAGS[method], {"MAPS_CKPT_EVERY": "3"}) == 0
    assert os.path.exists(os.path.join(b, "resumed.json")) and not os.path.exists(os.path.join(b, "ckpt.pt"))
    assert open(os.path.join(a, "episode_metrics.csv")).read() == open(os.path.join(b, "episode_metrics.csv")).read()
    wa = dict(_tensors(torch.load(os.path.join(a, "model.pt"), weights_only=False)))
    wb = dict(_tensors(torch.load(os.path.join(b, "model.pt"), weights_only=False)))
    assert wa.keys() == wb.keys() and all(torch.equal(wa[k], wb[k]) for k in wa)


@pytest.mark.parametrize("method", ["qmix", "maps_q"])
def test_snapshot_leaves_training_unchanged(tmp_path, method):
    """MAPS_SNAPSHOT_AT must not change the run, and snap_<ep> must hold the weights at episode ep."""
    a, b, c = str(tmp_path / "a"), str(tmp_path / "b"), str(tmp_path / "c")
    assert _train(a, FLAGS[method], {}) == 0
    assert _train(b, FLAGS[method], {"MAPS_SNAPSHOT_AT": "3"}) == 0
    assert open(os.path.join(a, "episode_metrics.csv")).read() == open(os.path.join(b, "episode_metrics.csv")).read()
    wa = dict(_tensors(torch.load(os.path.join(a, "model.pt"), weights_only=False)))
    wb = dict(_tensors(torch.load(os.path.join(b, "model.pt"), weights_only=False)))
    assert all(torch.equal(wa[k], wb[k]) for k in wa)
    for f in ("model.pt", "config.json", "DONE"):
        assert os.path.exists(os.path.join(b, "snap_3", f))
    # a 3-episode run (same seed) ends where the 6-episode run's snapshot is
    env = {**os.environ, **layout_env_vars("SC8RW")}
    cmd = [sys.executable, os.path.join(REPO, "scripts/training/train_baseline.py"), "--out", c, "--seed", "3",
           "--episodes", "3", "--log-every", "0", "--buffer-transitions", "5000",
           "--train-manifest", os.path.join(REPO, "eval_manifests/SC8RW/id_train.csv")] + FLAGS[method].split()
    assert subprocess.run(cmd, env=env, cwd=REPO, capture_output=True).returncode == 0
    ws = dict(_tensors(torch.load(os.path.join(b, "snap_3", "model.pt"), weights_only=False)))
    wc = dict(_tensors(torch.load(os.path.join(c, "model.pt"), weights_only=False)))
    assert ws.keys() == wc.keys() and all(torch.equal(ws[k], wc[k]) for k in ws)
