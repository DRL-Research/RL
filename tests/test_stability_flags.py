"""
Stability knobs of train_single_master.py (src/training/stability.py).

* every new flag at its default reproduces the legacy run exactly;
* EMA / --diag-log do not perturb training (same metrics) and --save-at / --ema
  write checkpoints that load like the normal ones;
* the PPO path and the Worker log-prob fix run end to end;
* the documented legacy log-prob broadcast exists (guards the fix's rationale).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile

import pytest
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCRIPT = os.path.join(_REPO, "scripts", "training", "train_single_master.py")
_BASE = ["--episodes", "6", "--seed", "1", "--agent-lr", "3e-4", "--ent-coef", "0.05",
         "--gamma", "0.99", "--gae-lambda", "0.95", "--master-reward", "return_min",
         "--worker-reward", "team"]
_DEFAULTS = ["--lr-schedule", "constant", "--lr-floor", "0.0", "--reward-scale", "1.0",
             "--ent-coef-final", "0.0", "--vf-coef", "1.0", "--max-grad-norm", "0.5",
             "--n-epochs", "1", "--ema", "0.0", "--save-at", ""]


def _train(out, *extra):
    env = dict(os.environ, OMP_NUM_THREADS="1")
    r = subprocess.run([sys.executable, _SCRIPT, *_BASE, "--out", str(out), *extra],
                       cwd=_REPO, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return out


def _md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def _weights(path):
    with zipfile.ZipFile(path) as z:
        return torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu")


def _same_weights(a, b):
    wa, wb = _weights(a), _weights(b)
    return wa.keys() == wb.keys() and all(torch.equal(wa[k], wb[k]) for k in wa)


@pytest.fixture(scope="module")
def legacy(tmp_path_factory):
    return _train(tmp_path_factory.mktemp("legacy") / "run")


def test_defaults_reproduce_legacy(legacy, tmp_path):
    new = _train(tmp_path / "run", *_DEFAULTS)
    assert json.load(open(new / "summary.json")) == json.load(open(legacy / "summary.json"))
    assert _md5(new / "episode_metrics.csv") == _md5(legacy / "episode_metrics.csv")
    for m in ("agent", "master"):
        assert _same_weights(new / f"trained_model_{m}.pth", legacy / f"trained_model_{m}.pth")
    stab = json.load(open(new / "config.json"))["stability"]
    assert stab["ppo_mode"] is False and stab["ema"] == 0.0


def test_ema_save_at_diag_do_not_perturb_training(legacy, tmp_path):
    run = _train(tmp_path / "run", "--ema", "0.9", "--save-at", "3,6", "--diag-log")
    assert _md5(run / "episode_metrics.csv") == _md5(legacy / "episode_metrics.csv")
    # raw final == legacy final; trained_model_* is the EMA (different)
    for m in ("agent", "master"):
        assert _same_weights(run / f"trained_model_raw_{m}.pth", legacy / f"trained_model_{m}.pth")
        assert not _same_weights(run / f"trained_model_{m}.pth", legacy / f"trained_model_{m}.pth")
        assert _same_weights(run / "ckpt_ep6" / f"trained_model_{m}.pth", run / f"trained_model_{m}.pth")
    for k in (3, 6):
        c = run / f"ckpt_ep{k}"
        assert (c / "config.json").exists()
        assert (c / "trained_model_agent.pth").exists() and (c / "trained_model_master.pth").exists()
    assert (run / "ppo_diag.csv").read_text().count("\n") > 1


def test_checkpoint_loads_like_eval_job(tmp_path):
    run = _train(tmp_path / "run", "--ema", "0.9", "--save-at", "3")
    sys.path.insert(0, _REPO)
    from highwayenv.utils import patch_intersection_env, register_intersection_env
    from src import project_globals
    from src.experiment import scenarios_config as sc
    from src.experiment.experiment_config import Experiment
    from src.model.model_handler import load_models
    from src.training.general_utils import initialize_models

    patch_intersection_env()
    register_intersection_env()
    project_globals.reset_globals()
    cfg = json.load(open(run / "ckpt_ep3" / "config.json"))
    exp = Experiment(RENDER_MODE=None, CARS_AMOUNT=3, HIERARCHY_MODE="single",
                     AGENT_NET_ARCH=cfg["args"]["agent_arch"], EMBEDDING_SIZE=4, STATE_INPUT_SIZE=8)
    exp.ENV_ID = "RELintersection-v0"
    master, agent, _ = initialize_models(exp, sc.make_env_config_exp5())
    assert load_models(agent, master, str(run / "ckpt_ep3" / "trained_model"))
    ema = _weights(run / "ckpt_ep3" / "trained_model_agent.pth")
    assert all(torch.equal(agent.policy.state_dict()[k], ema[k]) for k in ema)


def test_ppo_mode_and_logprob_fix_run(tmp_path):
    a = _train(tmp_path / "ppo", "--n-epochs", "3", "--batch-size", "32", "--target-kl", "0.05",
               "--reward-scale", "0.01", "--lr-schedule", "linear", "--lr-floor", "0.1",
               "--worker-sample", "--master-log-std-init", "-1", "--diag-log")
    assert json.load(open(a / "config.json"))["stability"]["ppo_mode"] is True
    b = _train(tmp_path / "fix", "--fix-worker-logprob")
    assert json.load(open(b / "summary.json"))["episodes"] == 6


def test_legacy_worker_logprob_broadcast():
    """A (T,1) float action into a T-state Categorical broadcasts to T×T (the legacy bug)."""
    from stable_baselines3.common.distributions import CategoricalDistribution
    from src.training.stability import discrete_actions

    d = CategoricalDistribution(2)
    logits = torch.tensor([[0.0, 2.0], [2.0, 0.0], [0.0, 0.0]])
    d.proba_distribution(logits)
    act = torch.tensor([[1.0], [0.0], [0.0]])
    legacy = d.log_prob(act)
    assert legacy.shape == (3, 3)
    correct = torch.log_softmax(logits, -1)[torch.arange(3), act.long().flatten()]

    class _P:  # minimal policy stand-in with a Discrete action space
        from gymnasium import spaces
        action_space = spaces.Discrete(2)

    fixed = d.log_prob(discrete_actions(_P(), act))
    assert torch.allclose(fixed, correct)
    assert not torch.allclose(legacy.reshape(-1)[:3], correct)
