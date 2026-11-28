"""
v2 training flags of train_single_master.py (src/training/stability.py):
--separate-clip, --master-std-schedule START:END, --diff-z [--diff-z-master-pg 0|1].

* every new flag at its default reproduces the run without it bit-for-bit (legacy and PPO path);
* --separate-clip logs separate policy / value gradient norms;
* --master-std-schedule pins the Master std to the linear schedule (START → END);
* --diff-z: the Worker loss moves the Master's mean network (and only with --diff-z);
* 30-episode SC smoke runs of tonight's flag combinations (and --proto-plan zero + --diff-z).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile

import numpy as np
import pytest
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
_SCRIPT = os.path.join(_REPO, "scripts", "training", "train_single_master.py")
_BASE = ["--seed", "1", "--agent-lr", "1e-3", "--ent-coef", "0.05", "--gamma", "0.99",
         "--gae-lambda", "0.95", "--master-reward", "return_min", "--worker-reward", "team"]
_PPO = ["--n-epochs", "4", "--batch-size", "64", "--target-kl", "0.02", "--reward-scale", "0.01"]
_SC = ["--train-manifest", "eval_manifests/SC/tune_train.csv"]
_V2_DEFAULTS = ["--master-std-schedule", "", "--diff-z-master-pg", "1"]


def _cmd(out, episodes, *extra):
    return [sys.executable, _SCRIPT, *_BASE, "--episodes", str(episodes), "--out", str(out), *extra]


def _env():
    return dict(os.environ, OMP_NUM_THREADS="1")


def _train(out, episodes, *extra):
    r = subprocess.run(_cmd(out, episodes, *extra), cwd=_REPO, env=_env(), capture_output=True, text=True)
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


def _diag(run):
    return list(csv.DictReader(open(run / "ppo_diag.csv")))


def _assert_identical(a, b):
    assert json.load(open(a / "summary.json")) == json.load(open(b / "summary.json"))
    assert _md5(a / "episode_metrics.csv") == _md5(b / "episode_metrics.csv")
    for m in ("agent", "master"):
        assert _same_weights(a / f"trained_model_{m}.pth", b / f"trained_model_{m}.pth")


# ── (1) defaults unchanged ────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", ["legacy", "ppo"])
def test_v2_defaults_reproduce(tmp_path, mode):
    extra = _PPO if mode == "ppo" else []
    a = _train(tmp_path / "a", 6, *extra)
    b = _train(tmp_path / "b", 6, *extra, *_V2_DEFAULTS)
    _assert_identical(a, b)
    stab = json.load(open(b / "config.json"))["stability"]
    assert stab["separate_clip"] is False and stab["diff_z"] is False
    assert stab["master_std_schedule"] is None and stab["diff_z_master_pg"] is True


# ── (2) separate clip ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("mode", ["legacy", "ppo"])
def test_separate_clip_logs_two_norms(tmp_path, mode):
    extra = _PPO if mode == "ppo" else []
    run = _train(tmp_path / "r", 6, *extra, "--separate-clip", "--diag-log")
    rows = _diag(run)
    assert {r["who"].rstrip("012") for r in rows} == {"agent", "master"}
    for r in rows:
        assert float(r["grad_norm_pi"]) > 0 and float(r["grad_norm_vf"]) > 0
    assert json.load(open(run / "config.json"))["stability"]["separate_clip"] is True


def test_separate_backward_clips_each_part():
    from src.training.stability import separate_backward

    w = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    v = torch.nn.Parameter(torch.tensor([3.0]))
    loss_pi = (w * torch.tensor([3.0, 4.0])).sum()          # ∇w = (3, 4), ‖·‖ = 5
    loss_vf = (v * 100.0).sum() + (w * torch.tensor([0.0, 0.1])).sum()  # ∇v = 100, ∇w = (0, .1)
    (n_tot, n_pi, n_vf), = separate_backward(loss_pi, loss_vf, [[w, v]], max_norm=1.0)
    assert n_pi == pytest.approx(5.0)
    assert n_vf == pytest.approx((100 ** 2 + 0.1 ** 2) ** 0.5)
    c_vf = 1.0 / (n_vf + 1e-6)
    assert torch.allclose(w.grad, torch.tensor([3.0, 4.0]) / (5.0 + 1e-6) + torch.tensor([0.0, 0.1]) * c_vf)
    assert torch.allclose(v.grad, torch.tensor([100.0]) * c_vf)


# ── (3) master std schedule ───────────────────────────────────────────────────

def test_master_std_schedule(tmp_path):
    run = _train(tmp_path / "r", 9, *_PPO, "--master-std-schedule", "1.0:0.05", "--diag-log")
    stds = [float(r["master_std"]) for r in _diag(run) if r["who"] == "master"]
    assert stds == pytest.approx([1.0, 0.525, 0.05], abs=1e-5)
    log_std = _weights(run / "trained_model_master.pth")["log_std"]
    assert torch.allclose(log_std.exp(), torch.full_like(log_std, 0.05), atol=1e-6)
    assert json.load(open(run / "config.json"))["stability"]["master_std_schedule"] == [1.0, 0.05]


def test_std_schedule_excludes_log_init(tmp_path):
    r = subprocess.run(_cmd(tmp_path / "r", 3, "--master-std-schedule", "1:0.1",
                            "--master-log-std-init", "-1"),
                       cwd=_REPO, env=_env(), capture_output=True, text=True)
    assert r.returncode != 0


# ── (4) diff-z gradient flow ──────────────────────────────────────────────────

def _models_and_buffers(seed=0):
    from gymnasium import spaces
    from stable_baselines3.common.buffers import RolloutBuffer

    from highwayenv.utils import patch_intersection_env, register_intersection_env
    from src import project_globals
    from src.experiment import scenarios_config as sc
    from src.experiment.experiment_config import Experiment
    from src.training.general_utils import initialize_models

    patch_intersection_env()
    register_intersection_env()
    project_globals.reset_globals()
    torch.manual_seed(seed)
    np.random.seed(seed)
    exp = Experiment(RENDER_MODE=None, CARS_AMOUNT=3, HIERARCHY_MODE="single", AGENT_NET_ARCH="wide",
                     EMBEDDING_SIZE=4, STATE_INPUT_SIZE=8, MASTER_LR=1e-3)
    exp.ENV_ID = "RELintersection-v0"
    master, agent, _ = initialize_models(exp, sc.make_env_config_exp5())
    project_globals.rollout_buffers.clear()
    for _ in range(3):
        project_globals.rollout_buffers.append(RolloutBuffer(
            buffer_size=64, observation_space=spaces.Box(-np.inf, np.inf, shape=(8,)),
            action_space=spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32),
            gamma=0.99, gae_lambda=0.95, n_envs=1))
    return master, agent, project_globals.rollout_buffers


def _fill(master, agent, bufs, n=20):
    from src.training.training_loop_utils import diffz_store
    from src.training.general_utils import get_agent_values_from_observation

    rng = np.random.default_rng(0)
    for t in range(n):
        s = rng.uniform(-1, 1, size=master.observation_dim).astype(np.float32)
        z, _, _, s_used, eps, sig = master.get_proto_action_reparam(s)
        for i, buf in enumerate(bufs):
            o = np.concatenate([rng.uniform(-1, 1, 4).astype(np.float32), z])
            a = np.array([int(rng.integers(0, 2))], dtype=np.int64)
            v, lp = get_agent_values_from_observation(o, a, agent)
            buf.add(o, np.array([float(a[0])], dtype=np.float32), float(rng.normal()), t == 0, v, lp)
            diffz_store(buf).append((s_used, eps, sig))


def _master_split(master):
    pol = master.model.policy
    actor = {k: v.detach().clone() for k, v in pol.named_parameters()
             if k.startswith(("features_extractor", "pi_features", "mlp_extractor.policy_net", "action_net"))}
    critic = {k: v.detach().clone() for k, v in pol.named_parameters()
              if k.startswith(("mlp_extractor.value_net", "value_net"))}
    return actor, critic


@pytest.mark.parametrize("diff_z,separate", [(True, False), (True, True), (False, False)])
def test_diff_z_moves_master_mean_net(diff_z, separate):
    from src.training.stability import StabilityConfig
    from src.training.training_loop_utils import _diffz_context, _flat_partial, _train_agents_ppo_pooled

    master, agent, bufs = _models_and_buffers()
    master.unfreeze()
    _fill(master, agent, bufs)
    stab = StabilityConfig(n_epochs=2, batch_size=32, max_grad_norm=0.5, diff_z=diff_z,
                           separate_clip=separate)
    # recomputed z (before any update) equals the rollout z stored in the Worker obs
    ctx = _diffz_context(master, bufs, 60, stab, 8)
    obs = torch.cat([_flat_partial(b)[0] for b in bufs])
    assert torch.allclose(ctx.obs(torch.arange(60), obs), obs, atol=1e-6)

    actor0, critic0 = _master_split(master)
    agent0 = {k: v.detach().clone() for k, v in agent.policy.named_parameters()}
    last = [np.zeros(8, dtype=np.float32)] * 3
    _train_agents_ppo_pooled(agent, last, np.array([1.0], dtype=np.float32), 0.05, 1.0, stab, None,
                             master_model=master)
    actor1, critic1 = _master_split(master)
    moved = [k for k in actor0 if not torch.equal(actor0[k], actor1[k])]
    assert all(torch.equal(critic0[k], critic1[k]) for k in critic0)   # value head untouched
    assert torch.equal(master.model.policy.log_std, master.model.policy.log_std.detach())
    if diff_z:
        assert any(k.startswith("action_net") for k in moved)
        assert any(k.startswith("features_extractor") for k in moved)
    else:
        assert moved == []
    assert any(not torch.equal(agent0[k], v) for k, v in agent.policy.named_parameters())
    assert all(len(getattr(b, "_diffz", [])) == 0 for b in bufs)      # side store cleared


# ── (5) 30-episode SC smoke runs of tonight's combinations ────────────────────

_COMBOS = {
    "sc_logstd": ["--separate-clip", "--master-log-std-init", "-1.6"],
    "sc_sched": ["--separate-clip", "--master-std-schedule", "1.0:0.05"],
    "sc_logstd_dz": ["--separate-clip", "--master-log-std-init", "-1.6", "--diff-z"],
    "sc_sched_dz": ["--separate-clip", "--master-std-schedule", "1.0:0.05", "--diff-z"],
    "zero_dz": ["--proto-plan", "zero", "--diff-z"],
}


@pytest.fixture(scope="module")
def smoke_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("smoke")
    procs = {k: subprocess.Popen(_cmd(root / k, 30, *_PPO, *_SC, "--diag-log", *v), cwd=_REPO, env=_env(),
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
             for k, v in _COMBOS.items()}
    logs = {k: p.communicate()[0] for k, p in procs.items()}
    for k, p in procs.items():
        assert p.returncode == 0, f"{k}:\n{logs[k][-3000:]}"
    return root, logs


@pytest.mark.parametrize("name", list(_COMBOS))
def test_smoke_combo(smoke_runs, name):
    root, logs = smoke_runs
    run = root / name
    assert json.load(open(run / "summary.json"))["episodes"] == 30
    assert (run / "DONE").exists()
    cfg = json.load(open(run / "config.json"))
    rows = _diag(run)
    dz = [r["grad_norm_master_dz"] for r in rows if r["who"] == "agent"]
    if name == "zero_dz":
        assert cfg["stability"]["diff_z"] is False and cfg["warnings"]
        assert "[warn] --diff-z ignored" in logs[name]
        assert all(x == "" for x in dz)
    elif name.endswith("_dz"):
        assert cfg["stability"]["diff_z"] is True
        assert all(float(x) > 0 for x in dz)
    if "sched" in name:
        stds = [float(r["master_std"]) for r in rows if r["who"] == "master"]
        assert stds[0] == pytest.approx(1.0) and stds[-1] == pytest.approx(0.05, abs=1e-5)
