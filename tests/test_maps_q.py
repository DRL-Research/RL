"""
MAPS-Q (value-decomposition MAPS) and the uncompressed value baselines.

* the TD loss trains the Master end-to-end (one step changes its weights); with
  --z-override zero the Master receives no gradient
* maps_q / qmix_full / vdn_full train on SC tune_train and evaluate on SC eval_val,
  incl. the zero / random proto-plan arms for maps_q
* qmix / vdn defaults are bit-for-bit those of the pre-MAPS-Q code (10d92fe)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (_REPO, os.path.join(_REPO, "scripts"), os.path.join(_REPO, "scripts", "training")):
    if p not in sys.path:
        sys.path.insert(0, p)

SC_TRAIN = os.path.join(_REPO, "eval_manifests", "SC", "tune_train.csv")
SC_VAL = os.path.join(_REPO, "eval_manifests", "SC", "eval_val.csv")
PRE_CHANGE = "10d92fe"


def _args(**kw):
    import train_baseline
    argv = ["--method", kw.pop("method"), "--out", "/nonexistent", "--seed", "0"]
    for k, v in kw.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    return vars(train_baseline.parse_args(argv))


def _fill(learner, n=200, seed=0):
    rng = np.random.default_rng(seed)
    T = n
    f = lambda *s: rng.uniform(-1, 1, size=(T, *s)).astype(np.float32)
    traj = {"gs": f(25), "ctrl": f(3, 4), "next_gs": f(25), "next_ctrl": f(3, 4),
            "act": rng.integers(0, 2, (T, 3)), "active": np.ones((T, 3), bool),
            "next_active": np.ones((T, 3), bool), "team_r": rng.normal(size=T).astype(np.float32),
            "done": False}
    learner.learning_starts = 10 ** 9      # fill only, step manually
    learner.observe(traj)


@pytest.mark.parametrize("mixer", ["vdn", "qmix"])
def test_master_gets_td_gradient(mixer):
    from src.baseline.common import build_learner
    torch.manual_seed(0)
    L = build_learner("maps_q", _args(method="maps_q", mixer=mixer))
    assert L.master is not None and L.q[0].in_features == 4 + 4
    _fill(L)
    before = [p.detach().clone() for p in L.master.parameters()]
    L._train_step()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in L.master.parameters())
    assert any(not torch.equal(b, p) for b, p in zip(before, L.master.parameters()))
    # target Master is untouched until the target sync
    assert all(torch.equal(b, p) for b, p in zip(before, L.master_t.parameters()))


def test_zero_override_master_no_gradient():
    from src.baseline.common import build_learner
    torch.manual_seed(0)
    L = build_learner("maps_q", _args(method="maps_q", z_override="zero"))
    _fill(L)
    before = [p.detach().clone() for p in L.master.parameters()]
    L._train_step()
    assert all(p.grad is None for p in L.master.parameters())
    assert all(torch.equal(b, p) for b, p in zip(before, L.master.parameters()))
    z = L._z(L.master, torch.ones(5, 25))
    assert torch.equal(z, torch.zeros(5, 4))
    L.z_override = "random"
    z = L._z(L.master, torch.ones(500, 25))
    assert z.min() >= -1 and z.max() <= 1 and z.std() > 0.4


def test_master_lr_param_group():
    from src.baseline.common import build_learner
    L = build_learner("maps_q", _args(method="maps_q", master_lr=1e-3, embedding_size=6))
    assert [g["lr"] for g in L.opt.param_groups] == [5e-4, 1e-3]
    assert L.q[0].in_features == 4 + 6 and L.master.net[-1].out_features == 6


def test_full_obs_variants_dims():
    from src.baseline.common import build_learner
    from src.baseline.qmix import QMixer, VDNMixer
    q = build_learner("qmix_full", _args(method="qmix_full"))
    v = build_learner("vdn_full", _args(method="vdn_full"))
    assert q.q[0].in_features == 29 and isinstance(q.mixer, QMixer) and q.master is None
    assert v.q[0].in_features == 29 and isinstance(v.mixer, VDNMixer)


def _eval_args(run, out, **kw):
    d = dict(run=str(run), manifest=SC_VAL, out=str(out), proto_plan="auto", method="", obs_noise_pos=0.0,
             obs_noise_vel=0.0, z_latency=0, z_loss_p=0.0, master_sampled=False, reps=0, limit=4, force=True)
    d.update(kw)
    return argparse.Namespace(**d)


@pytest.mark.parametrize("method,extra", [("maps_q", []), ("maps_q", ["--mixer", "qmix", "--z-noise", "0.1"]),
                                          ("qmix_full", []), ("vdn_full", [])])
def test_trains_and_evaluates_sc(method, extra, tmp_path):
    import eval_job
    import train_baseline

    run = tmp_path / method
    train_baseline.main(["--method", method, "--out", str(run), "--seed", "0", "--episodes", "30",
                         "--train-manifest", SC_TRAIN, "--log-every", "0"] + extra)
    for f in ("config.json", "episode_metrics.csv", "summary.json", "model.pt", "DONE"):
        assert (run / f).exists(), f
    cfg = json.loads((run / "config.json").read_text())
    assert cfg["method"] == method
    s = eval_job.run(_eval_args(run, run / "eval"))
    ep = pd.read_csv(run / "eval" / "episodes.csv")
    assert len(ep) == 4 and (ep.method == method).all() and (ep.arm == "trained").all()
    assert eval_job.run(_eval_args(run, run / "eval2"))["episodes_sha256"] == s["episodes_sha256"]
    if method == "maps_q":
        assert cfg["args"]["z_override"] == "none" and cfg["args"]["master_lr"] == cfg["args"]["lr"]
        assert (ep.z_mean_abs > 0).all()
        for pp in ("zero", "random"):
            eval_job.run(_eval_args(run, run / f"eval_{pp}", proto_plan=pp))
            e = pd.read_csv(run / f"eval_{pp}" / "episodes.csv")
            assert (e.arm == pp).all()
            assert (e.z_mean_abs == 0).all() if pp == "zero" else (e.z_mean_abs > 0.3).all()
    else:
        assert ep.z_mean_abs.isna().all()
        with pytest.raises(SystemExit):
            eval_job.run(_eval_args(run, run / "eval_zero", proto_plan="zero"))


def test_zero_override_run_eval_auto_uses_training_override(tmp_path):
    import eval_job
    import train_baseline

    run = tmp_path / "mq0"
    train_baseline.main(["--method", "maps_q", "--out", str(run), "--seed", "0", "--episodes", "3",
                         "--learning-starts", "1", "--train-manifest", SC_TRAIN, "--log-every", "0",
                         "--z-override", "zero"])
    assert json.loads((run / "config.json").read_text())["args"]["z_override"] == "zero"
    for pp in ("auto", "trained"):
        eval_job.run(_eval_args(run, run / f"e_{pp}", proto_plan=pp, limit=2))
        e = pd.read_csv(run / f"e_{pp}" / "episodes.csv")
        assert (e.arm == "zero").all() and (e.z_mean_abs == 0).all()


def test_run_job_keeps_z_arms_for_maps_q():
    import run_job
    assert run_job._has_z_channel(["--method", "maps_q", "--mixer", "vdn"])
    assert run_job._has_z_channel(["--method=maps_q"])
    assert not run_job._has_z_channel(["--method", "vdn"])
    assert not run_job._has_z_channel([])


def _git_ok() -> bool:
    try:
        subprocess.check_output(["git", "-C", _REPO, "cat-file", "-e", PRE_CHANGE + "^{commit}"],
                                stderr=subprocess.DEVNULL)
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _git_ok(), reason=f"pre-change commit {PRE_CHANGE} not available")
@pytest.mark.parametrize("method", ["qmix", "vdn"])
def test_defaults_unchanged_vs_pre_change(method, tmp_path):
    """Short qmix / vdn run: episode metrics and weights identical to the pre-MAPS-Q code."""
    ref = tmp_path / "ref"
    ref.mkdir()
    archive = subprocess.run(["git", "-C", _REPO, "archive", PRE_CHANGE, "src", "scripts", "highwayenv",
                              "eval_manifests"], check=True, capture_output=True).stdout
    subprocess.run(["tar", "-x", "-C", str(ref)], input=archive, check=True)
    common = ["--method", method, "--seed", "3", "--episodes", "25", "--learning-starts", "5",
              "--train-manifest", SC_TRAIN, "--log-every", "0"]
    outs = {}
    for name, root in (("ref", ref), ("new", _REPO)):
        out = tmp_path / f"run_{name}"
        subprocess.run([sys.executable, os.path.join(root, "scripts", "training", "train_baseline.py"),
                        "--out", str(out)] + common, check=True, capture_output=True, cwd=str(root))
        outs[name] = out
    assert (outs["ref"] / "episode_metrics.csv").read_text() == (outs["new"] / "episode_metrics.csv").read_text()
    a = torch.load(outs["ref"] / "model.pt", weights_only=True)
    b = torch.load(outs["new"] / "model.pt", weights_only=True)
    assert a.keys() == b.keys()
    for k in a:
        assert a[k].keys() == b[k].keys() and all(torch.equal(a[k][j], b[k][j]) for j in a[k])
