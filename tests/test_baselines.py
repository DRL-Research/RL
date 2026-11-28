"""
Baselines under the common protocol (src/baseline/, scripts/training/train_baseline.py).

* every learned method trains a few episodes and its run dir is evaluable by eval_job.py
* the IDM rule evaluates without training (eval_job --method idm, and via run_job)
* the baseline episode loop's team reward sums to min_i G_i (return_min) and the
  transition bookkeeping matches the env (active masks, termination flags)
* eval_job's --proto-plan auto resolves to the training channel
* MAPS eval output is unchanged by the refactor (exact episodes_sha256 of a frozen run)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

import numpy as np
import pandas as pd
import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (_REPO, os.path.join(_REPO, "scripts"), os.path.join(_REPO, "scripts", "training")):
    if p not in sys.path:
        sys.path.insert(0, p)

MANIFEST = os.path.join(_REPO, "eval_manifests", "S", "eval_all.csv")
LEARNED = ("central_ppo", "mappo", "ippo", "uncompressed", "qmix", "vdn")


def _eval_args(run, out, **kw):
    d = dict(run=str(run), manifest=MANIFEST, out=str(out), proto_plan="auto", method="", obs_noise_pos=0.0,
             obs_noise_vel=0.0, z_latency=0, z_loss_p=0.0, master_sampled=False, reps=0, limit=3, force=True)
    d.update(kw)
    return argparse.Namespace(**d)


@pytest.mark.parametrize("method", LEARNED)
def test_method_trains_and_evaluates(method, tmp_path):
    import eval_job
    import train_baseline

    run = tmp_path / method
    train_baseline.main(["--method", method, "--out", str(run), "--seed", "0", "--episodes", "4",
                         "--batch-episodes", "2", "--learning-starts", "1", "--log-every", "0"])
    for f in ("config.json", "episode_metrics.csv", "summary.json", "model.pt", "DONE"):
        assert (run / f).exists(), f
    cfg = json.loads((run / "config.json").read_text())
    assert cfg["method"] == method and cfg["args"]["team_reward"] == "return_min"
    em = pd.read_csv(run / "episode_metrics.csv")
    assert len(em) == 4 and {"episode", "reward", "arrival_pct", "collision", "scenario_index", "steps",
                             "truncated", "arrived"} <= set(em.columns)
    s = eval_job.run(_eval_args(run, run / "eval"))
    ep = pd.read_csv(run / "eval" / "episodes.csv")
    assert len(ep) == 3 and (ep.method == method).all()
    assert (ep.success + ep.collision + ep.timeout == 1).all()
    assert (run / "eval" / "DONE").read_text().strip() == s["episodes_sha256"]
    # greedy policy + paired seeds -> deterministic
    s2 = eval_job.run(_eval_args(run, run / "eval2"))
    assert s2["episodes_sha256"] == s["episodes_sha256"]


def test_idm_eval_only(tmp_path):
    import eval_job

    s = eval_job.run(_eval_args(tmp_path / "idm", tmp_path / "idm" / "eval", method="idm", limit=5))
    assert s["n_episodes"] == 5
    assert json.loads((tmp_path / "idm" / "config.json").read_text())["method"] == "idm"


def test_run_job_idm_path(tmp_path):
    import run_job

    out = tmp_path / "job"
    assert run_job.main(["--out", str(out), "--seed", "0", "--eval", "id", "--eval-arms", "trained,zero",
                         "--", "--method", "idm"]) == 0
    job = json.loads((out / "job.json").read_text())
    assert job["trainer"] == "baseline" and job["evals"] == [["id", "trained"]]
    assert (out / "JOB_DONE").exists() and (out / "eval_id_trained" / "DONE").exists()
    assert run_job.main(["--out", str(out), "--seed", "0", "--eval", "id", "--eval-arms", "trained,zero",
                         "--", "--method", "idm"]) == 0          # idempotent skip


def test_episode_loop_bookkeeping():
    from src.baseline.common import BaselineEnv, env_config_from_args, run_episode

    env = BaselineEnv(env_config_from_args({}))
    rng = np.random.default_rng(0)
    for idx in (0, 17, 45):
        random.seed(idx)
        env.inner.config["force_scenario_index"] = idx
        G = np.zeros(3)
        R, acts, steps, crashed, arr, tr, info = run_episode(env, lambda g, c, a: rng.integers(0, 2, 3).tolist())
        assert info["scenario_index"] == idx and len(tr["team_r"]) == steps
        for t in range(steps):
            G[tr["active"][t]] += np.asarray(tr["per_vehicle"][t])[tr["active"][t]]
        assert np.isclose(tr["team_r"].sum(), G.min(), atol=1e-4)       # return_min telescopes to min_i G_i
        assert tr["done"] != tr["truncated"] or (not tr["done"] and not tr["truncated"])
        assert tr["done"] == (crashed or info["arrived"] == 3)
        assert tr["truncated"] == (steps == 50 and not tr["done"])
        assert np.all(tr["next_active"][:-1] == tr["active"][1:])
        assert tr["gs"].shape == (steps, 25) and tr["ctrl"].shape == (steps, 3, 4)
    env.close()


def test_proto_plan_auto_resolution():
    import eval_job

    assert eval_job.resolve_proto_plan("auto", {"args": {"proto_plan": "zero"}}) == "zero"
    assert eval_job.resolve_proto_plan("auto", {"args": {"proto_plan": "random"}}) == "random"
    assert eval_job.resolve_proto_plan("auto", {"args": {}}) == "trained"
    assert eval_job.resolve_proto_plan("trained", {"args": {"proto_plan": "zero"}}) == "trained"


REF_RUN = "/Users/gil/PycharmProjects/RL-night/results/C_objective/return_min__team/seed_0"


@pytest.mark.skipif(not os.path.exists(os.path.join(REF_RUN, "eval_all_trained", "DONE")),
                    reason="frozen MAPS reference run not available")
def test_maps_eval_hash_unchanged(tmp_path, monkeypatch):
    import eval_job

    ref = pd.read_csv(os.path.join(REF_RUN, "eval_all_trained", "episodes.csv"))
    # The hash includes eval_git_sha; pin it to the commit the reference was evaluated at.
    monkeypatch.setattr(eval_job.subprocess, "check_output", lambda *a, **k: ref.eval_git_sha.iloc[0] + "\n")
    s = eval_job.run(_eval_args(REF_RUN, tmp_path / "maps", limit=0))
    want = open(os.path.join(REF_RUN, "eval_all_trained", "DONE")).read().strip()
    assert s["episodes_sha256"] == want
