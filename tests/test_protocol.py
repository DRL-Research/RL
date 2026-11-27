"""
Protocol invariants checked by the nightly preflight (runbook §2.1).

  * reward identity: under return_min the per-step team rewards sum to
    min_i G_i exactly (same for softmin / cvar on their aggregates);
  * eval determinism: two evaluations of one checkpoint on the same manifest
    rows give identical per-episode results;
  * collision counting: a crash of ANY controlled car is counted, not just car 0;
  * split manifests: train / eval sets are disjoint and match INDEX.json.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
PY = sys.executable


@pytest.mark.parametrize("mode", ["return_min", "softmin", "cvar"])
def test_differenced_team_reward_sums_to_aggregate(mode) -> None:
    from src.training.team_reward import TeamReward, aggregate_returns

    rng = np.random.default_rng(0)
    for _ in range(50):
        n, T = 3, int(rng.integers(3, 30))
        term_step = rng.integers(1, T + 1, size=n)            # each vehicle terminates once
        tr = TeamReward(mode, n)
        G = np.zeros(n)
        total = 0.0
        for t in range(1, T + 1):
            r = rng.choice([-5.0, 5.0, 50.0, -300.0], size=n)
            active = t <= term_step
            G[active] += r[active]
            total += tr.step(r, active, env_reward=0.0)
        expect = aggregate_returns(G, mode) - aggregate_returns(np.zeros(n), mode)
        assert abs(total - expect) < 1e-9, (mode, total, expect)


def test_return_min_is_worst_vehicle_return() -> None:
    from src.training.team_reward import TeamReward

    tr = TeamReward("return_min", 3)
    # car0 arrives at t=2 (+50), car1 is slow (-5,-5,-5), car2 fast (+5,+5,+50)
    steps = [([5, -5, 5], [1, 1, 1]), ([50, -5, 5], [1, 1, 1]), ([50, -5, 50], [0, 1, 1])]
    total = sum(tr.step(r, a, 0.0) for r, a in steps)
    assert total == min(55, -15, 60) == -15


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    subprocess.run([PY, os.path.join(_REPO, "scripts/training/train_single_master.py"),
                    "--episodes", "3", "--seed", "0", "--out", str(out)],
                   check=True, capture_output=True)
    return out


def test_eval_is_deterministic(tiny_run, tmp_path) -> None:
    digests = []
    for i in range(2):
        out = tmp_path / f"ev{i}"
        subprocess.run([PY, os.path.join(_REPO, "scripts/eval_job.py"), "--run", str(tiny_run),
                        "--manifest", os.path.join(_REPO, "eval_manifests/S/eval_all.csv"),
                        "--out", str(out), "--limit", "12"], check=True, capture_output=True)
        digests.append((out / "DONE").read_text().strip())
        df = pd.read_csv(out / "episodes.csv")
        assert ((df.success + df.collision + df.timeout) == 1).all()
    assert digests[0] == digests[1]


def test_any_controlled_crash_is_counted(tiny_run, tmp_path) -> None:
    out = tmp_path / "ev"
    subprocess.run([PY, os.path.join(_REPO, "scripts/eval_job.py"), "--run", str(tiny_run),
                    "--manifest", os.path.join(_REPO, "eval_manifests/S/eval_all.csv"),
                    "--out", str(out)], check=True, capture_output=True)
    df = pd.read_csv(out / "episodes.csv")
    # An episode that neither succeeded nor ran to the time limit must be a collision.
    early_stop = (df.success == 0) & (df.steps < 50)
    assert (df.loc[early_stop, "collision"] == 1).all()


def test_split_manifests_are_disjoint_and_indexed() -> None:
    root = os.path.join(_REPO, "eval_manifests", "S")
    index = json.load(open(os.path.join(root, "INDEX.json")))
    for name, meta in index["splits"].items():
        if name == "all":
            continue
        train = set(pd.read_csv(os.path.join(root, f"{name}_train.csv")).scenario_id)
        test = set(pd.read_csv(os.path.join(root, f"eval_{name}.csv")).scenario_id)
        assert not train & test, name
        assert len(train) == meta["n_train_configs"] and len(test) == meta["n_test_configs"], name
