"""
Layout SC (conflict-requiring 3-car pool, scenario_set "3_cars_conflict").

  * S is unchanged: registry rows equal the committed S configs.csv, the S
    manifests regenerate bit-for-bit, and always-go trajectories on all 72 S
    configs match the fingerprint recorded before SC was added;
  * SC loads: 4 rotations per template, ids prefixed "SC:", the env plays the
    requested index under scenario_set "3_cars_conflict", manifests match INDEX.json;
  * always-go crashes on SC configs, and the recorded best open-loop plan solves them.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (_REPO, os.path.join(_REPO, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

# sha256 over (scenario_id, steps, crashed, arrived) + every step's vehicle positions
# (rounded 1e-6) for always-go on all 72 S configs, rep-0 seeds; computed on
# commit 4591024 (before layout SC existed).
S_ALWAYS_GO_FINGERPRINT = "405ed83ff4ef983d95cef3dd0c32e0f4063e18de58393aa7e18303f5958c97bd"
SC_POOL_JSON = os.path.join(_REPO, "eval_manifests", "SC", "pool_build.json")


@pytest.fixture(scope="module")
def env():
    warnings.filterwarnings("ignore")
    from src.baseline.common import BaselineEnv
    from src.experiment import scenarios_config as sc
    e = BaselineEnv(sc.make_env_config_exp5())
    yield e
    e.close()


def _play(env, scenario_set, idx, seed, act_fn, on_step=None):
    from src.baseline.common import run_episode
    inner = env.inner
    inner.config["scenario_set"] = scenario_set
    inner.config["force_scenario_index"] = int(idx)
    random.seed(seed)
    np.random.seed(seed)
    r = run_episode(env, act_fn, on_step=on_step)
    assert r[6]["scenario_index"] == idx
    return r


def test_s_registry_unchanged():
    from src.experiment.scenario_registry import list_configs
    got = pd.DataFrame([c.as_row() for c in list_configs("S")])
    want = pd.read_csv(os.path.join(_REPO, "eval_manifests", "S", "configs.csv"))
    pd.testing.assert_frame_equal(got.reset_index(drop=True), want, check_dtype=False)


def test_s_manifests_regenerate_identically(tmp_path):
    import make_splits
    idx = make_splits.make_layout("S", 20261127, 5, str(tmp_path / "S"))
    want = json.load(open(os.path.join(_REPO, "eval_manifests", "S", "INDEX.json")))
    assert idx == want
    for f in os.listdir(tmp_path / "S"):
        assert open(tmp_path / "S" / f, "rb").read() == open(os.path.join(_REPO, "eval_manifests", "S", f), "rb").read(), f


def test_s_always_go_trajectories_unchanged(env):
    from src.experiment.scenario_registry import list_configs
    h = hashlib.sha256()
    for c in list_configs("S"):
        tr = []
        r = _play(env, "3_cars", c.scenario_index, c.env_seed(0), lambda g, cc, a: [1, 1, 1],
                  on_step=lambda inn, s, z, a, i: tr.append(
                      np.round(np.concatenate([v.position for v in inn.road.vehicles]), 6).tobytes()))
        h.update(repr((c.scenario_id, r[2], r[3], r[6]["arrived"])).encode())
        for t in tr:
            h.update(t)
    assert h.hexdigest() == S_ALWAYS_GO_FINGERPRINT


def test_sc_registry_and_manifests():
    from src.experiment.scenario_registry import list_configs, scenario_set_for_layout
    from src.experiment.scenarios import conflict_scenarios_3_cars
    cfgs = list_configs("SC")
    assert len(cfgs) == 4 * len(conflict_scenarios_3_cars) and len(conflict_scenarios_3_cars) >= 12
    assert all(c.scenario_id.startswith("SC:") for c in cfgs)
    assert all(c.n_controlled == 3 and c.n_background == 2 for c in cfgs)
    assert len({c.scenario_id for c in cfgs}) == len(cfgs)
    assert scenario_set_for_layout("SC") == "3_cars_conflict"
    root = os.path.join(_REPO, "eval_manifests", "SC")
    index = json.load(open(os.path.join(root, "INDEX.json")))
    assert index["n_configs"] == len(cfgs)
    pd.testing.assert_frame_equal(pd.DataFrame([c.as_row() for c in cfgs]),
                                  pd.read_csv(os.path.join(root, "configs.csv")), check_dtype=False)
    ev = pd.read_csv(os.path.join(root, "eval_all.csv"))
    assert set(ev.layout) == {"SC"} and len(ev) == index["splits"]["all"]["n_eval_episodes"]
    for name, s in index["splits"].items():
        if name == "all":
            continue
        tr = set(pd.read_csv(os.path.join(root, f"{name}_train.csv")).scenario_id)
        te = set(pd.read_csv(os.path.join(root, f"eval_{name}.csv")).scenario_id)
        assert not tr & te and len(tr) == s["n_train_configs"] and len(te) == s["n_test_configs"]


def test_apply_train_manifest_sets_scenario_set():
    from src.experiment.scenario_registry import apply_train_manifest
    cfg = apply_train_manifest({}, os.path.join(_REPO, "eval_manifests", "SC", "id_train.csv"))
    assert cfg["scenario_set"] == "3_cars_conflict" and cfg["scenario_index_pool"]
    cfg = apply_train_manifest({}, os.path.join(_REPO, "eval_manifests", "S", "id_train.csv"))
    assert cfg["scenario_set"] == "3_cars"


def test_sc_env_plays_template(env):
    """Placement under 3_cars_conflict follows the SC template (rotation applied)."""
    from highwayenv.intersection_class import rotate_scenario_clockwise
    from src.experiment.scenario_registry import list_configs
    from src.experiment.scenarios import conflict_scenarios_3_cars
    for c in list_configs("SC")[:8]:
        _play(env, "3_cars_conflict", c.scenario_index, c.env_seed(0), lambda g, cc, a: [1, 1, 1])
        agents = rotate_scenario_clockwise(conflict_scenarios_3_cars[c.base_idx]["agents"], c.rotation) \
            if c.rotation else conflict_scenarios_3_cars[c.base_idx]["agents"]
        assert env.inner.last_static_placed == 2
        # route destinations of the controlled cars
        dests = [v.route[-1][1] for v in env.inner.controlled_vehicles]
        assert dests == [d for _, d, _ in agents]


def test_sc_always_go_fails_and_oracle_plan_succeeds(env):
    from build_conflict_pool import plan_policy, rotation_record
    from src.experiment.scenario_registry import list_configs
    recs = {r["base_idx"]: r for r in json.load(open(SC_POOL_JSON))["templates"]}
    cfgs = list_configs("SC")
    for c in cfgs[::5]:  # always-go: every 5th config (all rotations / most bases covered)
        r = _play(env, "3_cars_conflict", c.scenario_index, c.env_seed(0), lambda g, cc, a: [1, 1, 1])
        assert r[3], f"always-go did not crash on {c.scenario_id}"
    for c in (cfgs[0], cfgs[13], cfgs[-1]):
        plan = rotation_record(recs[c.base_idx], c.rotation)["best_plan"]
        r = _play(env, "3_cars_conflict", c.scenario_index, c.env_seed(1), plan_policy(tuple(plan)))
        assert not r[3] and r[6]["arrived"] == 3, f"oracle plan failed on {c.scenario_id}"
