"""Hidden-traffic layouts (SCH / SC4H): per-episode hidden background value h."""
from __future__ import annotations

import random

import numpy as np
import pandas as pd
import pytest

from src.baseline.common import BaselineEnv, env_config_for_layout
from src.experiment.scenario_registry import HIDDEN_BG, list_configs


def _env(layout):
    return BaselineEnv(env_config_for_layout(layout))


def _bg(inner):
    ctrl = inner.controlled_vehicles
    return [v for v in inner.road.vehicles if v not in ctrl]


def _reset(env, idx, seed):
    inner = env.inner
    inner.config["force_scenario_index"] = idx
    random.seed(seed)
    np.random.seed(seed)
    env.highway_env.reset()
    return inner


def test_sc_has_no_hidden_context():
    cfg = env_config_for_layout("SC")
    assert "hidden_bg" not in cfg
    inner = _reset(_env("SC"), 0, 1)
    assert inner.last_hidden is None


def test_sch_same_configs_as_sc():
    a = [(c.scenario_index, c.turns, c.offsets) for c in list_configs("SC")]
    b = [(c.scenario_index, c.turns, c.offsets) for c in list_configs("SCH")]
    assert a == b
    for split in ("id_train", "eval_id", "eval_val", "tune_train"):
        sa = pd.read_csv(f"eval_manifests/SC/{split}.csv").scenario_index.tolist()
        sb = pd.read_csv(f"eval_manifests/SCH/{split}.csv").scenario_index.tolist()
        assert sa == sb


def test_hidden_value_frozen_by_seed_and_applied():
    env = _env("SCH")
    spec = HIDDEN_BG["SCH"]
    seen = set()
    for seed in range(12):
        h1 = _reset(env, 3, seed).last_hidden
        bg = _bg(env.inner)
        h2 = _reset(env, 3, seed).last_hidden
        assert h1 == h2 and h1 in spec["values"]
        seen.add(h1)
        assert len(bg) == 2
        if spec["kind"] == "speed":
            assert all(abs(v.speed - h1) < 1e-6 for v in bg)
        ctrl = env.inner.controlled_vehicles
        assert min(np.linalg.norm(b.position - c.position) for b in bg for c in ctrl) >= 10 - 1e-6
    assert seen == set(spec["values"])


def test_controlled_start_state_independent_of_h():
    env = _env("SCH")
    states = {}
    for seed in range(12):
        inner = _reset(env, 5, seed)
        _, ctrl, _ = env.views()
        states.setdefault(inner.last_hidden, []).append(np.asarray(ctrl).copy())
    ref = next(iter(states.values()))[0]
    for v in states.values():
        for c in v:
            assert np.allclose(c, ref)


@pytest.mark.parametrize("layout", ["SCH"])
def test_global_state_reveals_h(layout):
    env = _env(layout)
    gs_by_h = {}
    for seed in range(12):
        inner = _reset(env, 5, seed)
        gs, _, _ = env.views()
        gs_by_h.setdefault(inner.last_hidden, np.asarray(gs).copy())
    vals = list(gs_by_h.values())
    assert len(vals) >= 2 and not np.allclose(vals[0], vals[1])


def test_eval_index_fixes_h():
    env = _env("SCH")
    vals = HIDDEN_BG["SCH"]["values"]
    for i in range(5):
        env.inner.config["hidden_bg_index"] = i
        assert _reset(env, 2, 1000 + i).last_hidden == vals[i % len(vals)]
    env.inner.config["hidden_bg_index"] = None
