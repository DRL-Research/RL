"""Discrete ('coarse') arrival_jitter mode: each affected car gets one of a few shifts."""
from __future__ import annotations

import random

import numpy as np

from src.baseline.common import BaselineEnv, env_config_for_layout


def _env(values, cars):
    cfg = env_config_for_layout("SC")
    cfg["arrival_jitter"] = {"values": values, "cars": cars}
    env = BaselineEnv(cfg)
    env.inner.config["scenario_set"] = "3_cars_conflict"
    return env


def _reset(env, idx, code=None, jseed=None, seed=0):
    c = env.inner.config
    c["force_scenario_index"] = idx
    c["jitter_code"] = code
    c["jitter_seed"] = jseed
    random.seed(seed); np.random.seed(seed)
    env.highway_env.reset()
    return env.inner


def test_code_enumerates_every_combination_in_mixed_radix():
    env = _env([-40.0, 30.0], "all")
    seen = set()
    for code in range(32):
        j = _reset(env, 0, code).last_jitter
        nominal = [(-40.0, 30.0)[(code >> i) & 1] for i in range(5)]
        # applied shift is the nominal one, or shortened toward 0 (10 m spawn rule), same sign
        for a, n in zip(j, nominal):
            assert abs(a) <= abs(n) and (a == 0 or np.sign(a) == np.sign(n))
        seen.add(tuple(np.sign(j)))
    assert len(seen) > 16                      # combinations are really distinct


def test_bg_only_leaves_controlled_cars_in_place():
    env = _env([-40.0, 0.0, 30.0], "bg")
    base = _env([0.0], "all")
    for code in range(9):
        inner = _reset(env, 4, code)
        assert inner.last_jitter[:3] == [0.0, 0.0, 0.0]
        ref = _reset(base, 4, 0)
        np.testing.assert_allclose([v.position for v in inner.controlled_vehicles],
                                   [v.position for v in ref.controlled_vehicles])


def test_seeded_and_random_draws_use_only_the_values():
    env = _env([-40.0, 30.0], "all")
    a = _reset(env, 0, jseed=123).last_jitter
    b = _reset(env, 0, jseed=123).last_jitter
    assert a == b
    for s in range(5):
        j = _reset(env, 0, seed=s).last_jitter
        assert len(j) == 5 and all(-40.0 <= x <= 30.0 for x in j)
