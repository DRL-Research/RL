"""Hidden-intention layouts (E6: SCI / SCIS / SCHI): route-following background cars whose turn is
drawn per episode, the Master-slot intention code (--intent) and the widened observation clip."""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys

import numpy as np
import pytest

from src.baseline.common import BaselineEnv, env_config_for_layout
from src.experiment import scenario_registry as reg
from src.experiment.scenario_registry import BG_ROUTES, TURN_CODE, list_configs, scenario_set_for_layout
from src.training.episode_utils import INTENT_CODE

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE_OF_LETTER = {TURN_CODE[t]: INTENT_CODE[t] for t in INTENT_CODE}


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _env(layout, **a):
    cfg = env_config_for_layout(layout, a or None)
    env = BaselineEnv(cfg)
    env.inner.config["scenario_set"] = scenario_set_for_layout(layout)
    return env


def _reset(env, idx, seed=0, route_seed=None):
    inner = env.inner
    inner.config["force_scenario_index"] = idx
    inner.config["route_seed"] = route_seed
    random.seed(seed)
    np.random.seed(seed)
    env.highway_env.reset()
    return inner


def _bg(inner):
    ctrl = inner.controlled_vehicles
    return [v for v in inner.road.vehicles if v not in ctrl]


def _snapshot(inner):
    return np.array([[*v.position, v.heading, v.speed] for v in inner.road.vehicles])


def _rollout(env, idx, plan, seed=0, route_seed=None):
    """Reset, then play the open-loop plan; returns per-step [x, y, heading, speed] of every car,
    rewards and done flags."""
    inner = _reset(env, idx, seed, route_seed)
    traj, rews = [_snapshot(inner)], []
    for t in range(60):
        _, r, done, trunc, _ = env.highway_env.step(plan(t))
        traj.append(_snapshot(inner))
        rews.append((float(r), bool(done), bool(trunc)))
        if done or trunc:
            break
    return traj, rews


def _delay_plan(delays):
    return lambda t: tuple(int(t >= d) for d in delays)


PLANS = [(0, 0, 0), (100, 100, 100), (0, 5, 10), (8, 0, 3), (15, 15, 0)]


# 1 ───────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("route_seed", [7, None])
def test_straight_only_sci_reproduces_sc(monkeypatch, route_seed):
    monkeypatch.setitem(BG_ROUTES, "SCI", {"turns": ["straight"]})
    sc, sci = _env("SC"), _env("SCI")
    assert sci.inner.config["bg_routes"] == {"turns": ["straight"]}
    for idx in (0, 5, 13, 40, 71):
        for delays in PLANS:
            ta, ra = _rollout(sc, idx, _delay_plan(delays), seed=3)
            tb, rb = _rollout(sci, idx, _delay_plan(delays), seed=3, route_seed=route_seed)
            assert set(sci.inner.last_routes) <= {"S"}
            assert ra == rb, (idx, delays)
            assert len(ta) == len(tb)
            for a, b in zip(ta, tb):
                assert a.shape == b.shape and np.allclose(a, b, atol=1e-9, rtol=0), (idx, delays)


# 2 ───────────────────────────────────────────────────────────────────────────

def test_route_seed_reproduces_and_varies():
    env = _env("SCI")
    plan = _delay_plan((0, 5, 10))
    ta, ra = _rollout(env, 13, plan, seed=0, route_seed=42)
    routes = env.inner.last_routes
    tb, rb = _rollout(env, 13, plan, seed=999, route_seed=42)   # global seed irrelevant
    assert env.inner.last_routes == routes and ra == rb
    assert all(np.array_equal(a, b) for a, b in zip(ta, tb)) and len(ta) == len(tb)
    seen = {_reset(env, 13, 0, rs).last_routes for rs in range(20)}
    assert len(seen) > 1
    # training path: global `random`, reproducible under random.seed
    assert _reset(env, 13, 5).last_routes == _reset(env, 13, 5).last_routes


@pytest.mark.parametrize("layout", ["SCI", "SCIS", "SCHI"])
def test_turns_drawn_from_layout_set(layout):
    env = _env(layout)
    allowed = {t[0].upper() for t in BG_ROUTES[layout]["turns"]}
    drawn = set()
    for idx in (0, 13, 40):
        for rs in range(20):
            inner = _reset(env, idx, rs, rs)
            r = inner.last_routes
            assert r and set(r) <= allowed
            assert [v.intent_turn[0].upper() for v in _bg(inner)] == list(r)
            drawn |= set(r)
    assert drawn == allowed
    if layout == "SCIS":
        assert "L" not in drawn


# 3 ───────────────────────────────────────────────────────────────────────────

def test_background_turns_heading_and_constant_speed():
    """idx 52, route_seed 2: background car 0 turns right, car 1 left, both clear the junction
    under always-yield without crashing."""
    env = _env("SCI")
    inner = _reset(env, 52, 0, 2)
    bg = _bg(inner)
    assert [v.intent_turn for v in bg] == ["right", "left"]
    h0 = [v.heading for v in bg]
    s0 = [v.speed for v in bg]
    lanes = [[v.lane_index[0]] for v in bg]
    done = trunc = False
    while not (done or trunc):
        _, _, done, trunc, _ = env.highway_env.step((0, 0, 0))
        for k, v in enumerate(bg):
            if not v.crashed:
                assert abs(v.speed - s0[k]) < 1e-9
            if lanes[k][-1] != v.lane_index[0]:
                lanes[k].append(v.lane_index[0])
    sign = {"right": -1.0, "left": 1.0}
    for k, v in enumerate(bg):
        assert not v.crashed
        assert any(l.startswith("il") for l in lanes[k])
        assert abs(_wrap(v.heading - h0[k]) - sign[v.intent_turn] * np.pi / 2) < 0.05


# 4 ───────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("layout", ["SCI", "SCIS"])
def test_intention_codes_in_global_state(layout):
    env = _env(layout, intent=True)
    assert env.inner.config["intent_obs"] is True
    cfgs = {c.scenario_index: c for c in list_configs(layout)}
    for idx in (0, 13, 40, 71):
        for rs in range(3):
            inner = _reset(env, idx, 0, rs)
            gs = np.asarray(env.views()[0]).reshape(-1, 5)
            present = np.any(gs[:, :4] != 0, axis=1)
            ids = gs[:, 4]
            assert np.all(ids[~present] == 0)
            assert all(any(abs(i - c) < 1e-6 for c in (1 / 3, 2 / 3, 1.0)) for i in ids[present])
            n = len(inner.controlled_vehicles)
            want = [CODE_OF_LETTER[ch] for ch in cfgs[idx].turns]
            assert np.allclose(ids[:n], want, atol=1e-6)
            # background slots (sorted by distance) carry the drawn turns
            bg = sorted(_bg(inner), key=lambda v: float(np.linalg.norm(v.position)))
            bg_codes = [INTENT_CODE[v.intent_turn] for v in bg]
            got = ids[n:n + len(bg)]
            assert np.allclose(got[present[n:n + len(bg)]],
                               np.asarray(bg_codes)[present[n:n + len(bg)]], atol=1e-6)


@pytest.mark.parametrize("layout", ["SCI", "SC"])
def test_no_intent_ids_zero(layout):
    env = _env(layout)
    assert "intent_obs" not in env.inner.config or not env.inner.config["intent_obs"]
    for idx in (0, 13, 40):
        _reset(env, idx, 0, 1)
        gs = np.asarray(env.views()[0]).reshape(-1, 5)
        assert np.all(gs[:, 4] == 0)


# 5 ───────────────────────────────────────────────────────────────────────────

def _py(code: str, **env_vars) -> str:
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("MAPS_N_") and k not in ("MAPS_POS_RANGE", "MAPS_VEL_RANGE")}
    env.update(env_vars)
    return subprocess.check_output([sys.executable, "-c", code], cwd=_REPO, env=env, text=True,
                                   stderr=subprocess.STDOUT)


CLIP = r"""
import json, random, numpy as np
from src.baseline.common import BaselineEnv, env_config_for_layout, check_layout_n_ctrl, POS_SCALE_M
check_layout_n_ctrl("SCI")
env = BaselineEnv(env_config_for_layout("SCI"))
inner = env.inner
far = []
for idx in range(72):
    inner.config["force_scenario_index"] = idx
    inner.config["route_seed"] = 0
    random.seed(0); np.random.seed(0)
    env.highway_env.reset()
    gs = np.asarray(env.views()[0]).reshape(-1, 5)
    for v in inner.road.vehicles:
        d = float(np.abs(v.position).max())
        if d > 100:
            k = int(np.argmin(np.abs(gs[:, :2] - v.position / 150.0).max(axis=1)))
            far.append([d, float(np.abs(gs[k, :2] - v.position / 150.0).max()), float(np.abs(gs[k, :2]).max())])
print(json.dumps({"fr": inner.config["observation"]["features_range"], "scale": POS_SCALE_M, "far": far}))
"""


def test_wide_clip_not_clipped():
    want = reg.layout_env_vars("SCI")
    assert want["MAPS_POS_RANGE"] == "150" and want["MAPS_VEL_RANGE"] == "30"
    res = json.loads(_py(CLIP, **want).strip().splitlines()[-1])
    assert res["fr"] == {"x": [-150.0, 150.0], "y": [-150.0, 150.0], "vx": [-30.0, 30.0], "vy": [-30.0, 30.0]}
    assert res["scale"] == 150.0
    far = res["far"]
    assert far and max(d for d, _, _ in far) > 125     # some car spawns ~131 m out
    for d, err, mag in far:
        assert err < 1e-5 and mag < 1.0


def test_check_layout_needs_wide_clip():
    code = ("from src.baseline.common import check_layout_n_ctrl as f\n"
            "f('SC')\n"
            "try:\n    f('SCI')\nexcept RuntimeError as e:\n    print('RAISED', e)\nelse:\n    print('OK')")
    assert _py(code).strip().splitlines()[-1].startswith("RAISED")
    out = _py(code.replace("f('SC')\n", ""), MAPS_POS_RANGE="150", MAPS_VEL_RANGE="30")
    assert out.strip().splitlines()[-1] == "OK"
    # only one of the two widened
    assert _py(code.replace("f('SC')\n", ""), MAPS_POS_RANGE="150").strip().splitlines()[-1].startswith("RAISED")


# 6 ───────────────────────────────────────────────────────────────────────────

def test_existing_layouts_unaffected():
    for lay in ("S", "SC", "SCH", "SCR"):
        cfg = env_config_for_layout(lay)
        assert "bg_routes" not in cfg and "intent_obs" not in cfg
        assert "MAPS_POS_RANGE" not in reg.layout_env_vars(lay)
    fr = env_config_for_layout("SC")["observation"]["features_range"]
    assert fr == {"x": [-100, 100], "y": [-100, 100], "vx": [-20, 20], "vy": [-20, 20]}
    inner = _reset(_env("SC"), 0, 1)
    assert inner.last_routes is None
    assert all(type(v).__name__ == "Vehicle" for v in _bg(inner))


def test_sci_registry_matches_sc():
    a = [(c.scenario_index, c.turns, c.offsets) for c in list_configs("SC")]
    for lay in ("SCI", "SCIS", "SCHI"):
        assert [(c.scenario_index, c.turns, c.offsets) for c in list_configs(lay)] == a
        assert reg.LAYOUT_CARS[lay] == reg.LAYOUT_CARS["SC"]
    assert env_config_for_layout("SCHI")["hidden_bg"] == reg.HIDDEN_BG["SCH"]
