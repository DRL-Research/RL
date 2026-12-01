"""Stochastic-arrival layouts (SCR family): independent per-episode along-lane jitter of every car."""
from __future__ import annotations

import os
import random

import numpy as np
import pandas as pd
import pytest

from src.baseline.common import BaselineEnv, env_config_for_layout
from src.experiment.scenario_registry import (
    ARRIVAL_JITTER, LAYOUT_CARS, list_configs, scenario_set_for_layout,
)

SC_LAYOUTS = ("SCR", "SCR_J10", "SCR_J20")   # 3-car members (SC4R needs MAPS_N_CTRL=4)


def _env(layout, drop_jitter=False):
    cfg = env_config_for_layout(layout)
    if drop_jitter:
        cfg.pop("arrival_jitter", None)
    env = BaselineEnv(cfg)
    env.inner.config["scenario_set"] = scenario_set_for_layout(layout)
    return env


def _reset(env, idx, seed, jitter_seed=None):
    inner = env.inner
    inner.config["force_scenario_index"] = idx
    inner.config["jitter_seed"] = jitter_seed
    random.seed(seed)
    np.random.seed(seed)
    env.highway_env.reset()
    return inner


def _placed(inner):
    n = len(inner.controlled_vehicles) + inner.last_static_placed
    return list(inner.road.vehicles)[:n]


def _positions(inner):
    return np.array([v.position for v in _placed(inner)])


def test_registry_entries():
    assert ARRIVAL_JITTER["SCR"] == {"lo": -40.0, "hi": 30.0}
    assert ARRIVAL_JITTER["SC4R"] == {"lo": -40.0, "hi": 30.0}
    assert ARRIVAL_JITTER["SCR_J10"] == {"lo": -10.0, "hi": 10.0}
    assert ARRIVAL_JITTER["SCR_J20"] == {"lo": -20.0, "hi": 20.0}
    assert LAYOUT_CARS["SCR"] == LAYOUT_CARS["SC"] and LAYOUT_CARS["SC4R"] == LAYOUT_CARS["SC4"]
    for lay in ARRIVAL_JITTER:
        assert env_config_for_layout(lay)["arrival_jitter"] == ARRIVAL_JITTER[lay]


def test_sc_unchanged_no_jitter():
    """Existing layouts never carry arrival_jitter and their reset positions are untouched."""
    for lay in ("S", "SC", "SCH"):
        assert "arrival_jitter" not in env_config_for_layout(lay)
    env = _env("SC")
    for idx in (0, 13, 40, 71):
        inner = _reset(env, idx, 1)
        assert inner.last_jitter is None
        pos = _positions(inner)
        # jitter_seed must be ignored when arrival_jitter is off
        inner = _reset(env, idx, 1, jitter_seed=123)
        assert np.array_equal(pos, _positions(inner))
        # placement = BASE_LONG (40) + the template offset along each lane
        for v in _placed(inner):
            lane = inner.road.network.get_lane(v.lane_index)
            s, lat = lane.local_coordinates(v.position)
            assert abs(lat) < 1e-6 and abs(s - round(s)) < 1e-6


def test_zero_jitter_reproduces_sc_positions():
    """SCR with jitter disabled places every car exactly like SC (same configs, same placement)."""
    a, b = _env("SC"), _env("SCR", drop_jitter=True)
    for idx in (0, 5, 13, 40, 71):
        assert np.array_equal(_positions(_reset(a, idx, 3)), _positions(_reset(b, idx, 3)))


def test_scr_env_config_equals_sc_without_jitter():
    for lay in SC_LAYOUTS:
        cfg = env_config_for_layout(lay)
        cfg.pop("arrival_jitter")
        ref = env_config_for_layout("SC")
        cfg["scenario_set"] = ref["scenario_set"]
        assert cfg == ref


@pytest.mark.parametrize("layout", ["SCR", "SC4R", "SCR_J10", "SCR_J20"])
def test_same_configs_and_splits_as_base(layout):
    base = {"SCR": "SC", "SC4R": "SC4", "SCR_J10": "SC", "SCR_J20": "SC"}[layout]
    a = [(c.scenario_index, c.turns, c.offsets) for c in list_configs(base)]
    b = [(c.scenario_index, c.turns, c.offsets) for c in list_configs(layout)]
    assert a == b
    assert scenario_set_for_layout(layout) == scenario_set_for_layout(base)
    for split in ("id_train", "eval_id", "eval_val", "tune_train"):
        sa = pd.read_csv(f"eval_manifests/{base}/{split}.csv")
        sb = pd.read_csv(f"eval_manifests/{layout}/{split}.csv")
        assert set(sb.layout) == {layout}
        if "rep" in sa:
            # same configs in the same order, 10 reps each, paired seeds of the new id
            assert sa.drop_duplicates("scenario_id").scenario_index.tolist() == \
                sb.drop_duplicates("scenario_id").scenario_index.tolist()
            assert all(sorted(g) == list(range(10)) for _, g in sb.groupby("scenario_id").rep)
            assert sb.env_seed.is_unique
        else:
            assert sa.scenario_index.tolist() == sb.scenario_index.tolist()


@pytest.mark.parametrize("layout", SC_LAYOUTS)
def test_shifts_in_range_and_clearance(layout):
    env = _env(layout)
    lo, hi = ARRIVAL_JITTER[layout]["lo"], ARRIVAL_JITTER[layout]["hi"]
    base_env = _env("SC")
    for idx in (0, 7, 22, 45, 70):
        base = _positions(_reset(base_env, idx, 0))
        for js in range(6):
            inner = _reset(env, idx, 0, jitter_seed=1000 + js)
            sh = inner.last_jitter
            assert len(sh) == len(_placed(inner)) == len(base)
            assert all(lo - 1e-9 <= d <= hi + 1e-9 for d in sh)
            pos = _positions(inner)
            for i in range(len(pos)):
                # moved exactly |d| along the lane from the SC placement
                assert abs(np.linalg.norm(pos[i] - base[i]) - abs(sh[i])) < 1e-6
                for j in range(i + 1, len(pos)):
                    gap = np.linalg.norm(pos[i] - pos[j])
                    assert gap >= min(10.0, np.linalg.norm(base[i] - base[j])) - 1e-6


def test_jitter_seed_reproduces_and_differs():
    env = _env("SCR")
    a = _reset(env, 9, 0, jitter_seed=77)
    pa, ja = _positions(a), list(a.last_jitter)
    b = _reset(env, 9, 12345, jitter_seed=77)      # global seed must not matter when jitter_seed is set
    assert np.array_equal(pa, _positions(b)) and ja == b.last_jitter
    c = _reset(env, 9, 0, jitter_seed=78)
    assert c.last_jitter != ja and not np.array_equal(pa, _positions(c))
    # training path: global `random` stream, reproducible under random.seed
    d1 = list(_reset(env, 9, 5).last_jitter)
    d2 = list(_reset(env, 9, 5).last_jitter)
    d3 = list(_reset(env, 9, 6).last_jitter)
    assert d1 == d2 and d1 != d3


def test_own_state_varies_and_global_reveals_others():
    """SC: identical start states (memorisable). SCR: each controlled car's own start state moves
    with its own shift; the global state carries every placed car's jittered position (clipped to
    the +-100 m observation range like any position; background slots in the view's own order),
    i.e. the other cars' timing."""
    sc, scr = _env("SC"), _env("SCR")
    n_ctrl = LAYOUT_CARS["SCR"][0]
    own_sc, own, bg_rows = [], [], []
    for js in range(8):
        _reset(sc, 4, js)
        own_sc.append(np.asarray(sc.views()[1]).copy())
        inner = _reset(scr, 4, 0, jitter_seed=500 + js)
        gs, ctrl, _ = scr.views()
        gs = np.asarray(gs).reshape(-1, 5)
        ctrl = np.asarray(ctrl)
        own.append(ctrl.copy())
        placed = _placed(inner)
        for k, v in enumerate(placed):        # every placed car's position is in the global state
            want = np.clip(v.position / 100.0, -1, 1)
            rows = gs[:n_ctrl] if k < n_ctrl else gs[n_ctrl:]
            assert np.abs(rows[:, :2] - want).max(axis=1).min() < 1e-5 if k >= n_ctrl else \
                np.allclose(gs[k, :2], want, atol=1e-5)
        assert np.allclose(gs[:n_ctrl, :4], ctrl)   # own state = own slot only
        bg_rows.append(np.sort(gs[n_ctrl:len(placed), :2], axis=0))
    assert all(np.allclose(o, own_sc[0]) for o in own_sc)                 # SC: memorisable
    assert not all(np.allclose(o, own[0]) for o in own)                    # SCR: own start state varies
    assert not all(np.allclose(r, bg_rows[0]) for r in bg_rows)            # background timing in global only


def _eval_job():
    import sys
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")
    if p not in sys.path:
        sys.path.insert(0, p)
    import eval_job
    return eval_job


def test_eval_job_sets_jitter_seed(tmp_path):
    ej = _eval_job()
    m = os.path.join("eval_manifests", "SCR", "eval_id.csv")
    run = tmp_path / "idm"
    out = tmp_path / "out"
    ej.main(["--method", "idm", "--run", str(run), "--manifest", m, "--out", str(out), "--limit", "3"])
    df = pd.read_csv(out / "episodes.csv")
    assert len(df) == 3 and "jitter_spread" in df and (df.jitter_spread > 0).all()
    man = pd.read_csv(m).head(3)
    assert df.env_seed.tolist() == man.env_seed.tolist()
    # rerun: identical episodes (jitter frozen by env_seed)
    ej.main(["--method", "idm", "--run", str(run), "--manifest", m, "--out", str(tmp_path / "out2"), "--limit", "3"])
    df2 = pd.read_csv(tmp_path / "out2" / "episodes.csv")
    cols = ["success", "steps", "episode_reward", "jitter_spread", "min_gap"]
    assert df[cols].equals(df2[cols])


def test_eval_default_reps():
    import argparse
    ej = _eval_job()
    a = argparse.Namespace(reps=0)
    assert ej.default_reps(a, False, 0, True) == 10
    assert ej.default_reps(a, True, 0, True) == 10
    assert ej.default_reps(a, False, 0, False) == 1        # SC unchanged
    assert ej.default_reps(a, True, 0, False) == 5
    assert ej.default_reps(a, False, 3, False) == 3        # SCH unchanged
    assert ej.default_reps(argparse.Namespace(reps=4), False, 0, True) == 4
