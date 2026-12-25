"""Double-intersection layouts (road "double", 2026-12-17): registration, symmetry, splits, scheduler."""
import os

import numpy as np
import pandas as pd
import pytest

from highwayenv.roads import half_turn_id, half_turn_scenario
from src.experiment.scenario_registry import (layout_env_vars, list_configs, n_rotations, road_for_layout,
                                              turn_label)

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_half_turn_is_an_involution():
    for n in ("A_o0", "A_ir1", "A_il2", "B_o3", "B_ir0", "B_il1"):
        assert half_turn_id(half_turn_id(n)) == n
    assert half_turn_id("A_o0") == "B_o2" and half_turn_id("A_o1") == "B_o3" and half_turn_id("B_o0") == "A_o2"
    e = [(("A_o1", "A_ir1", 0), "B_o0", -15)]
    assert half_turn_scenario(half_turn_scenario(e)) == e


def test_turn_label_first_junction():
    assert turn_label(("A_o1", "A_ir1", 0), "A_o2") == turn_label(("o1", "ir1", 0), "o2")
    # crossing to junction B = the turn into the connector (A's corner 3): from the west arm that is straight
    assert turn_label(("A_o1", "A_ir1", 0), "B_o0") == "straight"
    assert turn_label(("B_o3", "B_ir3", 0), "A_o0") == "straight"


@pytest.mark.parametrize("layout", ["DI8", "DI12", "DI8RW", "DI12RW"])
def test_registration(layout):
    assert road_for_layout(layout) == "double" and n_rotations(layout) == 2
    cfgs = list_configs(layout)
    assert len(cfgs) == 64 and {c.rotation for c in cfgs} == {0, 1}
    assert [c.scenario_index for c in cfgs] == list(range(64))
    env = layout_env_vars(layout)
    assert env["MAPS_ROAD"] == "double"
    if layout.endswith("W"):
        assert env["MAPS_POS_RANGE"] == "250"


@pytest.mark.parametrize("layout", ["DI8RW", "DI12RW"])
def test_split_sizes(layout):
    d = os.path.join(R, "eval_manifests", layout)
    tr, ev, val, tune = (pd.read_csv(os.path.join(d, f)) for f in
                         ("id_train.csv", "eval_id.csv", "eval_val.csv", "tune_train.csv"))
    assert len(tr) == 48 and ev["scenario_id"].nunique() == 16 and val["scenario_id"].nunique() == 16
    assert len(tune) == 32
    assert not set(ev["scenario_id"]) & set(tr["scenario_id"])
    assert set(val["scenario_id"]) <= set(tr["scenario_id"])
    assert not set(val["scenario_id"]) & set(tune["scenario_id"])
    assert len(ev) == len(val) == 160          # 10 jittered reps per config


def test_scheduler_dispatch_and_defaults(monkeypatch):
    monkeypatch.setenv("MAPS_ROAD", "double")
    monkeypatch.delenv("MAPS_DI_VCAP", raising=False)
    from src.baseline.rb_sched import make_scheduler
    from src.baseline.di_sched import DI_V_CAP, DoubleIntersectionPolicy
    pol = make_scheduler(margin=1.0, box=11.0)
    assert isinstance(pol, DoubleIntersectionPolicy) and pol.v_cap == DI_V_CAP == 20.0
    assert all(b.v_max == 20.0 and b.margin == 1.0 for b in pol.boxes)
    monkeypatch.setenv("MAPS_ROAD", "intersection")
    from src.baseline.fcfs import V_MAX, V_MIN, FCFSReservationPolicy
    f = make_scheduler(margin=0.25, box=11.0)
    assert type(f) is FCFSReservationPolicy and f.v_max == V_MAX and f.inside_v_floor == V_MIN


def test_next_box():
    from src.baseline.di_sched import _centres, next_box
    c = _centres()
    assert next_box(np.array([-51.0, 30.0]), np.array([0.0, -10.0]), c, 11.0) == 0     # A's north arm, inbound
    assert next_box(np.array([0.0, 2.0]), np.array([10.0, 0.0]), c, 11.0) == 1         # connector, eastbound
    assert next_box(np.array([0.0, -2.0]), np.array([-10.0, 0.0]), c, 11.0) == 0       # connector, westbound
    assert next_box(np.array([51.0, 0.0]), np.array([0.0, 10.0]), c, 11.0) == 1        # inside B
    assert next_box(np.array([120.0, -2.0]), np.array([10.0, 0.0]), c, 11.0) == -1     # leaving east


def test_canon_half_turn(monkeypatch):
    from src.baseline import common
    gs = np.zeros(common.N_SLOTS * (common.STATE_DIM + 1), np.float32)
    gs[0], gs[1] = -0.3, 0.2
    monkeypatch.setenv("MAPS_ROAD", "double")
    assert common.canon_k(gs) == 2
    gs[0] = 0.3
    assert common.canon_k(gs) == 0
    monkeypatch.delenv("MAPS_ROAD")
    gs[0], gs[1] = 0.0, 0.3
    assert common.canon_k(gs) == 1
