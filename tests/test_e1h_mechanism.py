"""E1-h counterfactual background shift (scripts/analysis/e1h_mechanism.py): rebuilding the Master
state with zero shift reproduces the env's slot layout; moving a background car along its lane
changes only background slots (re-sorted by distance to the origin); path crossing geometry."""
import importlib.util
import os

import numpy as np

_P = os.path.join(os.path.dirname(__file__), os.pardir, "scripts", "analysis", "e1h_mechanism.py")
_spec = importlib.util.spec_from_file_location("e1h_mechanism", _P)
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)
E1 = H.E1

FR = {"x": (-100, 100), "y": (-100, 100), "vx": (-20, 20), "vy": (-20, 20)}


def _setup():
    ctrl = [((2.0, 60.0), (0.0, -10.0)), ((-60.0, 2.0), (10.0, 0.0)), ((-2.0, -45.0), (0.0, 8.0))]
    ctrl_slots = np.stack([E1.scale_kinematics([p[0], p[1], v[0], v[1]], FR) for p, v in ctrl])
    # background: east approach driving west (dir -x), north approach behind car 0 (dir -y)
    bg = [{"pos": np.array([70.0, -2.0]), "vel": np.array([-10.0, 0.0]), "arrived": False, "dir": np.array([-1.0, 0.0])},
          {"pos": np.array([2.0, 80.0]), "vel": np.array([0.0, -12.0]), "arrived": False, "dir": np.array([0.0, -1.0])}]
    return ctrl_slots, bg


def _expected(ctrl_slots, bg_rows):
    slots = [np.append(c, 0.0) for c in ctrl_slots] + [np.append(E1.scale_kinematics(r, FR), 0.0) for r in bg_rows]
    return np.concatenate(slots).astype(np.float32)


def test_zero_shift_is_env_layout():
    ctrl_slots, bg = _setup()
    g = H.rebuild_master_state(ctrl_slots, bg, FR, 5)
    # sorted by distance to origin: east car (70.03 m) before north car (80.02 m)
    np.testing.assert_allclose(g, _expected(ctrl_slots, [[70, -2, -10, 0], [2, 80, 0, -12]]), atol=1e-7)


def test_shift_closer_moves_only_background_and_resorts():
    ctrl_slots, bg = _setup()
    g0 = H.rebuild_master_state(ctrl_slots, bg, FR, 5)
    # move both background cars 30 m closer: east car -> x = 40, north car -> y = 50; order changes
    g = H.rebuild_master_state(ctrl_slots, bg, FR, 5, shifts=[30.0, 30.0])
    np.testing.assert_array_equal(g[:15], g0[:15])                      # controlled slots untouched
    np.testing.assert_allclose(g, _expected(ctrl_slots, [[40, -2, -10, 0], [2, 50, 0, -12]]), atol=1e-6)
    # 50 m further away for the east car only: now it is the farther one -> comes second
    g = H.rebuild_master_state(ctrl_slots, bg, FR, 5, shifts=[-50.0, 0.0])
    np.testing.assert_allclose(g, _expected(ctrl_slots, [[2, 80, 0, -12], [120, -2, -10, 0]]), atol=1e-6)
    assert g[15 + 5] == 1.0                                              # x = 120 m clips to +1


def test_arrived_background_is_zero_and_padding():
    ctrl_slots, bg = _setup()
    bg[0]["arrived"] = True
    g = H.rebuild_master_state(ctrl_slots, bg[:1], FR, 5)
    assert np.all(g[15:] == 0.0)


def test_paths_cross():
    t = np.linspace(-10, 10, 50)
    ns = np.stack([np.full(50, 2.0), t], 1)            # north-south straight
    ew = np.stack([t, np.full(50, -2.0)], 1)           # east-west straight
    ns_far = np.stack([np.full(50, 40.0), t], 1)
    assert H.paths_cross(ns, ew, "ir0", "ir3")
    assert not H.paths_cross(ns, ns_far, "ir0", "ir2")
    assert not H.paths_cross(ns, ew, "ir0", "ir0")      # same approach never crosses
    assert not H.paths_cross(None, ew, "ir0", "ir3")
