"""E1 counterfactual state shift (scripts/analysis/e1_mechanism.py): moving car i closer to the
intersection centre along its lane reduces its distance to the centre in the Master state, keeps
its velocity, and leaves every other slot untouched."""
import importlib.util
import os

import numpy as np

_P = os.path.join(os.path.dirname(__file__), os.pardir, "scripts", "analysis", "e1_mechanism.py")
_spec = importlib.util.spec_from_file_location("e1_mechanism", _P)
E1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E1)

FR = {"x": (-100, 100), "y": (-100, 100), "vx": (-20, 20), "vy": (-20, 20)}


def _gs(cars):
    """Global state (5 slots x [x, y, vx, vy, id]) from raw (pos, vel) pairs, zero-padded."""
    slots = [np.append(E1.scale_kinematics([p[0], p[1], v[0], v[1]], FR), 0.0) for p, v in cars]
    while len(slots) < 5:
        slots.append(np.zeros(5, np.float32))
    return np.concatenate(slots).astype(np.float32)


def test_scale_matches_master_slot_scaling():
    from src.training.episode_utils import _vehicle_kinematics

    class V:
        position = np.array([12.0, -37.5])
        velocity = np.array([0.0, 9.0])
    np.testing.assert_allclose(E1.scale_kinematics([12.0, -37.5, 0.0, 9.0], FR), _vehicle_kinematics(V(), FR))


def test_shift_closer_reduces_distance_and_keeps_others():
    # car 0 on the south approach driving north (toward the centre), car 1 on the east approach
    # driving west, car 2 north driving south, plus two background cars.
    cars = [((2.0, -60.0), (0.0, 10.0)), ((60.0, 2.0), (-10.0, 0.0)), ((-2.0, 45.0), (0.0, -8.0)),
            ((-70.0, -2.0), (10.0, 0.0)), ((-2.0, 90.0), (0.0, -12.0))]
    gs = _gs(cars)
    for i, (pos, vel) in enumerate(cars[:3]):
        u = np.asarray(vel) / np.linalg.norm(vel)            # incoming lane heading = toward centre
        slot = E1.shifted_slot(pos, vel, u, 10.0, FR)
        g2 = E1.counterfactual_gs(gs, i, slot)
        a, b = gs.reshape(5, 5), g2.reshape(5, 5)
        # closer to the centre by 10 m (positions are in units of 100 m)
        d0, d1 = np.linalg.norm(a[i, :2]) * 100, np.linalg.norm(b[i, :2]) * 100
        assert d1 < d0
        np.testing.assert_allclose((b[i, :2] - a[i, :2]) * 100, 10.0 * u, atol=1e-3)   # 10 m along the lane
        np.testing.assert_array_equal(b[i, 2:], a[i, 2:])     # velocity and id bit unchanged
        others = [k for k in range(5) if k != i]
        np.testing.assert_array_equal(b[others], a[others])  # untouched cars unchanged
        assert not np.shares_memory(g2, gs)


def test_zero_offset_is_identity_and_negative_moves_away():
    pos, vel = (2.0, -60.0), (0.0, 10.0)
    gs = _gs([(pos, vel)])
    u = np.array([0.0, 1.0])
    np.testing.assert_allclose(E1.counterfactual_gs(gs, 0, E1.shifted_slot(pos, vel, u, 0.0, FR)), gs, atol=1e-7)
    far = E1.counterfactual_gs(gs, 0, E1.shifted_slot(pos, vel, u, -10.0, FR)).reshape(5, 5)
    assert np.linalg.norm(far[0, :2]) > np.linalg.norm(gs.reshape(5, 5)[0, :2])


def test_slow_go_mapping_and_derangement():
    q = np.array([[1.0, 0.5], [0.0, 2.0]])
    np.testing.assert_allclose(E1.slow_go_gap(q), [0.5, -2.0])   # action 0 = SLOWER, 1 = FASTER
    p = E1.derangement(54)
    assert sorted(p.tolist()) == list(range(54)) and not np.any(p == np.arange(54))
    np.testing.assert_array_equal(p, E1.derangement(54))        # fixed across arms / seeds
