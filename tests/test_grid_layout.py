"""Grid of one-way lanes (layout GR12): routes, the half-turn symmetry, and the registered scenarios."""
import numpy as np
import pytest

from highwayenv import roads


def test_paths_turn_at_most_once_and_end_at_the_right_road():
    for a in range(8):
        for b in range(8):
            path = roads.grid_path(a, b)
            if (a < 4) == (b < 4) and a != b:
                assert path is None
            else:
                assert path[0] == f"E_o{a}" and path[-1] == f"X_o{b}" and len(path) == len(set(path))


def test_directions_match_the_sketch():
    assert [tuple(d) for d in roads.GRID_DIR[:4]] == [(1, 0), (-1, 0), (1, 0), (-1, 0)]      # right, left, right, left
    assert [tuple(d) for d in roads.GRID_DIR[4:]] == [(0, 1), (0, -1), (0, 1), (0, -1)]      # down, up, down, up


@pytest.fixture
def net():
    class Env:
        np_random, config, road = np.random.default_rng(0), {"show_trajectories": False}, None
    roads.build_grid(Env)
    return Env.road.network


def test_lanes_join_and_half_turn_maps_the_road_onto_itself(net):
    for a, to in net.graph.items():
        for b in to:
            lane = net.get_lane((a, b, 0))
            for c in net.graph.get(b, {}):
                nxt = net.get_lane((b, c, 0))
                assert np.allclose(lane.position(lane.length, 0), nxt.position(0, 0), atol=1e-6)
                assert abs(np.sin((lane.heading_at(lane.length) - nxt.heading_at(0)) / 2)) < 1e-6
    for k in range(8):
        (key, dest, _), = roads.grid_half_turn_scenario([((f"E_o{k}", f"E_ir{k}", 0), f"X_o{k}", 0)])
        assert np.allclose(net.get_lane(key).position(0, 0), -net.get_lane((f"E_o{k}", f"E_ir{k}", 0)).position(0, 0))


def test_registered_configs():
    from src.experiment.scenario_registry import layout_env_vars, list_configs
    c = list_configs("GR12RW")
    assert len(c) == 64 and all(x.n_controlled == 12 for x in c)
    assert layout_env_vars("GR12RW")["MAPS_ROAD"] == "grid"
