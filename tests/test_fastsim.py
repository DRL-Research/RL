"""src/fastsim.py must give highway_env's own results, bit for bit."""
from __future__ import annotations

import numpy as np
import pytest

import highwayenv  # noqa: F401  (installs the patches)
from highway_env.road.lane import CircularLane, StraightLane
from highway_env.road.road import Road, RoadNetwork
from highway_env.vehicle.controller import ControlledVehicle
from highway_env.vehicle.objects import RoadObject
from src import fastsim

pytestmark = pytest.mark.skipif(not fastsim.ORIGINAL, reason="MAPS_FAST_SIM=0")


def _net(rng):
    net = RoadNetwork()
    for k in range(8):
        a = rng.uniform(-100, 100, 2)
        net.add_lane(f"a{k}", f"b{k}", StraightLane(a, a + rng.uniform(-80, 80, 2)))
        net.add_lane(f"b{k}", f"c{k}", CircularLane(rng.uniform(-50, 50, 2), rng.uniform(5, 40), rng.uniform(-6, 6), rng.uniform(-6, 6),
                                                    clockwise=bool(k % 2)))
    lane = net.graph["a0"]["b0"][0]                      # exact and near ties: the same lane again, and one shifted by almost nothing
    net.add_lane("a0", "b0", StraightLane(lane.start, lane.end))
    net.add_lane("a1", "b1", StraightLane(net.graph["a1"]["b1"][0].start + 1e-9, net.graph["a1"]["b1"][0].end + 1e-9))
    return net


def test_closest_lane():
    rng = np.random.default_rng(0)
    slow = fastsim.ORIGINAL["get_closest_lane_index"]
    for _ in range(20):
        net = _net(rng)
        points = [(rng.uniform(-120, 120, 2), rng.uniform(-7, 7)) for _ in range(150)]
        for to in net.graph.values():                    # on every lane, along it, at both ends, and opposite an arc
            for lane in (x for lanes in to.values() for x in lanes):
                points += [(lane.position(f * lane.length, 0), lane.heading_at(f * lane.length)) for f in (0, .3, 1)]
                if isinstance(lane, CircularLane):
                    points.append((2 * lane.center - lane.position(0, 0), 0.0))
        for p, h in points:
            assert net.get_closest_lane_index(p, h) == slow(net, p, h)
        assert net.get_closest_lane_index(points[0][0]) == slow(net, points[0][0])


def test_a_new_lane_is_seen():
    net = _net(np.random.default_rng(1))
    p = np.array([500.0, 500.0])
    net.get_closest_lane_index(p, 0.0)
    net.add_lane("x", "y", StraightLane([490, 500], [510, 500]))
    assert net.get_closest_lane_index(p, 0.0) == ("x", "y", 0)


def test_collisions_and_steering():
    rng = np.random.default_rng(2)
    net = _net(rng)
    road = Road(net)
    for _ in range(3000):
        lane = [("a0", "b0", 0), ("b1", "c1", 0), ("b2", "c2", 0)][rng.integers(3)]
        a = ControlledVehicle(road, rng.uniform(-60, 60, 2), rng.uniform(-4, 4), rng.uniform(0, 30) * (rng.random() > .1), target_lane_index=lane)
        b = ControlledVehicle(road, a.position + rng.uniform(-7, 7, 2), rng.uniform(-4, 4), rng.uniform(0, 30), target_lane_index=lane)
        x, y = RoadObject._is_colliding(a, b, 1 / 15), fastsim.ORIGINAL["_is_colliding"](a, b, 1 / 15)
        assert x[:2] == y[:2] and (x[2] is y[2] is None or np.array_equal(x[2], y[2]))
        assert a.steering_control(lane) == fastsim.ORIGINAL["steering_control"](a, lane)


def test_whole_episodes():
    """Positions, speeds, lanes and crashes of whole episodes, frame by frame, with and without the patches."""
    from src.baseline.common import N_CTRL, BaselineEnv, env_config_for_layout

    def play():
        env = BaselineEnv(env_config_for_layout("SC", {}))
        inner, log = env.inner, []
        for ep in range(4):
            rng = np.random.default_rng(ep)
            np.random.seed(ep)
            inner.config["force_scenario_index"] = ep
            inner.reset(seed=ep)
            step = inner.road.step
            def logged(dt, step=step, road=inner.road):
                step(dt)
                log.append([(*v.position, v.heading, v.speed, v.lane_index, v.crashed, getattr(v, "target_speed", None)) for v in road.vehicles])
            inner.road.step = logged
            for _ in range(12):
                acts = tuple(int(a) for a in rng.integers(0, 2, N_CTRL))
                obs, _, done, _, _ = inner.step(acts)
                log.append(np.asarray(obs).tolist())
                if done:
                    break
        env.close()
        return log
    fast = play()
    fastsim.uninstall()
    try:
        slow = play()
    finally:
        fastsim.install()
    assert len(fast) > 100 and fast == slow
