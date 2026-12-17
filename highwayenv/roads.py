"""Alternative road geometries for IntersectionEnv (config["road"]).

IntersectionEnv keeps everything else (scenario sets, placement, arrival jitter, rewards,
termination, arrival test): only the road network changes. Node names follow the
intersection (approach o{i} -> ir{i}, exit il{i} -> o{i}), so scenario tuples
(('o0', 'ir0', 0), 'o2', offset), rotate_scenario_clockwise, has_arrived and the
scenario registry work unchanged.

  "roundabout": a one-lane ring of radius 40 m around the origin, entered from four
  100 m approach spurs and left through 8 m connectors and 100 m exit spurs (geometry of
  highwayenv/roundabout_class.RoundaboutEnv, which used the legacy 6-car pools).
"""
from __future__ import annotations

import numpy as np
from highway_env.road.lane import AbstractLane, CircularLane, LineType, StraightLane
from highway_env.road.regulation import RegulatedRoad
from highway_env.road.road import RoadNetwork

ROUNDABOUT_RADIUS = 40.0
ROUNDABOUT_ACCESS = 100.0
ROUNDABOUT_CONNECTOR = 8.0
import os as _os
# Splitter island: extra lateral separation (m) between each arm's entry and exit lanes.
ROUNDABOUT_SPLITTER = float(_os.environ.get("MAPS_RB_SPLITTER", "0"))


def build_roundabout(env) -> None:
    lane_width = AbstractLane.DEFAULT_WIDTH
    radius, access_length, connector_length, speed_limit = (ROUNDABOUT_RADIUS, ROUNDABOUT_ACCESS,
                                                            ROUNDABOUT_CONNECTOR, 10)
    net = RoadNetwork()
    n, c, s = LineType.NONE, LineType.CONTINUOUS, LineType.STRIPED
    center = np.array([0.0, 0.0])
    for corner in range(4):
        a = np.radians(90 * corner)
        rotation = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        outward = rotation @ np.array([0.0, 1.0])
        tangent = rotation @ np.array([1.0, 0.0])
        junction = center + outward * radius
        approach_shift = tangent * (lane_width / 2 + ROUNDABOUT_SPLITTER)
        exit_shift = -tangent * (lane_width / 2 + ROUNDABOUT_SPLITTER)
        net.add_lane("o" + str(corner), "ir" + str(corner),
                     StraightLane(junction + outward * access_length + approach_shift, junction + approach_shift,
                                  line_types=[s, c], priority=1, speed_limit=speed_limit))
        prev_corner = (corner - 1) % 4
        ang_start = np.arctan2(outward[1], outward[0])
        net.add_lane("ir" + str(corner), "ir" + str(prev_corner),
                     CircularLane(center, radius, ang_start, ang_start - np.pi / 2, clockwise=False,
                                  line_types=[n, c], priority=2, speed_limit=speed_limit))
        conn_start = junction + exit_shift
        conn_end = junction + outward * connector_length + exit_shift
        net.add_lane("ir" + str(corner), "il" + str(corner),
                     StraightLane(conn_start, conn_end, line_types=[n, n], priority=1, speed_limit=speed_limit))
        net.add_lane("il" + str(corner), "o" + str(corner),
                     StraightLane(conn_end, conn_end + outward * access_length, line_types=[n, c], priority=0,
                                  speed_limit=speed_limit))
    env.road = RegulatedRoad(network=net, np_random=env.np_random, record_history=env.config["show_trajectories"])


ROADS = {"roundabout": build_roundabout}
