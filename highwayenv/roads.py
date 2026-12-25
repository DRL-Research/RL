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




# ── double intersection ────────────────────────────────────────────────────────
# Two 4-way junctions (the intersection's own junction geometry and lane priorities) at
# (-DOUBLE_HALF_SEP, 0) and (+DOUBLE_HALF_SEP, 0), joined by a two-way 80 m connector between A's
# east arm (corner 3) and B's west arm (corner 1); geometry of highwayenv/double_intersection_class.py.
# Nodes are prefixed "A_" / "B_"; the six outer arms are A_o0 (south), A_o1 (west), A_o2 (north),
# B_o0, B_o2, B_o3 (east). The env's arrival test ("il" -> "o" lane, 25 m) works unchanged.
DOUBLE_CONNECTOR = 80.0
_LW = 4.0
_OUTER = (_LW + 5) + _LW / 2
DOUBLE_HALF_SEP = _OUTER + DOUBLE_CONNECTOR / 2          # 51 m
DOUBLE_CENTRES = {"A_": (-DOUBLE_HALF_SEP, 0.0), "B_": (DOUBLE_HALF_SEP, 0.0)}
DOUBLE_SKIP = {"A_": 3, "B_": 1}                         # corner replaced by the connector


def build_double(env) -> None:
    lane_width = AbstractLane.DEFAULT_WIDTH
    right_turn_radius = lane_width + 5
    left_turn_radius = right_turn_radius + lane_width
    outer_distance = right_turn_radius + lane_width / 2
    access_length = 100
    net = RoadNetwork()
    n, c, s = LineType.NONE, LineType.CONTINUOUS, LineType.STRIPED

    def junction(prefix, center, skip):
        for corner in range(4):
            angle = np.radians(90 * corner)
            priority = 3 if corner % 2 else 1
            rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            o, ir = prefix + "o" + str(corner), prefix + "ir" + str(corner)
            if corner != skip:
                net.add_lane(o, ir, StraightLane(center + rot @ np.array([lane_width / 2, access_length + outer_distance]),
                                                 center + rot @ np.array([lane_width / 2, outer_distance]),
                                                 line_types=[s, c], priority=priority, speed_limit=10))
            r_center = center + rot @ np.array([outer_distance, outer_distance])
            net.add_lane(ir, prefix + "il" + str((corner - 1) % 4),
                         CircularLane(r_center, right_turn_radius, angle + np.radians(180), angle + np.radians(270),
                                      line_types=[n, c], priority=priority, speed_limit=10))
            l_center = center + rot @ np.array([-left_turn_radius + lane_width / 2, left_turn_radius - lane_width / 2])
            net.add_lane(ir, prefix + "il" + str((corner + 1) % 4),
                         CircularLane(l_center, left_turn_radius, angle, angle - np.radians(90), clockwise=False,
                                      line_types=[n, n], priority=priority - 1, speed_limit=10))
            net.add_lane(ir, prefix + "il" + str((corner + 2) % 4),
                         StraightLane(center + rot @ np.array([lane_width / 2, outer_distance]),
                                      center + rot @ np.array([lane_width / 2, -outer_distance]),
                                      line_types=[s, n], priority=priority, speed_limit=10))
            exit_corner = (corner - 1) % 4
            if exit_corner != skip:
                start = center + rot @ np.flip([lane_width / 2, access_length + outer_distance], axis=0)
                end = center + rot @ np.flip([lane_width / 2, outer_distance], axis=0)
                net.add_lane(prefix + "il" + str(exit_corner), prefix + "o" + str(exit_corner),
                             StraightLane(end, start, line_types=[n, c], priority=priority, speed_limit=10))

    ca, cb = np.array(DOUBLE_CENTRES["A_"]), np.array(DOUBLE_CENTRES["B_"])
    junction("A_", ca, DOUBLE_SKIP["A_"])
    junction("B_", cb, DOUBLE_SKIP["B_"])
    rot_w = np.array([[0.0, -1.0], [1.0, 0.0]])      # 90 deg
    rot_e = np.array([[0.0, 1.0], [-1.0, 0.0]])      # 270 deg
    net.add_lane("A_il3", "B_ir1", StraightLane(ca + np.array([outer_distance, lane_width / 2]),
                                                cb + rot_w @ np.array([lane_width / 2, outer_distance]),
                                                line_types=[s, c], priority=2, speed_limit=10))
    net.add_lane("B_il1", "A_ir3", StraightLane(cb + np.array([-outer_distance, -lane_width / 2]),
                                                ca + rot_e @ np.array([lane_width / 2, outer_distance]),
                                                line_types=[s, c], priority=2, speed_limit=10))
    env.road = RegulatedRoad(network=net, np_random=env.np_random, record_history=env.config["show_trajectories"])


def half_turn_id(node: str) -> str:
    """Node id under the half-turn symmetry of the double intersection: A_<x>K <-> B_<x>(K+2)."""
    if len(node) > 2 and node[:2] in ("A_", "B_") and node[-1].isdigit():
        other = "B_" if node[:2] == "A_" else "A_"
        return other + node[2:-1] + str((int(node[-1]) + 2) % 4)
    return node


def half_turn_scenario(entries):
    """[(lane_key, destination, offset)] under the half-turn (rotation 'r = 1' of a DI config)."""
    return [(tuple(half_turn_id(x) if isinstance(x, str) else x for x in lk), half_turn_id(d), off)
            for lk, d, off in entries]


ROADS = {"roundabout": build_roundabout, "double": build_double}
# Symmetric variants per base template: the intersection and the roundabout have 4 (quarter turns),
# the double intersection 2 (identity and the half-turn that swaps A and B).
N_ROTATIONS = {"intersection": 4, "roundabout": 4, "double": 2}
