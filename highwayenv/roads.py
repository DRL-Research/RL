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


# ── grid of one-way lanes ─────────────────────────────────────────────────────
# Four one-way rows (roads 0-3, top to bottom, driving right, left, right, left) and four one-way columns (roads 4-7, left to
# right, driving down, up, down, up), GRID_STEP apart: 16 junctions. On screen y points down. A car enters a road at its start
# (E_o<k> -> E_ir<k>), may turn once, and leaves at the end of a road (X_il<k> -> X_o<k>, so the arrival test works unchanged).
GRID_STEP = 60.0
GRID_TURN = 9.0                                              # turn radius = half width of a junction
GRID_LINE = [GRID_STEP * (i - 1.5) for i in range(4)]        # -90, -30, 30, 90
GRID_DIR = [np.array(d, float) for d in ((1, 0), (-1, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (0, 1), (0, -1))]
GRID_CENTRES = [(x, y) for y in GRID_LINE for x in GRID_LINE]


def _grid_order(k):
    """The crossing roads in the order in which road k meets them."""
    other = [4, 5, 6, 7] if k < 4 else [0, 1, 2, 3]
    return other if GRID_DIR[k].sum() > 0 else other[::-1]


def _grid_node(k, m, side):
    """Node of road k just before ("a") or after ("b") its junction with road m."""
    order = _grid_order(k)
    if side == "a" and m == order[0]:
        return f"E_ir{k}"
    if side == "b" and m == order[-1]:
        return f"X_il{k}"
    return f"g{k}{m}{side}"


def grid_path(start: int, end: int):
    """Nodes from the start of road `start` to the end of road `end`, with at most one turn; None if that needs more."""
    if (start < 4) == (end < 4) and start != end:
        return None
    nodes = [f"E_o{start}"]
    for m in _grid_order(start):
        nodes.append(_grid_node(start, m, "a"))
        if m == end:
            after = _grid_order(end)
            rest = after[after.index(start) + 1:]
            nodes.append(_grid_node(end, start, "b"))
            for q in rest:
                nodes += [_grid_node(end, q, "a"), _grid_node(end, q, "b")]
            return nodes + [f"X_o{end}"]
        nodes.append(_grid_node(start, m, "b"))
    return nodes + [f"X_o{end}"]


class GridNetwork(RoadNetwork):
    """Several routes of a grid are equally short; cars take the one with the single turn."""

    def shortest_path(self, start, goal):
        for k in range(8):
            path = grid_path(k, int(goal[-1])) if goal.startswith("X_o") else None
            if path and start in path:
                return path[path.index(start):]
        return super().shortest_path(start, goal)


def build_grid(env) -> None:
    net, c, n, access = GridNetwork(), LineType.CONTINUOUS, LineType.NONE, 100.0
    centre = lambda k, m: np.array([GRID_LINE[m - 4], GRID_LINE[k]] if k < 4 else [GRID_LINE[k - 4], GRID_LINE[m]])  # noqa: E731
    for k in range(8):
        d, order, prio = GRID_DIR[k], _grid_order(k), 3 if k < 4 else 1
        lane = lambda a, b, lines=(c, c): StraightLane(a, b, line_types=list(lines), priority=prio, speed_limit=10)  # noqa: E731
        first, last = centre(k, order[0]) - GRID_TURN * d, centre(k, order[-1]) + GRID_TURN * d
        net.add_lane(f"E_o{k}", f"E_ir{k}", lane(first - access * d, first))
        net.add_lane(f"X_il{k}", f"X_o{k}", lane(last, last + access * d))
        for q, m in enumerate(order):
            mid = centre(k, m)
            net.add_lane(_grid_node(k, m, "a"), _grid_node(k, m, "b"), lane(mid - GRID_TURN * d, mid + GRID_TURN * d, (n, n)))
            if q < 3:
                net.add_lane(_grid_node(k, m, "b"), _grid_node(k, order[q + 1], "a"),
                             lane(mid + GRID_TURN * d, centre(k, order[q + 1]) - GRID_TURN * d))
            e = GRID_DIR[m]                                  # turn from road k into road m
            hub = mid - GRID_TURN * d + GRID_TURN * e
            right = d[0] * e[1] - d[1] * e[0] > 0            # y points down, so a positive cross product is a right turn
            a0 = float(np.arctan2(-e[1], -e[0]))
            net.add_lane(_grid_node(k, m, "a"), _grid_node(m, k, "b"),
                         CircularLane(hub, GRID_TURN, a0, a0 + (np.pi / 2 if right else -np.pi / 2), clockwise=right,
                                      line_types=[n, n], priority=prio - (0 if right else 1), speed_limit=10))
    env.road = RegulatedRoad(network=net, np_random=env.np_random, record_history=env.config["show_trajectories"])


def grid_half_turn_scenario(entries):
    """[(lane_key, destination, offset)] after half a turn: row i becomes row 3 - i, column i column 3 - i."""
    turn = lambda s: s[:-1] + str((3 if int(s[-1]) < 4 else 11) - int(s[-1]))  # noqa: E731
    return [(tuple(turn(x) if isinstance(x, str) else x for x in lk), turn(d), off) for lk, d, off in entries]


def grid_turn(start: str, destination: str) -> str:
    a, b = GRID_DIR[int(start[-1])], GRID_DIR[int(destination[-1])]
    cross = a[0] * b[1] - a[1] * b[0]
    return "straight" if start[-1] == destination[-1] else "right" if cross > 0 else "left"


def half_turn(road: str, entries):
    return grid_half_turn_scenario(entries) if road == "grid" else half_turn_scenario(entries)


ROADS = {"roundabout": build_roundabout, "double": build_double, "grid": build_grid}
# Symmetric variants per base template: the intersection and the roundabout have 4 (quarter turns),
# the double intersection 2 (identity and the half-turn that swaps A and B).
# The grid also has only the half turn: after a quarter turn the lanes run the wrong way.
N_ROTATIONS = {"intersection": 4, "roundabout": 4, "double": 2, "grid": 2}
