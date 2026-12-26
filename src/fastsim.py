"""Faster road geometry for highway_env with the same results, bit for bit.

Most of a training run is spent in highway_env asking which lane a car is on and which cars may meet. Those questions are first answered with
plain floats, and the original decides whenever the answer is not clear by a margin far above rounding error, so rounding can never change it. The
other functions do the original arithmetic once instead of twice, or without pandas and np.clip. MAPS_FAST_SIM=0 keeps the original functions. tests/test_fastsim.py compares both.
"""
from __future__ import annotations

import os
import sys
from math import atan2, hypot, isfinite, pi

import numpy as np
from highway_env import utils
from highway_env.envs.common.observation import KinematicObservation
from highway_env.road.lane import CircularLane, StraightLane
from highway_env.road.regulation import RegulatedRoad
from highway_env.road.road import RoadNetwork
from highway_env.vehicle.controller import ControlledVehicle, MDPVehicle
from highway_env.vehicle.kinematics import Vehicle
from highway_env.vehicle.objects import RoadObject

MARGIN = 1e-6          # metres (and radians); positions are below 1e3, so rounding stays below 1e-11
TWO_PI = 2 * pi
ORIGINAL = {}


def _lane_table(net):
    """Every lane as plain floats, in the order of the original search; None if a lane has another shape."""
    table = []
    for a, to in net.graph.items():
        for b, lanes in to.items():
            for i, lane in enumerate(lanes):
                if type(lane) is StraightLane:
                    row = (True, float(lane.start[0]), float(lane.start[1]), float(lane.direction[0]), float(lane.direction[1]),
                           float(lane.heading), float(lane.length), 0.0)
                elif type(lane) is CircularLane:
                    row = (False, float(lane.center[0]), float(lane.center[1]), float(lane.radius), float(lane.start_phase),
                           float(lane.direction), float(lane.length), lane.direction * pi / 2)
                else:
                    return None
                table.append(((a, b, i), lane, row))
    return table


def add_lane(self, *args, **kwargs):
    self.__dict__.pop("_lane_table", None)
    return ORIGINAL["add_lane"](self, *args, **kwargs)


def get_closest_lane_index(self, position, heading=None):
    table = self.__dict__.get("_lane_table", 0)
    if table == 0:
        table = self._lane_table = _lane_table(self)
    if heading is None or not table:
        return ORIGINAL["get_closest_lane_index"](self, position, heading)
    x, y, h = float(position[0]), float(position[1]), float(heading)
    if not (isfinite(x) and isfinite(y) and isfinite(h)):
        return ORIGINAL["get_closest_lane_index"](self, position, heading)
    dist = []
    for _, _, (straight, x0, y0, a, b, c, length, quarter) in table:
        dx, dy = x - x0, y - y0
        if straight:                       # a, b: direction; c: heading
            s, r, lane_heading = dx * a + dy * b, dy * a - dx * b, c
        else:                              # a: radius; b: start phase; c: +1 clockwise, -1 otherwise
            w = (atan2(dy, dx) - b + pi) % TWO_PI - pi
            if abs(w) > pi - MARGIN:       # opposite side of the circle: rounding decides which end is nearer
                return ORIGINAL["get_closest_lane_index"](self, position, heading)
            s, r, lane_heading = c * w * a, a - hypot(dx, dy), w + b + quarter
        d = abs(r) + abs((h - lane_heading + pi) % TWO_PI - pi)
        if s > length:
            d += s - length
        if s < 0:
            d -= s
        dist.append(d)
    limit = min(dist) + MARGIN
    near = [k for k, d in enumerate(dist) if d <= limit]
    if len(near) > 1:                      # a tie within rounding: the original distances decide
        near = [near[int(np.argmin([table[k][1].distance_with_heading(position, heading) for k in near]))]]
    return table[near[0]][0]


def _is_colliding(self, other, dt):
    (ax, ay), (bx, by) = self.position.tolist(), other.position.tolist()
    if hypot(bx - ax, by - ay) > (self.diagonal + other.diagonal) / 2 + self.speed * dt + MARGIN:
        return False, False, np.zeros(2)
    return ORIGINAL["_is_colliding"](self, other, dt)


def enforce_road_rules(self):
    """The original rules; each car's path is predicted once instead of once per pair."""
    for v in self.vehicles:
        if getattr(v, "is_yielding", False):
            if v.yield_timer >= self.YIELD_DURATION * self.REGULATION_FREQUENCY:
                v.target_speed = v.lane.speed_limit
                delattr(v, "color")
                v.is_yielding = False
            else:
                v.yield_timer += 1
    cars = self.vehicles
    if len(cars) < 2:
        return
    times = np.arange(0.25, 3, 0.25)       # step and horizon of is_conflict_possible
    paths = [v.predict_trajectory_constant_speed(times) for v in cars]
    at = np.array([p[0] for p in paths], float)
    for i in range(len(cars) - 1):
        gap = at[i + 1:] - at[i]
        close = ((gap * gap).sum(-1) <= (cars[i].LENGTH + MARGIN) ** 2).any(1)
        for j in (np.flatnonzero(close) + i + 1).tolist():
            if not _paths_meet(cars[i], paths[i], cars[j], paths[j]):
                continue
            v = self.respect_priorities(cars[i], cars[j])
            if v is not None and isinstance(v, ControlledVehicle) and not isinstance(v, MDPVehicle):
                v.color = self.YIELDING_COLOR
                v.target_speed = 0
                v.is_yielding = True
                v.yield_timer = 0


def _paths_meet(v1, path1, v2, path2):
    for p1, h1, p2, h2 in zip(*path1, *path2):
        if np.linalg.norm(p2 - p1) > v1.LENGTH:
            continue
        if utils.rotated_rectangles_intersect((p1, 1.5 * v1.LENGTH, 0.9 * v1.WIDTH, h1), (p2, 1.5 * v2.LENGTH, 0.9 * v2.WIDTH, h2)):
            return True
    return False


def _clip(x, low, high):
    return low if x < low else high if x > high else x


def steering_control(self, target_lane_index):
    """The original formula; only np.clip on single numbers is replaced."""
    lane = self.road.network.get_lane(target_lane_index)
    s, r = lane.local_coordinates(self.position)
    future_heading = lane.heading_at(s + self.speed * self.TAU_PURSUIT)
    heading_command = np.arcsin(_clip(-self.KP_LATERAL * r / utils.not_zero(self.speed), -1, 1))
    heading_ref = future_heading + _clip(heading_command, -np.pi / 4, np.pi / 4)
    rate = self.KP_HEADING * utils.wrap_to_pi(heading_ref - self.heading)
    slip = np.arcsin(_clip(self.LENGTH / 2 / utils.not_zero(self.speed) * rate, -1, 1))
    return float(_clip(np.arctan(2 * np.tan(slip)), -self.MAX_STEERING_ANGLE, self.MAX_STEERING_ANGLE))


def act(self, action=None):
    """ControlledVehicle.act without a lane or speed command; steering_control has already clipped the angle."""
    if action is not None:
        return ORIGINAL["act"](self, action)
    self.follow_road()
    Vehicle.act(self, {"steering": self.steering_control(self.target_lane_index), "acceleration": self.speed_control(self.target_speed)})


FEATURES = {"presence": lambda v: 1.0, "x": lambda v: v.position[0], "y": lambda v: v.position[1], "vx": lambda v: v.velocity[0],
            "vy": lambda v: v.velocity[1], "heading": lambda v: v.heading, "cos_h": lambda v: v.direction[0], "sin_h": lambda v: v.direction[1]}


def observe(self):
    """The same table in numpy instead of pandas, for the features above and a fixed range."""
    road, me = self.env.road, self.observer_vehicle
    if not road or not self.absolute or (self.normalize and not self.features_range) or not all(f in FEATURES for f in self.features):
        return ORIGINAL["observe"](self)
    others = road.close_objects_to(me, self.env.PERCEPTION_DISTANCE, count=self.vehicles_count - 1, see_behind=self.see_behind,
                                   sort=self.order == "sorted", vehicles_only=not self.include_obstacles)
    seen = [me, *others[-self.vehicles_count + 1:]]
    if any(type(v).to_dict is not Vehicle.to_dict for v in seen):
        return ORIGINAL["observe"](self)
    obs = np.zeros((max(self.vehicles_count, len(seen)), len(self.features)))
    for k, f in enumerate(self.features):
        col = np.array([FEATURES[f](v) for v in seen], float)
        if self.normalize and f in self.features_range:
            low, high = self.features_range[f]
            col = utils.lmap(col, [low, high], [-1, 1])
            if self.clip:
                col = np.clip(col, -1, 1)
        obs[:len(seen), k] = col
    if self.order == "shuffled":
        self.env.np_random.shuffle(obs[1:])
    return obs.astype(self.space().dtype)


PATCHES = ((RoadNetwork, add_lane), (RoadNetwork, get_closest_lane_index), (RoadObject, _is_colliding),
           (RegulatedRoad, enforce_road_rules), (ControlledVehicle, steering_control),
           (ControlledVehicle, act), (KinematicObservation, observe))


def install(force: bool = False) -> None:
    # On Linux only on request (MAPS_FAST_SIM=1) until the check on the cluster's processors has passed: its clones pull this branch by themselves.
    if ORIGINAL or not force and os.environ.get("MAPS_FAST_SIM", "1" if sys.platform == "darwin" else "0") == "0":
        return
    for cls, f in PATCHES:
        ORIGINAL[f.__name__] = getattr(cls, f.__name__)
        setattr(cls, f.__name__, f)


def uninstall() -> None:
    for cls, f in PATCHES:
        if f.__name__ in ORIGINAL:
            setattr(cls, f.__name__, ORIGINAL.pop(f.__name__))
