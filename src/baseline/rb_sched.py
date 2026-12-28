"""
Hand-built traffic scheduler for the roundabout (layouts RB8 / RB10 / RB12 families): the
roundabout counterpart of src/baseline/fcfs.py, used the same two ways: as an eval-only rule
(reference row) and as q_both's training-time teacher (--aux-target sched / both: the go/yield
call it makes for car i is the target of the aux head on z_i; never used when acting).

Same information as the Master (positions and velocities of all cars in the global state; no
routes or turn intents) and the same 0 = SLOWER / 1 = FASTER actions.

Geometry (highwayenv/roads.py): one-lane ring of radius R = 40 m around the origin; arm a
(a = 0..3) meets the ring at the merge point M_a = R (cos 90(a+1) deg, sin 90(a+1) deg); traffic
on the ring moves with angular direction RING_DIR (clockwise, angle decreasing). The conflict
resource is the merge zone around each M_a: an entering car occupies M_a when it enters; a car
on the ring occupies every merge point it passes. Exits are not observable, so a car on the
ring, or one granted entry, is assumed to pass all three following merge points (the
intersection rule's "every path sweeps the whole box").

Per decision step (1 Hz), receding horizon:
  1. cars on the ring: GO (never slow on the ring); each reserves its predicted passages of the
     merge points ahead of it (constant current speed, at most 3 quarter arcs);
  2. approaching cars, first-come-first-served (granted cars first, then by GO-plan entry time):
     GRANTED (GO) iff its GO-plan occupancy of its own merge zone does not overlap (closer than
     ``margin`` s) any reservation of that zone; a granted car also reserves its sweep of the
     next three merge points. Otherwise YIELD (SLOWER), with a soft reservation of its zone
     [YIELD entry, CRAWL exit];
  3. same-lane overrides of fcfs.py (follow / rear), on approach spurs and on the ring.
Parameters: ``margin`` (s) and ``zone`` (m, half-length of a merge zone along the path).
"""
from __future__ import annotations

import math

import numpy as np

from src.baseline.common import N_CTRL, N_SLOTS
from src.baseline.fcfs import CAR_LEN, V_MIN, decode, lane_overrides, overlaps, rollout_times

R_RING = 40.0
RING_DIR = -1.0          # angle decreases along the ring (highwayenv/roads.py arcs ir{i} -> ir{i-1})
QUARTER = math.pi / 2
# Speed management: the ring (radius 40 m) cannot be driven at the 30 m/s cap (cars drift off the
# arc into the approach and exit spurs), so cars on the ring, or within ``slow_zone`` m of it, are
# held near ``v_ring`` (SLOWER whenever faster than it).


def merge_angle(a: int) -> float:
    return QUARTER * (a + 1)


def arm_of_position(p) -> int:
    """Approach arm a of a car on its approach spur (spur a lies along angle 90(a+1) deg)."""
    return int(np.round(math.atan2(p[1], p[0]) / QUARTER - 1)) % 4


def on_ring(p, v) -> bool:
    r = float(np.hypot(*p))
    return r <= R_RING + 2.5 and r >= R_RING - 4.0 and abs(float(np.dot(p, v))) < 0.5 * r * max(np.hypot(*v), 1e-6)


def ahead_angle(theta: float, target: float) -> float:
    """Angle still to travel (>= 0) from theta to target along RING_DIR."""
    d = (target - theta) * RING_DIR
    return d % (2 * math.pi)


class RoundaboutReservationPolicy:
    def __init__(self, margin: float = 0.5, zone: float = 6.0, follow_gap: float = 15.0, rear_gap: float = 25.0,
                 v_ring: float = 0.0, slow_zone: float = 25.0, commit: float = 0.0, headway: float = 1.5,
                 **_ignored):
        self.margin, self.zone, self.follow_gap, self.rear_gap = float(margin), float(zone), follow_gap, rear_gap
        self.v_ring, self.slow_zone, self.commit = float(v_ring), float(slow_zone), float(commit)
        self.headway = float(headway)
        self.episode_reset()

    def episode_reset(self):
        self.granted: list[int] = []
        self.last_decision: dict = {}

    def _sweep(self, theta0: float, t0: float, speed: float, first_arm_excluded: int | None) -> list:
        """Reservations (interval, arm) of the next merge points passed from angle theta0 at time t0."""
        out, speed = [], max(speed, V_MIN)
        for a in range(4):
            if a == first_arm_excluded:
                continue
            d = ahead_angle(theta0, merge_angle(a)) * R_RING
            if d > 3 * QUARTER * R_RING + 1e-6:
                continue
            t = t0 + d / speed
            out.append(((t - self.zone / speed, t + (self.zone + CAR_LEN) / speed), a))
        return out

    def decide(self, gs, active):
        p, v, present = decode(gs)
        m, z = self.margin, self.zone
        table: list[tuple[tuple[float, float], int]] = []
        acts = [1] * N_CTRL
        state, pending = {}, []
        for i in range(N_SLOTS):
            if not present[i] or (i < N_CTRL and not bool(active[i])):
                if i < N_CTRL:
                    state[i] = "gone"
                continue
            speed = float(np.hypot(*v[i]))
            if on_ring(p[i], v[i]):
                if i < N_CTRL:
                    state[i] = "ring"
                table += self._sweep(math.atan2(p[i][1], p[i][0]), 0.0, (min(speed, self.v_ring) if self.v_ring else speed), None)
            elif float(np.dot(p[i], v[i])) < 0:
                if i < N_CTRL:
                    pending.append(i)
            elif i < N_CTRL:
                state[i] = "past"
        arm = {i: arm_of_position(p[i]) for i in pending}

        def go_iv(i, plan="go"):
            d_in = max(float(np.hypot(*p[i])) - R_RING - z, 0.0)
            cmds = {"go": lambda k: +1, "yield": lambda k: -1 if k == 0 else +1, "crawl": lambda k: -1}[plan]
            return rollout_times(d_in, d_in + 2 * z + CAR_LEN, float(np.hypot(*v[i])), cmds)

        gi = {i: go_iv(i) for i in pending}

        def clash(iv, a):
            return any(aa == a and overlaps(iv, t, m) for t, aa in table)

        ring_table = list(table)

        def clash_ring(iv, a):
            return any(aa == a and overlaps(iv, t, m) for t, aa in ring_table)

        # cars on the ring have priority (the road's own rule): revoke a grant that now clashes with
        # one, unless the car is already too close to the ring to give way
        self.granted = [i for i in self.granted if i in pending and
                        (float(np.hypot(*p[i])) - R_RING < self.commit or not clash_ring(gi[i], arm[i]))]
        order = list(self.granted) + sorted((i for i in pending if i not in self.granted), key=lambda i: (gi[i][0], i))
        for i in order:
            a = arm[i]
            committed = float(np.hypot(*p[i])) - R_RING < self.commit   # too close to stop: go
            if i in self.granted or committed or not clash(gi[i], a):
                if i not in self.granted:
                    self.granted.append(i)
                table.append((gi[i], a))
                speed_ring = max(min(float(np.hypot(*v[i])), self.v_ring or 1e9), V_MIN)
                table += self._sweep(merge_angle(a), gi[i][0], speed_ring, a)
                state[i] = "granted"
            else:
                acts[i] = 0
                table.append(((go_iv(i, "yield")[0], go_iv(i, "crawl")[1]), a))
                state[i] = "yield"
        for i in range(N_CTRL):   # speed management on and near the ring
            if state.get(i) in ("ring", "granted", "yield"):
                near = state[i] == "ring" or float(np.hypot(*p[i])) - R_RING < self.slow_zone
                if self.v_ring and near and float(np.hypot(*v[i])) > self.v_ring:
                    acts[i] = 0
        # same-path following (the roads' own yield rule brakes cars at the ring entry, so rear-end
        # crashes on the approach spurs and on the ring are the main failure of always-go): a car
        # slows when a car ahead on its path is within CAR_LEN + max(8 m, headway * speed) and not faster.
        pos = {}
        for j in range(N_SLOTS):
            if not present[j] or (j < N_CTRL and state.get(j) == "gone"):
                continue
            if on_ring(p[j], v[j]):
                pos[j] = ("ring", ahead_angle(merge_angle(0), math.atan2(p[j][1], p[j][0])) * R_RING)
            elif float(np.dot(p[j], v[j])) < 0:
                pos[j] = (("arm", arm_of_position(p[j])), -float(np.hypot(*p[j])))
        L = 2 * math.pi * R_RING
        for i in range(N_CTRL):
            if i not in pos or state.get(i) == "gone":
                continue
            si = float(np.hypot(*v[i]))
            need = CAR_LEN + max(8.0, self.headway * si)
            for j, (kj, xj) in pos.items():
                if j == i:
                    continue
                ki, xi = pos[i]
                if ki == "ring" and kj == "ring":
                    gap = (xj - xi) % L
                elif ki == kj:
                    gap = xj - xi
                else:
                    continue
                if 0 < gap - CAR_LEN < need and float(np.hypot(*v[j])) <= si + 0.5:
                    acts[i] = 0
                    break
        self.last_decision = {"state": state, "table": table}
        return acts

    def greedy_act(self, gs, ctrl, active):
        return self.decide(gs, active)

    act = greedy_act

    def eval_mode(self):
        pass

    def param_counts(self) -> dict:
        return {"execution": 0}


def make_scheduler(margin: float = 0.25, box: float = 11.0, **kw):
    """The hand-built scheduler for this process's road (MAPS_ROAD, scenario_registry.layout_env_vars):
    fcfs.FCFSReservationPolicy(margin, box) on the intersection, RoundaboutReservationPolicy(margin,
    zone) on the roundabout (``box`` is read as the merge-zone half-length there),
    di_sched.DoubleIntersectionPolicy(margin, box) (one FCFS box per junction) on the double intersection."""
    import os
    road = os.environ.get("MAPS_ROAD", "intersection")
    if road == "roundabout":
        return RoundaboutReservationPolicy(margin=margin, zone=kw.pop("zone", box), **kw)
    if road == "double":
        from src.baseline.di_sched import DoubleIntersectionPolicy
        return DoubleIntersectionPolicy(margin=margin, box=box, **kw)
    if road == "grid":
        from src.baseline.di_sched import GridPolicy
        return GridPolicy(margin=margin, **kw)
    from src.baseline.fcfs import FCFSReservationPolicy
    return FCFSReservationPolicy(margin=margin, box=box, **kw)
