"""
E5 rule baseline (a): AIM-style first-come-first-served reservation manager.

Centralised intersection manager in the spirit of AIM (Dresner & Stone, 2008), reduced to
what this environment allows. It observes exactly the Master's global state (the 25-D
``gs``: controlled slots 0..N_CTRL-1 in fixed order, then background cars by distance to the
centre; [x, y, vx, vy] normalised by the env's Kinematics features_range, x,y in [-100, 100] m,
vx,vy in [-20, 20] m/s; intersection centre = origin). It does NOT see routes / turn intents,
the hidden background shift h of SCH (only its effect on background positions, as the Master
does), the controllers' internal target speeds, or anything else of the simulator.

Action per controlled car: 0 = SLOWER (target speed -5 m/s, floor 5 m/s: a car can never
stop), 1 = FASTER (target +5 m/s, cap 30 m/s); highwayenv/CustomControlledVehicle.py.

Conflict zone. One square tile |x|, |y| <= B around the centre (AIM with a single tile:
turn intents are not observable, so every path is assumed to sweep the whole box, length
2B + car length). Two cars conflict iff they come from different approach arms and their
box-occupancy intervals overlap by less than ``margin`` seconds of separation. Cars on the
same arm are handled by the follow / rear rules below, not by the reservation table.

Occupancy prediction (per car, from its current position / velocity only):
  * background cars (do not obey any rule; constant velocity, straight line, see
    IntersectionEnv._make_vehicles): exact ray-box intersection of their straight path;
  * controlled cars: 1-D rollout along the approach of the speed controller
    (ControlledVehicle.speed_control: dv/dt = (target - v) / 0.6 s, target changed by +-5 m/s
    once per 1 s decision, current target ~ round(v / 5) * 5), from distance-to-box-edge
    d = max(|x|, |y|) - B; enter when d is covered, leave after another 2B + 5 m.
    Plans: GO = FASTER every step; YIELD = SLOWER now, FASTER afterwards (earliest entry if
    it yields now) and CRAWL = SLOWER every step (latest exit).

Manager, every decision step (1 Hz), receding horizon:
  1. reservation table := background cars' intervals (immovable, highest priority);
  2. controlled cars that are inside the box or past it: GO (never slow inside the box);
     cars inside the box reserve their remaining occupancy;
  3. the remaining approaching controlled cars are processed first-come-first-served:
     already-granted cars first (in grant order), then by GO-plan entry time (ties by slot);
     a car is GRANTED (GO, reservation = GO interval) iff its GO interval does not conflict
     with any interval already in the table; once granted it keeps its grant unless a
     background car's interval conflicts (background has absolute priority). A car without a
     grant YIELDS (SLOWER) and puts a soft reservation [YIELD entry, CRAWL exit] in the table,
     because it cannot stop and will cross the box anyway.
  4. safety overrides (same lane = same arm, lateral offset < 3 m): FOLLOW: a car with a
     slower vehicle ahead within ``follow_gap`` m goes SLOWER; REAR: a car that would go
     SLOWER while a faster vehicle is closing from behind within ``rear_gap`` m goes FASTER
     (background cars never brake; diag_fcfs.py rule). FOLLOW takes precedence.

Parameters: ``margin`` (s) and ``box`` B (m) are tuned once on SC eval_val (E5 prereg,
docs/reports/2026-12-04/e5/E5_PREREG.md); follow_gap 15 m and rear_gap 25 m are fixed.
"""

from __future__ import annotations

import math

import numpy as np

from src.baseline.common import N_CTRL, N_SLOTS

import os
# Observation clip (features_range) of this process: legacy 100 m / 20 m/s, wide layouts 150-200 / 30.
POS_SCALE = float(os.environ.get("MAPS_POS_RANGE", "100"))
VEL_SCALE = float(os.environ.get("MAPS_VEL_RANGE", "20"))
CAR_LEN = 5.0
TAU = 0.6           # ControlledVehicle: KP_A = 1 / 0.6
V_MIN, V_MAX, DV = 5.0, 30.0, 5.0
HORIZON = 60.0      # s, longer than the 50 s episode


# ── geometry / prediction helpers (pure functions; tested in tests/test_e5_rules.py) ─────────

def decode(gs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """gs (N_SLOTS*5,) -> positions (N,2) m, velocities (N,2) m/s, present (N,) bool."""
    slots = np.asarray(gs, np.float64).reshape(N_SLOTS, -1)[:, :4]
    present = np.any(slots != 0, axis=1)
    return slots[:, :2] * POS_SCALE, slots[:, 2:4] * VEL_SCALE, present


def arm_of(vec) -> int:
    """Quadrant arm 0..3 of a direction (0 = +x, 1 = +y, 2 = -x, 3 = -y)."""
    return int(np.round(math.atan2(vec[1], vec[0]) / (math.pi / 2))) % 4


def in_box(p, box: float) -> bool:
    return max(abs(p[0]), abs(p[1])) <= box


def approaching(p, v) -> bool:
    return float(np.dot(p, v)) < 0


def ray_box_interval(p, v, box: float, length: float = CAR_LEN) -> tuple[float, float] | None:
    """Occupancy [t_in, t_out] of the box |x|,|y| <= box by a car moving straight at constant v
    (front enters at t_in, rear leaves at t_out = exit of the front + length / speed).
    None if the path misses the box or the car has already left it."""
    speed = float(np.hypot(*v))
    if speed < 1e-6:
        return (0.0, HORIZON) if in_box(p, box) else None
    t0, t1 = -math.inf, math.inf
    for k in range(2):
        if abs(v[k]) < 1e-9:
            if abs(p[k]) > box:
                return None
            continue
        a, b = (-box - p[k]) / v[k], (box - p[k]) / v[k]
        t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
    if t0 > t1:
        return None
    t1 += length / speed
    if t1 < 0:
        return None
    return max(t0, 0.0), t1


def rollout_times(d_in: float, d_out: float, v0: float, cmds, v_max: float = V_MAX) -> tuple[float, float]:
    """Times at which a controlled car covering distance d_in (to the box edge) and d_out
    (to having cleared it) gets there, under the speed controller and a command sequence
    ``cmds(k) -> +1 / -1`` for decision step k (1 s each)."""
    target = min(v_max, max(V_MIN, round(v0 / DV) * DV))
    v, s, t, dt = float(v0), 0.0, 0.0, 0.1
    t_in = 0.0 if d_in <= 0 else None
    k = 0
    while t < HORIZON:
        target = min(v_max, max(V_MIN, target + DV * cmds(k)))
        for _ in range(10):
            v += (target - v) / TAU * dt
            s += v * dt
            t += dt
            if t_in is None and s >= d_in:
                t_in = t
            if s >= d_out:
                return (t_in if t_in is not None else t), t
        k += 1
    return (t_in if t_in is not None else HORIZON), HORIZON


def plan_interval(p, v, box: float, plan: str, v_max: float = V_MAX) -> tuple[float, float]:
    """Box occupancy of an approaching controlled car under plan 'go' | 'yield' | 'crawl'."""
    d_edge = max(abs(p[0]), abs(p[1])) - box
    d_out = max(d_edge, 0.0) + 2 * box + CAR_LEN
    cmds = {"go": lambda k: +1, "yield": lambda k: -1 if k == 0 else +1, "crawl": lambda k: -1}[plan]
    return rollout_times(max(d_edge, 0.0), d_out, float(np.hypot(*v)), cmds, v_max)


def inside_interval(p, v, box: float, v_floor: float = V_MIN) -> tuple[float, float]:
    """Remaining occupancy of a controlled car already inside the box (straight-line estimate
    along its heading at current speed, GO afterwards; speed floored at ``v_floor``)."""
    speed = max(float(np.hypot(*v)), v_floor)
    along = float(np.dot(p, v)) / speed          # signed position along the heading
    rem = max(0.0, box - along) + CAR_LEN
    return 0.0, rem / speed


def overlaps(a, b, margin: float) -> bool:
    """Intervals conflict iff they are closer than ``margin`` seconds."""
    return a[0] < b[1] + margin and b[0] < a[1] + margin


def same_lane(p_i, v_i, p_j) -> tuple[bool, float]:
    """(j in i's lane, signed gap along i's heading: >0 ahead)."""
    speed = float(np.hypot(*v_i))
    if speed < 1e-6:
        return False, 0.0
    u = np.asarray(v_i) / speed
    rel = np.asarray(p_j) - np.asarray(p_i)
    lat = abs(u[0] * rel[1] - u[1] * rel[0])
    return lat < 3.0, float(rel @ u)


def lane_overrides(i: int, p, v, present, follow_gap: float, rear_gap: float) -> tuple[bool, bool]:
    """(must_slow, must_go) for controlled car i from same-lane neighbours."""
    must_slow = must_go = False
    si = float(np.hypot(*v[i]))
    for j in range(len(p)):
        if j == i or not present[j]:
            continue
        sj_vec = v[j]
        lane, gap = same_lane(p[i], v[i], p[j])
        if not lane:
            continue
        # moving in the same direction (not an oncoming / crossing car that happens to align)
        if float(np.dot(v[i], sj_vec)) <= 0:
            continue
        sj = float(np.hypot(*sj_vec))
        if 0 < gap < follow_gap + CAR_LEN and sj < si:
            must_slow = True
        if -rear_gap - CAR_LEN < gap < 0 and sj > si - 0.5:
            must_go = True
    return must_slow, must_go


# ── policy ────────────────────────────────────────────────────────────────────

class FCFSReservationPolicy:
    uncontrolled = frozenset()   # cars known not to obey (evaluation only, src/baseline/disturb.py); empty = the original rule

    def __init__(self, margin: float = 0.5, box: float = 11.0, follow_gap: float = 15.0, rear_gap: float = 25.0,
                 inside_v_floor: float = V_MIN, v_max: float = V_MAX):
        self.margin, self.box, self.follow_gap, self.rear_gap = float(margin), float(box), follow_gap, rear_gap
        self.inside_v_floor = float(inside_v_floor)   # default V_MIN = the original rule
        self.v_max = float(v_max)                     # speed cap assumed by the GO plan (default: no cap)
        self.episode_reset()

    def episode_reset(self):
        self.granted: list[int] = []          # grant order
        self.arm: dict[int, int] = {}         # remembered approach arm per controlled slot
        self.last_decision: dict = {}

    def decide(self, gs, active):
        p, v, present = decode(gs)
        B, m = self.box, self.margin
        table: list[tuple[tuple[float, float], int, str]] = []   # (interval, arm, who)
        # 1. background reservations
        for j in range(N_CTRL, N_SLOTS):
            if not present[j]:
                continue
            iv = ray_box_interval(p[j], v[j], B)
            if iv is not None:
                table.append((iv, arm_of(-v[j]), f"bg{j}"))
        acts = [1] * N_CTRL
        state = {}
        pending = []
        for i in range(N_CTRL):
            if not (bool(active[i]) and present[i]):
                state[i] = "gone"
                continue
            if in_box(p[i], B):
                state[i] = "inside"
                table.append((inside_interval(p[i], v[i], B, self.inside_v_floor), self.arm.get(i, -1), f"c{i}"))
            elif not approaching(p[i], v[i]):
                state[i] = "past"
            else:
                self.arm[i] = arm_of(p[i])
                if i in self.uncontrolled:   # like a background car: its predicted crossing cannot be moved
                    state[i] = "uncontrolled"
                    table.append((plan_interval(p[i], v[i], B, "go", self.v_max), self.arm[i], f"u{i}"))
                    continue
                pending.append(i)
        bg_table = list(table)
        go_iv = {i: plan_interval(p[i], v[i], B, "go", self.v_max) for i in pending}

        def clash(iv, arm, tab):
            return any(overlaps(iv, t, m) and (a != arm or a == -1) for t, a, _ in tab)

        # revoke grants that now clash with a background car (absolute priority)
        self.granted = [i for i in self.granted if i in pending and not clash(go_iv[i], self.arm[i], bg_table)]
        order = list(self.granted) + sorted((i for i in pending if i not in self.granted),
                                            key=lambda i: (go_iv[i][0], i))
        for i in order:
            if i in self.granted or not clash(go_iv[i], self.arm[i], table):
                if i not in self.granted:
                    self.granted.append(i)
                table.append((go_iv[i], self.arm[i], f"c{i}"))
                state[i] = "granted"
            else:
                acts[i] = 0
                soft = (plan_interval(p[i], v[i], B, "yield", self.v_max)[0],
                        plan_interval(p[i], v[i], B, "crawl", self.v_max)[1])
                table.append((soft, self.arm[i], f"c{i}~"))
                state[i] = "yield"
        # 4. same-lane safety overrides
        for i in range(N_CTRL):
            if state[i] == "gone":
                continue
            must_slow, must_go = lane_overrides(i, p, v, present, self.follow_gap, self.rear_gap)
            if must_slow:
                acts[i] = 0
            elif must_go and acts[i] == 0:
                acts[i] = 1
        self.last_decision = {"state": state, "table": table}
        return acts

    def greedy_act(self, gs, ctrl, active):
        return self.decide(gs, active)

    act = greedy_act

    def eval_mode(self):
        pass

    def param_counts(self) -> dict:
        return {"execution": 0}
