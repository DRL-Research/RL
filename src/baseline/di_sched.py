"""Hand-built traffic scheduler for the double intersection (road "double", highwayenv/roads.py).

Two junction boxes, centred at (-DOUBLE_HALF_SEP, 0) (junction A) and (+DOUBLE_HALF_SEP, 0)
(junction B). Each box runs its own fcfs.FCFSReservationPolicy on positions taken relative to its
centre. A controlled car is scheduled by its NEXT box: the box it is inside, otherwise the nearest
box it is approaching; a car approaching neither (leaving the road) goes. A box sees only the cars it
schedules (background cars, if any, are offered to every box they approach). After both boxes have
decided, the same-lane following rule of fcfs is applied once more over all cars, so a car never
closes on a car ahead that another box schedules (e.g. on the connector). Finally every car is held
at or below a speed cap (DI_V_CAP), which the boxes' GO / YIELD predictions also assume: a car that
crossed the first junction at full speed could not slow down in time for the second.
"""

from __future__ import annotations

import numpy as np

from src.baseline import fcfs
from src.baseline.fcfs import FCFSReservationPolicy, lane_overrides

N_CTRL, N_SLOTS = fcfs.N_CTRL, fcfs.N_SLOTS
# Tuned 2026-12-17 on DI8RW / DI12RW eval_val (cap x margin in {20, 25, 30} x {0.5, 1.0}, box 11):
# without a cap cars cross the first junction at ~29 m/s and cannot brake for the second one 80 m
# later (DI8RW 0.750); cap 20 m/s + margin 1.0 gives DI8RW 0.969, DI12RW 0.944.
DI_V_CAP = 20.0
DI_MARGIN = 1.0


def _centres():
    from highwayenv.roads import DOUBLE_CENTRES
    return [np.array(DOUBLE_CENTRES["A_"], float), np.array(DOUBLE_CENTRES["B_"], float)]


def next_grid_box(p, v, centres, box: float) -> int:
    """next_box on the grid of one-way lanes: only junctions straight ahead of the car count."""
    speed, best, best_d = float(np.hypot(*v)), -1, np.inf
    for k, c in enumerate(centres):
        rel = c - p
        if fcfs.in_box(rel, box):
            return k
        ahead = float(rel @ v) / max(speed, 1e-6)
        if ahead > 0 and abs(float(rel[0] * v[1] - rel[1] * v[0])) / max(speed, 1e-6) < 6.0 and ahead < best_d:
            best, best_d = k, ahead
    return best


def next_box(p, v, centres, box: float) -> int:
    """Index of the box that schedules a car at p with velocity v; -1 = none (leaving)."""
    for k, c in enumerate(centres):
        if fcfs.in_box(p - c, box):
            return k
    best, best_d = -1, np.inf
    for k, c in enumerate(centres):
        rel = p - c
        if float(np.dot(rel, v)) < 0:
            d = float(np.hypot(*rel))
            if d < best_d:
                best, best_d = k, d
    return best


class DoubleIntersectionPolicy:
    _centres, _next = staticmethod(_centres), staticmethod(next_box)

    def __init__(self, margin: float = 0.5, box: float = 11.0, follow_gap: float = 15.0, rear_gap: float = 25.0,
                 inside_v_floor: float = None, v_cap: float = None):
        import os
        if inside_v_floor is None:
            inside_v_floor = float(os.environ.get("MAPS_DI_VFLOOR", fcfs.V_MIN))
        if v_cap is None:
            v_cap = float(os.environ.get("MAPS_DI_VCAP", DI_V_CAP))
        self.v_cap = float(v_cap)
        self.margin, self.box, self.follow_gap, self.rear_gap = float(margin), float(box), follow_gap, rear_gap
        self.centres = self._centres()
        self.boxes = [FCFSReservationPolicy(margin=margin, box=box, follow_gap=follow_gap, rear_gap=rear_gap,
                                            inside_v_floor=inside_v_floor, v_max=self.v_cap)
                      for _ in self.centres]
        self.episode_reset()

    @property
    def uncontrolled(self):
        """Cars known not to obey (fcfs.FCFSReservationPolicy.uncontrolled), the same for both boxes."""
        return self.boxes[0].uncontrolled

    @uncontrolled.setter
    def uncontrolled(self, cars):
        for b in self.boxes:
            b.uncontrolled = cars

    def episode_reset(self):
        for b in self.boxes:
            b.episode_reset()
        self.last_decision = {}

    def _view(self, gs, keep, centre):
        """gs with only the slots in ``keep`` present, positions relative to ``centre``."""
        g = np.asarray(gs, np.float64).reshape(N_SLOTS, -1).copy()
        for j in range(N_SLOTS):
            if keep[j]:
                g[j, :2] -= centre / fcfs.POS_SCALE
            else:
                g[j, :] = 0.0
        return g.reshape(-1)

    def decide(self, gs, active):
        p, v, present = fcfs.decode(gs)
        nb = [self._next(p[j], v[j], self.centres, self.box) if present[j] else -1 for j in range(N_SLOTS)]
        acts = [1] * N_CTRL
        for k, (c, pol) in enumerate(zip(self.centres, self.boxes)):
            keep = [present[j] and (nb[j] == k if j < N_CTRL else
                                    fcfs.ray_box_interval(p[j] - c, v[j], self.box) is not None)
                    for j in range(N_SLOTS)]
            a = pol.decide(self._view(gs, keep, c), [bool(active[i]) and keep[i] for i in range(N_CTRL)])
            for i in range(N_CTRL):
                if nb[i] == k:
                    acts[i] = a[i]
        for i in range(N_CTRL):
            if not (bool(active[i]) and present[i]):
                continue
            must_slow, _ = lane_overrides(i, p, v, present, self.follow_gap, self.rear_gap)
            if must_slow:
                acts[i] = 0
            # speed cap: never accelerate past v_cap (the GO plans above assume it)
            if acts[i] == 1 and float(np.hypot(*v[i])) > self.v_cap - fcfs.DV / 2:
                acts[i] = 0
        self.last_decision = {"next_box": nb[:N_CTRL],
                              "boxes": [b.last_decision for b in self.boxes]}
        return acts

    def greedy_act(self, gs, ctrl, active):
        return self.decide(gs, active)

    act = greedy_act

    def eval_mode(self):
        pass

    def param_counts(self) -> dict:
        return {"execution": 0}


class GridPolicy(DoubleIntersectionPolicy):
    """The same rule with one box for each of the 16 junctions of the grid of one-way lanes."""
    _next = staticmethod(next_grid_box)

    @staticmethod
    def _centres():
        from highwayenv.roads import GRID_CENTRES
        return [np.array(c, float) for c in GRID_CENTRES]

    def __init__(self, margin: float = 0.5, box: float = 9.0, v_cap: float = None, **kw):
        import os
        super().__init__(margin=margin, box=box, v_cap=float(os.environ.get("MAPS_GRID_VCAP", "15")) if v_cap is None else v_cap, **kw)
