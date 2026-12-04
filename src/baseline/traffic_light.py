"""
E5 rule baseline (b): fixed-time two-phase traffic light.

Phase 1 = N-S green (arms 1 and 3, |y| > |x|), phase 2 = E-W green (arms 0 and 2), cycle
length ``cycle`` s, N-S green for ``split * cycle`` s, starting with N-S green at the first
decision step of the episode (decision steps are 1 s apart, policy_frequency 1). No sensing
of other cars except for the same-lane safety overrides shared with the FCFS manager.

Per controlled car, every step:
  * inside the box |x|,|y| <= box or past the centre: FASTER (never slow inside the box);
  * approaching: FASTER iff its phase is green now AND its GO-plan box entry time (FCFS
    helper ``plan_interval``) falls before that green ends ("do not enter on red");
    otherwise SLOWER (a car cannot stop: SLOWER is the strongest "stop" it has);
  * FOLLOW / REAR overrides as in src/baseline/fcfs.py (follow_gap 15 m, rear_gap 25 m).
Background cars ignore the light (as in the env).

``cycle`` and ``split`` are tuned once on SC eval_val (<= 9 combos, E5 prereg); box = 11 m
(the env's geometric box: outer_distance = right-turn radius 9 + lane_width/2).
"""

from __future__ import annotations

import numpy as np

from src.baseline.common import N_CTRL
from src.baseline.fcfs import approaching, decode, in_box, lane_overrides, plan_interval


def phase_green(t: float, cycle: float, split: float) -> tuple[int, float]:
    """(green axis: 0 = N-S, 1 = E-W, seconds of green left) at time t (s since reset)."""
    u = t % cycle
    g_ns = split * cycle
    if u < g_ns:
        return 0, g_ns - u
    return 1, cycle - u


def axis_of(p) -> int:
    return 0 if abs(p[1]) > abs(p[0]) else 1


class FixedTimeLightPolicy:
    def __init__(self, cycle: float = 12.0, split: float = 0.5, box: float = 11.0, follow_gap: float = 15.0,
                 rear_gap: float = 25.0):
        self.cycle, self.split, self.box = float(cycle), float(split), float(box)
        self.follow_gap, self.rear_gap = follow_gap, rear_gap
        self.episode_reset()

    def episode_reset(self):
        self.t = 0

    def decide(self, gs, active):
        p, v, present = decode(gs)
        green, left = phase_green(float(self.t), self.cycle, self.split)
        acts = [1] * N_CTRL
        for i in range(N_CTRL):
            if not (bool(active[i]) and present[i]):
                continue
            if in_box(p[i], self.box) or not approaching(p[i], v[i]):
                go = True
            else:
                t_in = plan_interval(p[i], v[i], self.box, "go")[0]
                go = axis_of(p[i]) == green and t_in < left
            acts[i] = 1 if go else 0
            must_slow, must_go = lane_overrides(i, p, v, present, self.follow_gap, self.rear_gap)
            if must_slow:
                acts[i] = 0
            elif must_go and acts[i] == 0:
                acts[i] = 1
        self.t += 1
        return acts

    def greedy_act(self, gs, ctrl, active):
        return self.decide(gs, active)

    act = greedy_act

    def eval_mode(self):
        pass

    def param_counts(self) -> dict:
        return {"execution": 0}
