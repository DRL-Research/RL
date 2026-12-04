"""
Rule-based reference ("IDM" row): first-come-first-served reservation on the
estimated time of arrival at the conflict zone, computed from the SAME 25-D
global state the Master sees (controlled slots 0-2, background slots 3-4).

Rule, per still-active controlled vehicle i (positions/velocities de-normalised
with the env's Kinematics features_range: x,y ∈ [-100,100] m, vx,vy ∈ [-20,20] m/s;
the intersection centre is the origin):

  d_i   = |p_i|, eta_i = d_i / max(|v_i|, v_min)       (time to the centre)
  approaching_i = <p_i, v_i> < 0                     (still before the centre)
  * GO if i is not approaching (past the centre) or already inside the box d_i < box_radius
    (never stop inside the conflict zone).
  * otherwise YIELD iff some other present vehicle j (controlled or background) is
    approaching, within the look-ahead radius, and is ahead in the FCFS order:
    eta_j < eta_i  (ties within tie_eps broken by slot index, background first),
    and eta_i - eta_j < headway, i.e. the two would occupy the centre within
    `headway` seconds of each other.
  * GO otherwise.

Defaults (--idm-headway 1.5 s, --idm-radius 50 m, --idm-box 10 m, v_min 1 m/s) were
fixed before evaluation; the rule has no learned parameters and needs no training.
"""

from __future__ import annotations

import numpy as np

from src.baseline.common import N_CTRL, N_SLOTS

import os

POS_SCALE = float(os.environ.get("MAPS_POS_RANGE", "100"))
VEL_SCALE = float(os.environ.get("MAPS_VEL_RANGE", "20"))


class IDMPolicy:
    def __init__(self, headway: float = 1.5, radius: float = 50.0, box: float = 10.0, v_min: float = 1.0,
                 tie_eps: float = 0.05):
        self.headway, self.radius, self.box, self.v_min, self.tie_eps = headway, radius, box, v_min, tie_eps

    @classmethod
    def from_args(cls, a: dict) -> "IDMPolicy":
        return cls(headway=float(a.get("idm_headway", 1.5)), radius=float(a.get("idm_radius", 50.0)),
                   box=float(a.get("idm_box", 10.0)))

    def greedy_act(self, gs, ctrl, active):
        slots = np.asarray(gs, np.float32).reshape(N_SLOTS, -1)[:, :4]
        present = np.any(slots != 0, axis=1)
        p = slots[:, :2] * POS_SCALE
        v = slots[:, 2:4] * VEL_SCALE
        d = np.linalg.norm(p, axis=1)
        eta = d / np.maximum(np.linalg.norm(v, axis=1), self.v_min)
        appr = present & (np.einsum("ij,ij->i", p, v) < 0) & (d < self.radius)
        # FCFS priority key: (eta, background-before-controlled, slot index)
        acts = []
        for i in range(N_CTRL):
            if not (active[i] and present[i]) or not appr[i] or d[i] < self.box:
                acts.append(1)
                continue
            yield_ = False
            for j in range(N_SLOTS):
                if j == i or not appr[j]:
                    continue
                gap = eta[i] - eta[j]
                ahead = gap > self.tie_eps or (abs(gap) <= self.tie_eps and (j >= N_CTRL or j < i))
                if ahead and gap < self.headway:
                    yield_ = True
                    break
            acts.append(0 if yield_ else 1)
        return acts

    act = greedy_act

    def eval_mode(self):
        pass

    def param_counts(self) -> dict:
        return {"execution": 0}
