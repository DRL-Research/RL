"""Evaluation-only disturbances and safety measures for finished policies (scripts/eval_job.py, all flags off by default).

  --uncontrolled K      K controlled cars are driven by the IDM rule (src/baseline/idm.py) instead of the policy. The policy
                        is not told: it sees those cars as before and its message / command to them is ignored.
  --outage-at T         roadside failure: from decision step T on (0-based, T >= 1, so T messages arrive) nothing is received.
                        --outage-mode: hold (keep the last one, the rule of --z-loss-p) | zero (message = 0; Master only) |
                        idm (every car falls back to the IDM rule). A scheduler has commands instead of messages.
  --slot-perm S         the policy reads the cars in another order; its outputs are mapped back to the cars.
  --slot-perm-net S     only the Master network's rows are reordered; the frame of --master-canon stays that of car 0.
  --safety              time to collision, gaps, braking and the colliding pair, read at every simulation frame.

Every random choice (which cars, the random outage step, the order) comes from its own generator seeded with the manifest
row's env_seed, so all methods and training seeds meet the same episode, and no other random stream moves.
"""
from __future__ import annotations

import json

import numpy as np
import torch

from src.baseline.common import N_CTRL, N_SLOTS
from src.baseline.idm import IDMPolicy

CARS, OUTAGE, ORDER = 20261225, 20261226, 20261227     # keys that keep the generators apart
TTC_LIMIT = 1.5      # s
# One SLOWER lowers the target speed by 5 m/s and the speed controller closes 81% of that in the 1 s decision step:
# 4.1 m/s^2 on average over the step. Two or more in a row give 4.8 to 5. Hard braking is therefore set at 4.5 (mean over one
# decision step, about 0.46 g): sustained braking, not the single "yield" that every method uses all the time.
HARD_BRAKE = 4.5     # m/s^2


def uncontrolled_cars(env_seed: int, k: int) -> list[int]:
    """K cars of this episode; the sets are nested (the car for K = 1 is among those for K = 2, ...)."""
    return sorted(int(i) for i in np.random.default_rng([int(env_seed), CARS]).permutation(N_CTRL)[:k])


def outage_step(env_seed: int, at: str, typical: int) -> int:
    """A fixed step, or for 'random' a uniform draw from 1 .. typical - 1."""
    if at != "random":
        return int(at)
    return int(np.random.default_rng([int(env_seed), OUTAGE]).integers(1, typical))


def slot_order(env_seed: int, s: int) -> np.ndarray:
    """order[j] = the car placed in row j."""
    return np.random.default_rng([int(env_seed), ORDER, int(s)]).permutation(N_CTRL)


class PermutedMaster:
    """Master whose controlled-car rows are reordered on the way in and whose per-car messages are put back."""

    def __init__(self, master, per_agent: bool):
        self.master, self.per_agent, self.order = master, per_agent, np.arange(N_CTRL)

    def __call__(self, s):
        x = s.view(s.shape[0], N_SLOTS, -1).clone()
        x[:, :N_CTRL] = x[:, self.order]
        z = self.master(x.view(s.shape[0], -1))
        if not self.per_agent:
            return z
        z = z.view(s.shape[0], N_CTRL, -1)
        out = torch.empty_like(z)
        out[:, self.order] = z
        return out.reshape(s.shape[0], -1)


class Disturbance:
    """Stands between run_episode and a policy's greedy_act."""

    def __init__(self, act_fn, args, has_master: bool = False, scheduler: bool = False, informed: bool = False):
        g = lambda name, default: getattr(args, name, default)
        self.act_fn, self.owner = act_fn, getattr(act_fn, "__self__", None)
        self.k, self.at, self.typical = int(g("uncontrolled", 0)), str(g("outage_at", "") or ""), int(g("outage_typical", 0))
        self.mode, self.perm, self.perm_net = g("outage_mode", "hold"), int(g("slot_perm", 0)), int(g("slot_perm_net", 0))
        self.safety, self.has_master, self.scheduler, self.informed = bool(g("safety", False)), has_master, scheduler, informed
        if not 0 <= self.k <= N_CTRL:
            raise SystemExit(f"--uncontrolled {self.k} with {N_CTRL} controlled cars")
        if self.at:
            if not (has_master or scheduler):
                raise SystemExit("--outage-at: this method receives nothing from the roadside")
            if self.mode == "zero" and not has_master:
                raise SystemExit("--outage-mode zero applies to messages; a scheduler has hold and idm")
            if self.at == "random" and self.typical < 2:
                raise SystemExit("--outage-at random needs --outage-typical")
            if self.at != "random" and int(self.at) < 1:
                raise SystemExit("--outage-at must be at least 1: the first message always arrives")
        if informed and (self.perm or not scheduler):
            raise SystemExit("the informed variant is for the scheduler in its own car order")
        if self.perm_net:
            if not has_master:
                raise SystemExit("--slot-perm-net needs a Master")
            self.owner.master = PermutedMaster(self.owner.master, self.owner.per_agent_z)
        self.idm = IDMPolicy()

    @staticmethod
    def requested(args) -> bool:
        return any(getattr(args, a, None) for a in ("uncontrolled", "outage_at", "slot_perm", "slot_perm_net", "safety"))

    def begin(self, env_seed: int, inner) -> None:
        """Called for every manifest row before the episode."""
        self.env_seed, self.inner = int(env_seed), inner
        self.cars = uncontrolled_cars(env_seed, self.k)
        self.t0 = outage_step(env_seed, self.at, self.typical) if self.at else None
        self.order = slot_order(env_seed, self.perm) if self.perm else None

    def episode_reset(self) -> None:
        """Called by run_episode right after the simulator's reset."""
        if self.owner is not None and hasattr(self.owner, "episode_reset"):
            self.owner.episode_reset()
        self.t, self.last, self.lost = 0, None, 0
        if self.has_master and self.mode != "idm":
            self.owner.eval_z_out_from, self.owner.eval_z_out_zero = self.t0, self.mode == "zero"
        if self.perm_net:
            self.owner.master.order = slot_order(self.env_seed, self.perm_net)
        if self.informed:
            self.owner.uncontrolled = set(self.cars)
        self.monitor = SafetyMonitor(self.inner) if self.safety else None

    def _policy(self, gs, ctrl, active):
        if self.order is None:
            return list(self.act_fn(gs, ctrl, active))
        rows = np.array(gs, copy=True).reshape(N_SLOTS, -1)
        rows[:N_CTRL] = rows[self.order]
        a = self.act_fn(rows.reshape(-1), np.asarray(ctrl)[self.order], np.asarray(active)[self.order])
        out = [0] * N_CTRL
        for j, car in enumerate(self.order):
            out[car] = a[j]
        return out

    def greedy_act(self, gs, ctrl, active):
        out = self.t0 is not None and self.t >= self.t0
        self.t += 1
        self.lost += out
        idm = self.idm.greedy_act(gs, ctrl, active) if self.cars or (out and self.mode == "idm") else None
        if out and self.mode == "idm":
            return idm
        if out and self.scheduler:
            acts = list(self.last)
        else:
            acts = self.last = self._policy(gs, ctrl, active)
        return [idm[i] if i in self.cars else a for i, a in enumerate(acts)]

    def settings(self) -> dict:
        return {"uncontrolled": self.k, "informed": self.informed, "outage_at": self.at, "outage_mode": self.mode if self.at else "",
                "slot_perm": self.perm, "slot_perm_net": self.perm_net, "safety": self.safety}

    def row(self, arrival_step) -> dict:
        """Extra columns of episodes.csv."""
        v = self.inner.controlled_vehicles
        obey = [i for i in range(N_CTRL) if i not in self.cars]
        out = {"n_uncontrolled": self.k, "uncontrolled_cars": json.dumps(self.cars),
               # every car that obeys arrived. An episode ends at the first crash, whoever is in it, so a crash between two
               # uncontrolled cars also counts against this; crash_obeying tells the two apart.
               "success_obeying": int(all(arrival_step[i] is not None for i in obey)),
               "crash_obeying": int(any(v[i].crashed for i in obey)),
               "crash_uncontrolled": int(any(v[i].crashed for i in self.cars)),
               "outage_step": self.t0, "messages_lost": int(self.lost)}
        return {**out, **(self.monitor.row() if self.monitor else {})}


# ── safety ──────────────────────────────────────────────────────────────────────────────────────────────────────────────

def pair_ttc(d, v, u, half) -> np.ndarray:
    """Time until two rectangles touch if both keep speed and heading (inf: never; 0: touching). d, v (P, 2): position and
    velocity of b relative to a; u (P, 2, 2): unit headings of a and b; half = (length / 2, width / 2). Separating axes."""
    ax = np.concatenate([u, np.stack([-u[..., 1], u[..., 0]], -1)], 1)            # (P, 4, 2)
    side = np.stack([-u[..., 1], u[..., 0]], -1)
    reach = (np.abs(np.einsum("pac,pbc->pab", ax, u)) * half[0] + np.abs(np.einsum("pac,pbc->pab", ax, side)) * half[1]).sum(-1)
    p, w = np.einsum("pac,pc->pa", ax, d), np.einsum("pac,pc->pa", ax, v)
    still = np.abs(w) < 1e-9
    w = np.where(still, 1.0, w)
    a, b = (-reach - p) / w, (reach - p) / w
    inside = np.abs(p) < reach
    lo = np.where(still, np.where(inside, -np.inf, np.inf), np.minimum(a, b)).max(1)
    hi = np.where(still, np.where(inside, np.inf, -np.inf), np.maximum(a, b)).min(1)
    return np.where((lo < hi) & (hi > 0), np.maximum(lo, 0.0), np.inf)


def pair_gap(pa, ua, pb, ub, half) -> np.ndarray:
    """Distance between two rectangles, 0 if they overlap (a corner of one is always among the closest points)."""
    def corners_to(p, u, q, w):
        c = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]]) * half
        n = np.stack([-u[:, 1], u[:, 0]], -1)
        k = p[:, None] + c[None, :, :1] * u[:, None] + c[None, :, 1:] * n[:, None] - q[:, None]
        m = np.stack([-w[:, 1], w[:, 0]], -1)
        x, y = np.abs(np.einsum("pkc,pc->pk", k, w)) - half[0], np.abs(np.einsum("pkc,pc->pk", k, m)) - half[1]
        return np.hypot(np.maximum(x, 0), np.maximum(y, 0)).min(1)
    gap = np.minimum(corners_to(pa, ua, pb, ub), corners_to(pb, ub, pa, ua))
    touching = pair_ttc(pb - pa, np.zeros_like(pa), np.stack([ua, ub], 1), half) == 0
    return np.where(touching, 0.0, gap)


class SafetyMonitor:
    """Reads the cars after every simulation frame of one episode, up to the first collision. It only reads.

    highway-env's RegulatedRoad has a priority rule of its own: twice a second it sets the target speed of a car to 0 if its
    constant-speed path meets that of a car with priority. This holds for every method. sim_stop_car_steps counts the
    car-steps with such a stop, and hard_brake_car_steps_own leaves them out."""

    def __init__(self, inner):
        self.inner, self.frames = inner, 0
        c = inner.config
        self.per_step = int(c["simulation_frequency"] // c["policy_frequency"])
        self.dt = 1.0 / float(c["policy_frequency"])
        self.cars = list(inner.controlled_vehicles)
        self.half = (self.cars[0].LENGTH / 2, self.cars[0].WIDTH / 2)
        four_way = c.get("road") in (None, "", "intersection")
        self.arm = [int(v.lane_index[0][-1]) if four_way else None for v in self.cars]
        self.min_ttc = self.min_gap = float("inf")
        self.max_brake, self.car_steps, self.hard_steps, self.hard_own, self.pair, self.pair_cars = 0.0, 0, 0, 0, None, []
        self.stopped, self.stop_steps, self.low_frames = set(), 0, 0
        self.speed = [float(v.speed) for v in self.cars]
        self._measure()
        road, step = inner.road, inner.road.step

        def stepped(dt):
            step(dt)
            self._frame()
        road.step = stepped          # on this episode's road object only; the simulator makes a new road at each reset

    def _live(self):
        return [i for i, v in enumerate(self.cars) if not getattr(v, "is_arrived", False)]

    def _pairs(self, idx):
        a, b = np.triu_indices(len(idx), 1)
        p = np.array([self.cars[i].position for i in idx], float)
        h = np.array([self.cars[i].heading for i in idx], float)
        u = np.stack([np.cos(h), np.sin(h)], -1)
        v = u * np.array([self.cars[i].speed for i in idx], float)[:, None]
        return a, b, p, u, v

    def _measure(self):
        idx = self._live()
        if len(idx) < 2:
            return
        a, b, p, u, v = self._pairs(idx)
        self.min_gap = min(self.min_gap, float(pair_gap(p[a], u[a], p[b], u[b], self.half).min()))
        ttc = float(pair_ttc(p[b] - p[a], v[b] - v[a], np.stack([u[a], u[b]], 1), self.half).min())
        self.min_ttc = min(self.min_ttc, ttc)
        self.low_frames += ttc < TTC_LIMIT

    def _frame(self):
        if self.pair is not None:
            return
        self.frames += 1
        crashed = [i for i, v in enumerate(self.cars) if v.crashed]
        if crashed:
            self._collision(crashed)
            self.min_gap = self.min_ttc = 0.0
            return
        self._measure()
        self.stopped |= {i for i, v in enumerate(self.cars) if getattr(v, "is_yielding", False) and v.target_speed == 0}
        if self.frames % self.per_step == 0:
            for i in self._live():
                brake = (self.speed[i] - float(self.cars[i].speed)) / self.dt
                self.max_brake = max(self.max_brake, brake)
                self.car_steps += 1
                self.hard_steps += brake >= HARD_BRAKE
                self.hard_own += brake >= HARD_BRAKE and i not in self.stopped
                self.stop_steps += i in self.stopped
            self.speed, self.stopped = [float(v.speed) for v in self.cars], set()

    def _collision(self, crashed):
        """The closest two of the cars that crashed in the first frame with a crash."""
        if len(crashed) < 2:
            self.pair, self.pair_cars = "unknown", crashed
            return
        a, b, p, u, _ = self._pairs(crashed)
        k = int(np.argmin(np.linalg.norm(p[a] - p[b], axis=1)))
        i, j = crashed[a[k]], crashed[b[k]]
        self.pair_cars, self.pair = [i, j], self.pair_name(i, j)

    def pair_name(self, i, j) -> str:
        turns = "+".join(sorted(str(getattr(self.cars[c], "intent_turn", "unknown")) for c in (i, j)))
        if self.arm[i] is None:
            return turns
        return f"{turns}, " + ("same approach", "side approaches", "opposite approaches", "side approaches")[(self.arm[i] - self.arm[j]) % 4]

    def row(self) -> dict:
        a, b = np.triu_indices(len(self.cars), 1)
        exposure: dict[str, int] = {}
        for i, j in zip(a, b):
            exposure[self.pair_name(i, j)] = exposure.get(self.pair_name(i, j), 0) + 1
        fin = lambda x: round(x, 4) if np.isfinite(x) else None
        return {"ttc_box_min": fin(self.min_ttc), "ttc_below_limit": int(self.min_ttc < TTC_LIMIT),
                "ttc_frames_below": int(self.low_frames), "frames": self.frames, "gap_box_min": fin(self.min_gap),
                "brake_max": round(self.max_brake, 4), "hard_brake_car_steps": int(self.hard_steps),
                "hard_brake_car_steps_own": int(self.hard_own), "sim_stop_car_steps": int(self.stop_steps), "car_steps": self.car_steps,
                "hard_brake": int(self.hard_steps > 0), "crash_pair": self.pair, "crash_pair_cars": json.dumps(self.pair_cars),
                "pair_counts": json.dumps(exposure, sort_keys=True)}
