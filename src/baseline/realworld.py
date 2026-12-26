"""Realistic conditions while training and testing: sensing noise, unequal car dynamics, cars that nobody controls, and a
channel that delays and loses what the roadside sends. Everything is off unless asked for.

Training (scripts/training/train_baseline.py)
  --train-noise-pos P --train-noise-vel V   every episode draws one level u ~ U[0, 1]; the Master and the Workers read
                                            positions and speeds with Gaussian noise of u P metres and u V m/s
  --train-dyn S                             each car's acceleration gain is scaled by U[1 - S, 1 + S]
  --train-uncontrolled K                    0..K cars per episode follow the IDM rule and ignore the policy
  The channel has its own options (--z-train-latency, --z-train-loss). Nobody is told what was drawn. Expert knowledge is
  used in training only: the scheduler that writes the labels reads the true state and knows the uncontrolled cars, and with
  these options a message is trained towards the right decision for the step in which it is used, not for the step in which
  it was sent (--label-at-use). Uncontrolled cars are left out of the team's value and of the labels.

Testing (scripts/eval_job.py --world mix | mild | noise | dynamics | uncontrolled | delay | loss | no_delay | short | short_wait,
         --world-draw D)
  Every episode draws all of these at once from a generator seeded with the manifest row and D, so all methods and training
  seeds meet the same noise levels, cars, gains, delay and lost steps. A scheduler's commands pass the same channel as MAPS's
  messages; a car that receives nothing keeps the last command it got.
"""
from __future__ import annotations

import os
import random

import numpy as np

from src.baseline.common import N_CTRL, N_SLOTS
from src.baseline.idm import IDMPolicy

WORLD = 20261228
# upper ends of the ranges: noise (m, m/s), dynamics spread, uncontrolled cars, delay (steps), loss rate
LEVELS = {"mix": (2.0, 1.0, 0.5, 2, 2, 0.5), "mild": (1.0, 0.5, 0.25, 1, 1, 0.25)}
# one condition at a time, at the ends of "mix"
LEVELS.update({k: tuple(x if i in on else 0 for i, x in enumerate(LEVELS["mix"]))
               for k, on in {"noise": (0, 1), "dynamics": (2,), "uncontrolled": (3,), "delay": (4,), "loss": (5,)}.items()})
# "mix" with another delay and everything else drawn exactly as in "mix": none at all, or 0 to SHORT simulation frames (1/15 s).
# short: MAPS's cars act on time with the last message that arrived, which is one step old for any delay below a step.
# short_wait: they wait for the new message and act late, as a scheduler's cars do in both.
LEVELS.update({k: LEVELS["mix"] for k in ("no_delay", "short", "short_wait")})
SHORT = 6


class Channel:
    """Which step's message the cars hold at every step, by the same rule as MAPS's (qmix.py): late by a delay fixed for the
    episode, and a lost one leaves the last that arrived. For hammer and copa; off unless --z-train-latency / --z-train-loss."""

    def __init__(self, a: dict):
        self.latency, self.loss = int(a.get("z_train_latency") or 0), float(a.get("z_train_loss") or 0.0)
        self.on, self.ep_latency, self.ep_loss, self.src = self.latency > 0 or self.loss > 0, 0, 0.0, []

    def reset(self) -> None:
        self.src = []
        if self.on:
            self.ep_latency, self.ep_loss = random.randint(0, self.latency), random.uniform(0.0, self.loss)

    def step(self, test=None) -> int:
        """The step whose message is held now. test: (delay, lost steps) of an evaluation; otherwise the training draw."""
        t = len(self.src)
        late, lost = (self.ep_latency, t > 0 and random.random() < self.ep_loss) if test is None else (test[0], t > 0 and bool(test[1][t]))
        self.src.append(self.src[-1] if lost else max(0, t - late))
        return self.src[-1]

    def sources(self, T: int) -> np.ndarray:
        """(T + 1,): the source of each step of a finished episode and of the state after it, delayed as usual but not lost."""
        src = self.src if len(self.src) == T else list(range(T))
        return np.array(src + [max(0, T - self.ep_latency)])


class World:
    """One set of ranges and the conditions drawn for the current episode."""

    def __init__(self, noise_pos=0.0, noise_vel=0.0, dyn=0.0, uncontrolled=0, latency=0, loss=0.0):
        if not 0 <= uncontrolled < N_CTRL or not 0 <= dyn < 1 or not 0 <= loss < 1:
            raise ValueError(f"world: uncontrolled={uncontrolled} dyn={dyn} loss={loss}")
        self.noise_pos, self.noise_vel, self.dyn = float(noise_pos), float(noise_vel), float(dyn)
        self.uncontrolled, self.latency, self.loss = int(uncontrolled), int(latency), float(loss)
        self.idm = IDMPolicy()

    def draw(self, rng, inner) -> None:
        """New conditions for the episode that was just reset."""
        self.rng, self.frange = rng, (inner.config.get("observation") or {}).get("features_range") or {}
        self.level = float(rng.random())
        self.cars = sorted(int(i) for i in rng.permutation(N_CTRL)[:int(rng.integers(0, self.uncontrolled + 1))])
        gains = rng.uniform(1 - self.dyn, 1 + self.dyn, N_CTRL)
        if self.dyn:
            for v, k in zip(inner.controlled_vehicles, gains):
                v.KP_A = type(v).KP_A * float(k)
        self.ep_latency, self.ep_loss = int(rng.integers(0, self.latency + 1)), float(rng.uniform(0, self.loss))
        self.lost = rng.random(400) < self.ep_loss      # by step; more steps than an episode can have
        self.lost[0] = False

    def _noisy(self, x):
        x = np.asarray(x, np.float32)
        if self.noise_pos <= 0 and self.noise_vel <= 0:
            return x
        r = lambda k, d: 2.0 / (self.frange.get(k, (-d, d))[1] - self.frange.get(k, (-d, d))[0])
        sd = self.level * np.array([self.noise_pos * r("x", 100), self.noise_pos * r("y", 100), self.noise_vel * r("vx", 20),
                                    self.noise_vel * r("vy", 20)], np.float32)
        live = np.any(x != 0, axis=-1, keepdims=True)      # rows of cars that are gone stay exactly zero
        return np.clip(x + self.rng.normal(size=x.shape).astype(np.float32) * sd * live, -1.0, 1.0)

    def sense(self, gs, ctrl):
        """What the roadside and the cars read in the true state (independent errors)."""
        rows = np.array(gs, np.float32, copy=True).reshape(N_SLOTS, -1)
        rows[:, :4] = self._noisy(rows[:, :4])
        return rows.reshape(-1), self._noisy(ctrl)

    def override(self, acts, gs, ctrl, active):
        if not self.cars:
            return list(acts)
        idm = [self._drive(i, gs, ctrl, active) for i in self.cars]      # drivers see the road, not our sensors
        out = list(acts)
        for i, a in zip(self.cars, idm):
            out[i] = a
        return out

    def _drive(self, i, gs, ctrl, active):
        """The IDM rule of car i at the junction it comes to next; the rule itself knows one junction, at the origin."""
        if os.environ.get("MAPS_ROAD", "intersection") == "double":
            from src.baseline import di_sched, fcfs
            p, v, present = fcfs.decode(gs)
            k = di_sched.next_box(p[i], v[i], di_sched._centres(), self.idm.box)
            if k >= 0:
                gs = np.array(gs, np.float32, copy=True).reshape(N_SLOTS, -1)
                gs[present, :2] -= (di_sched._centres()[k] / fcfs.POS_SCALE).astype(np.float32)
                gs = gs.reshape(-1)
        return self.idm.greedy_act(gs, ctrl, active)[i]


class TrainingWorld:
    """Stands between run_episode and learner.act, and hands the learner what it could have recorded itself."""

    def __init__(self, world: World, learner, seed: int):
        self.world, self.learner, self.rng, self.inner = world, learner, np.random.default_rng([WORLD, int(seed)]), None

    @staticmethod
    def from_args(a: dict, learner):
        r = {k: a.get(f"train_{k}") or 0 for k in ("noise_pos", "noise_vel", "dyn", "uncontrolled")}
        return TrainingWorld(World(**r), learner, a.get("seed") or 0) if any(r.values()) else None

    def __getstate__(self):      # the simulator is pickled on its own
        return {**self.__dict__, "inner": None}

    def episode_reset(self):
        self.learner.episode_reset()
        self.world.draw(self.rng, self.inner)
        self.gs, self.ctrl = [], []
        base = getattr(self.learner, "_fcfs", None)
        if base is not None:
            getattr(base, "base", base).uncontrolled = frozenset(self.world.cars)

    def act(self, gs, ctrl, active):
        g, c = self.world.sense(gs, ctrl)
        self.gs.append(g)
        self.ctrl.append(c)
        self.learner.label_gs = gs
        acts = self.learner.act(g, c, active)
        self.learner.label_gs = None
        if self.world.cars and getattr(self.learner, "_sched_buf", None):
            self.learner._sched_buf[-1][1][self.world.cars] = False
        return self.world.override(acts, gs, ctrl, active)

    def finish(self, traj: dict) -> dict:
        """The trajectory as sensed, without the uncontrolled cars."""
        last = self.world.sense(traj["next_gs"][-1], traj["next_ctrl"][-1])
        out = dict(traj)
        out["gs"], out["ctrl"] = np.stack(self.gs), np.stack(self.ctrl)
        out["next_gs"], out["next_ctrl"] = np.stack(self.gs[1:] + [last[0]]), np.stack(self.ctrl[1:] + [last[1]])
        for k in ("active", "next_active"):
            out[k] = traj[k].copy()
            out[k][:, self.world.cars] = False
        return out


class TestWorld:
    """Stands between run_episode and a finished policy's greedy_act."""
    __test__ = False      # not a pytest class

    def __init__(self, name: str, draw: int, act_fn, has_master: bool, scheduler: bool):
        self.name, self.draw_id, self.act_fn, self.owner = name, int(draw), act_fn, getattr(act_fn, "__self__", None)
        p, v, dyn, k, lat, loss = LEVELS[name]
        self.world, self.has_master, self.scheduler = World(p, v, dyn, k, lat, loss), has_master, scheduler

    def begin(self, env_seed: int, inner) -> None:
        self.env_seed, self.inner = int(env_seed), inner

    def episode_reset(self) -> None:
        if self.owner is not None and hasattr(self.owner, "episode_reset"):
            self.owner.episode_reset()
        self.world.draw(np.random.default_rng([self.env_seed, WORLD, self.draw_id]), self.inner)
        if self.name in ("no_delay", "short", "short_wait"):
            self._short_delay()
        self.t, self.sent, self.last = 0, [], None
        if self.has_master:
            self.owner.eval_z_latency, self.owner.eval_z_lost = self.world.ep_latency, self.world.lost

    def _short_delay(self) -> None:
        w = self.world
        self.frames = 0 if self.name == "no_delay" else int(
            np.random.default_rng([self.env_seed, WORLD, self.draw_id, SHORT]).integers(0, SHORT + 1))
        w.ep_latency, late = 0, self.scheduler
        if self.has_master and self.frames:
            w.ep_latency, late = int(self.name == "short"), self.name == "short_wait"
        self.inner.config["action_delay_frames"] = self.frames if late else 0
        self.inner.config["action_on_time"] = list(w.cars)      # nobody controls these, so nothing delays them

    def greedy_act(self, gs, ctrl, active):
        w = self.world
        acts = list(self.act_fn(*w.sense(gs, ctrl), active))
        if self.scheduler:
            self.sent.append(acts)
            if not w.lost[self.t]:
                self.last = self.sent[max(0, self.t - w.ep_latency)]
            acts = self.last
        self.t += 1
        return w.override(acts, gs, ctrl, active)

    def settings(self) -> dict:
        return {"world": self.name, "world_draw": self.draw_id, "ranges": list(LEVELS[self.name])}

    def row(self, arrival_step) -> dict:
        w = self.world
        short = {"world_delay_frames": self.frames} if hasattr(self, "frames") else {}
        return {**short, "world_noise": round(w.level, 4), "world_uncontrolled": len(w.cars), "world_latency": w.ep_latency,
                "world_loss": round(w.ep_loss, 4)}
