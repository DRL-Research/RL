"""The hand-built scheduler made aware of late commands. Evaluation only.

A command that the roadside sends at step t is stamped for step t + K, and the car carries it out then, not earlier. So every command that arrives within K steps
acts exactly when planned. Before it decides, the scheduler moves the state it reads forward by K steps with the commands that it has already sent (the speed
controller of fcfs.rollout_times, along the current heading) and then applies the unchanged rule to that predicted state. K = 0 is the original scheduler.

The first command acts at once, as for every method in src/baseline/realworld.py. A lost command leaves the last one in force, and the scheduler does not know.
``Delay`` gives the channel that belongs to it: the real delay of an episode, or K if that is longer.
"""
from __future__ import annotations

import numpy as np

from src.baseline import fcfs
from src.baseline.realworld import LEVELS, TestWorld


class DelayAwareScheduler:
    """k: steps to plan ahead. None: the real delay of the episode, told by ``Delay`` (an upper bound, no roadside unit knows it)."""

    def __init__(self, base, k: int | None):
        self.base, self.fixed, self.k = base, k, k or 0
        self.v_max = float(getattr(base, "v_cap", getattr(base, "v_max", fcfs.V_MAX)))

    def episode_reset(self):
        self.base.episode_reset()
        self.sent = []

    def predict(self, gs, active):
        """gs, K steps later. Cars that are gone or that nobody schedules keep their row."""
        t, g = len(self.sent), np.array(gs, np.float64, copy=True).reshape(fcfs.N_SLOTS, -1)
        if self.k == 0 or t == 0:
            return g.reshape(-1)
        p, v, present = fcfs.decode(gs)
        todo = self.sent[max(0, t - self.k):]
        todo = [self.sent[0]] * (self.k - len(todo)) + todo          # the first command stays in force until the second one acts
        for i in np.flatnonzero(present[:fcfs.N_CTRL] & np.asarray(active, bool)):
            s0 = float(np.hypot(*v[i]))
            if s0 < 1e-6:
                continue
            speed, dist, target = s0, 0.0, min(fcfs.V_MAX, max(fcfs.V_MIN, round(s0 / fcfs.DV) * fcfs.DV))
            for a in todo:
                target = min(fcfs.V_MAX, max(fcfs.V_MIN, target + (fcfs.DV if a[i] else -fcfs.DV)))
                for _ in range(10):
                    speed += (target - speed) / fcfs.TAU * 0.1
                    dist += speed * 0.1
            g[i, :2] = (p[i] + v[i] / s0 * dist) / fcfs.POS_SCALE
            g[i, 2:4] = v[i] * speed / s0 / fcfs.VEL_SCALE
        return g.reshape(-1)

    def greedy_act(self, gs, ctrl, active):
        acts = self.base.decide(self.predict(gs, active), active)
        self.sent.append([int(a) for a in acts])
        return acts


def add_levels(top: int = 4) -> None:
    """Test conditions with one delay for all episodes: only@k = nothing but a delay of k steps, mix@k = everything else drawn exactly as in mix."""
    for k in range(top + 1):
        LEVELS[f"only@{k}"] = (0.0, 0.0, 0.0, 0, 0, 0.0)
        LEVELS[f"mix@{k}"] = LEVELS["mix"]


class Delay(TestWorld):
    """TestWorld with the conditions of add_levels, and with the channel of a DelayAwareScheduler if there is one."""
    __test__ = False

    def __init__(self, name, *a, **kw):
        add_levels()
        super().__init__(name, *a, **kw)
        draw, sched = self.world.draw, self.owner if isinstance(self.owner, DelayAwareScheduler) else None

        def new(rng, inner):
            draw(rng, inner)
            if "@" in name:
                self.world.ep_latency = int(name.split("@")[1])
            self.real_latency = self.world.ep_latency
            if sched is not None:
                sched.k = self.real_latency if sched.fixed is None else sched.fixed
                self.world.ep_latency = max(sched.k, self.real_latency)
        self.world.draw = new

    def row(self, arrival_step):
        return {**super().row(arrival_step), "world_latency": self.real_latency}
