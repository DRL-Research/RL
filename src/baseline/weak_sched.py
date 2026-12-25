"""A scheduler that makes mistakes (--aux-corrupt P): the weak teacher of MAPS's label loss.

``WeakScheduler`` wraps any hand-built scheduler (fcfs, rb_sched, di_sched) and flips go <-> yield for some cars.
What it returns is both the label stored for MAPS while training and an executable policy, so the teacher that
wrote the labels can be driven and scored on its own (scripts/evaluation/2026-12-25-weak-scheduler.py). The wrapped
scheduler replans every step from the true state, i.e. it reacts to its own mistakes but does not foresee them.

mode ``random`` (default)  every ``hold`` steps each car is marked wrong with probability P, independently, and all
    its decisions are flipped until the next draw. The marks do not depend on the state. For P < 0.5 the most likely
    label in any state is therefore still the clean scheduler's: a learner that pools many episodes can average the
    mistakes away, however long they are held.
mode ``fixed``  the mistakes are a fixed function of the situation: a table over (row of the car, distance to the
    centre in ``CELL`` m rings), with a fraction P of the cells wrong, drawn once from the seed. The same situation is
    always labelled wrongly, so averaging does not help and a perfect copy of the teacher makes the same mistakes.
    Seed s names one teacher: the labels of training seed s come from the scheduler scored with seed s.

Only the decisions are corrupted. The arrival-order labels (--aux-target order / both) are computed from the state the
Master already reads and stay clean. They are not decisions, but they do carry the first-come-first-served priority
the scheduler uses, so with --aux-target both the Master gets some clean information about the right order. The strict
test is --aux-target sched --aux-corrupt P, where every label comes from the weak teacher.

Random numbers come from a private generator, drawn from no global stream; it is pickled with the learner (resume).
"""
from __future__ import annotations

import numpy as np

from src.baseline.common import N_CTRL
from src.baseline.fcfs import decode

HOLD = 4                 # steps (1 s each) a random mistake lasts
CELL, N_RINGS = 30.0, 6  # fixed mode: 0-30, 30-60, ..., 150+ m from the centre
MODES = ("random", "fixed")


class WeakScheduler:
    def __init__(self, base, p: float, seed: int = 0, hold: int = HOLD, mode: str = "random"):
        if not 0.0 <= p <= 1.0 or hold < 1 or mode not in MODES:
            raise ValueError(f"weak scheduler: p={p} hold={hold} mode={mode!r}")
        self.base, self.p, self.hold, self.mode = base, float(p), int(hold), mode
        self.rng = np.random.default_rng((0x3EAC, int(seed)))
        if mode == "fixed":
            n = N_CTRL * N_RINGS
            table = np.zeros(n, bool)
            table[self.rng.permutation(n)[: int(round(p * n))]] = True
            self.table = table.reshape(N_CTRL, N_RINGS)
        self.episode_reset()

    def episode_reset(self):
        self.base.episode_reset()
        self.t, self.wrong = 0, np.zeros(N_CTRL, bool)

    def decide(self, gs, active):
        go = np.asarray(self.base.decide(gs, active), int)
        if self.mode == "fixed":
            ring = np.minimum(np.hypot(*decode(gs)[0][:N_CTRL].T) // CELL, N_RINGS - 1).astype(int)
            self.wrong = self.table[np.arange(N_CTRL), ring]
        elif self.t % self.hold == 0:
            self.wrong = self.rng.random(N_CTRL) < self.p
        self.t += 1
        return [int(x) for x in np.where(self.wrong, 1 - go, go)]

    def greedy_act(self, gs, ctrl, active):
        return self.decide(gs, active)

    act = greedy_act

    def eval_mode(self):
        pass

    def param_counts(self) -> dict:
        return {"execution": 0}
