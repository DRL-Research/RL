"""
Team-reward aggregation for the single-Master path (runbook WP-F / N0.10).

Modes (``--master-reward``):
  step_min    min over still-active vehicles of the per-step reward. This is
              what the env returned so far and what Eq. 6 of the submission
              describes; it is NOT a maximin over vehicle outcomes.
  mean        mean over still-active vehicles of the per-step reward.
  return_min  true maximin: r_t = m_t − m_{t−1} with m_t = min_i G_i(t), where
              G_i(t) is vehicle i's partial return (frozen once it terminates).
              Hence Σ_t r_t = min_i G_i exactly.
  softmin     same differencing on −(1/β)·log Σ_i exp(−β G_i(t))  (→ return_min as β→∞).
  cvar        same differencing on the mean of the worst ⌈α·n⌉ partial returns.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

MODES = ("step_min", "mean", "return_min", "softmin", "cvar")


def aggregate_returns(G: Sequence[float], mode: str, beta: float = 0.05, alpha: float = 0.34) -> float:
    g = np.asarray(G, dtype=np.float64)
    if mode == "return_min":
        return float(g.min())
    if mode == "softmin":
        z = -beta * g
        zmax = z.max()
        return float(-(zmax + math.log(np.exp(z - zmax).sum())) / beta)
    if mode == "cvar":
        k = max(1, math.ceil(alpha * len(g)))
        return float(np.sort(g)[:k].mean())
    raise ValueError(mode)


class TeamReward:
    """Stateful per-episode aggregator. Call ``step`` once per env step."""

    def __init__(self, mode: str, n: int, beta: float = 0.05, alpha: float = 0.34):
        if mode not in MODES:
            raise ValueError(f"unknown master reward mode {mode!r}; choose from {MODES}")
        self.mode, self.beta, self.alpha = mode, beta, alpha
        self.G = np.zeros(n, dtype=np.float64)
        self.prev = aggregate_returns(self.G, mode, beta, alpha) if mode in ("return_min", "softmin", "cvar") else 0.0

    def step(self, per_vehicle: Sequence[float], active: Sequence[bool], env_reward: float) -> float:
        """
        per_vehicle: this step's reward of every controlled vehicle (env ``agents_rewards``).
        active:      True for vehicles that had NOT terminated before this step; only they
                     accumulate (a vehicle's terminal reward counts once).
        env_reward:  the env's own aggregate (used by ``step_min``).
        """
        r = np.asarray(per_vehicle, dtype=np.float64)
        act = np.asarray(active, dtype=bool)
        if self.mode == "step_min":
            return float(env_reward)
        if self.mode == "mean":
            return float(r[act].mean()) if act.any() else 0.0
        self.G[act] += r[act]
        now = aggregate_returns(self.G, self.mode, self.beta, self.alpha)
        out, self.prev = now - self.prev, now
        return float(out)
