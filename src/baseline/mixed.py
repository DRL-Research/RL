"""Training on several car counts at once (--mix-layouts).

The learner has a fixed number of rows (this process's N_CTRL = N_SLOTS, e.g. 12). Every episode draws one
layout uniformly, plays one of its training configurations with that layout's n cars, and puts the cars in n
random rows; the other rows are all zero and inactive, which is what a car that has crossed looks like. Random
rows matter: with fixed rows the last ones would be empty in every small episode, and a Master that never saw a
car there cannot serve one later (the likely cause of the failed 8 -> 10 / 12 transfer in TX).

The episode loop mirrors common.run_episode; the team reward is the min over the n cars that exist.
"""
from __future__ import annotations

import os
import random
import types

import numpy as np

from src.baseline.common import N_CTRL, N_SLOTS, STATE_DIM, BaselineEnv, env_config_for_layout


class MixedEnv:
    def __init__(self, layouts, a, train_manifest):
        """train_manifest: <root>/<own layout>/<split>_train.csv; the other layouts use the same split file."""
        import pandas as pd
        from src.experiment.scenario_registry import LAYOUT_CARS, layout_env_vars, scenario_set_for_layout
        if N_SLOTS != N_CTRL:
            raise ValueError("--mix-layouts supports layouts without background cars only")
        root, split = os.path.dirname(os.path.dirname(train_manifest)), os.path.basename(train_manifest)
        self.envs = []
        for layout in layouts:
            n, n_bg, _ = LAYOUT_CARS[layout]
            want = layout_env_vars(layout)
            if n > N_CTRL or n_bg or any(os.environ.get(k) != want[k] for k in ("MAPS_POS_RANGE", "MAPS_VEL_RANGE")):
                raise ValueError(f"{layout} does not fit a process with N_CTRL={N_CTRL} and this observation clip")
            cfg = env_config_for_layout(layout, a)
            cfg["scenario_index_pool"] = sorted(set(
                pd.read_csv(os.path.join(root, layout, split))["scenario_index"].astype(int)))
            cfg["scenario_set"] = scenario_set_for_layout(layout)
            env = BaselineEnv(cfg)
            env.view_cfg = types.SimpleNamespace(CARS_AMOUNT=n, MASTER_SEES_BACKGROUND=True, NUM_MASTER_SLOTS=n,
                                                 AGENT_STATE_SIZE=STATE_DIM)
            self.envs.append((n, env))
        self.counts = {}

    def close(self):
        for _, e in self.envs:
            e.close()

    def run_episode(self, act_fn, *, team_mode="return_min", softmin_beta=0.05, cvar_alpha=0.34):
        from src import project_globals
        from src.training.team_reward import TeamReward
        n, env = random.choice(self.envs)
        rows = np.array(random.sample(range(N_CTRL), n))
        self.counts[n] = self.counts.get(n, 0) + 1
        hw, inner = env.highway_env, env.inner
        hw.reset()
        owner = getattr(act_fn, "__self__", None)
        if owner is not None and hasattr(owner, "episode_reset"):
            owner.episode_reset()

        def views():
            g, c, _ = env.views()
            gs, ctrl = np.zeros((N_SLOTS, STATE_DIM + 1), np.float32), np.zeros((N_CTRL, STATE_DIM), np.float32)
            gs[rows], ctrl[rows] = g.reshape(n, STATE_DIM + 1), c
            return gs.reshape(-1), ctrl

        def active_rows():
            act = np.zeros(N_CTRL, dtype=bool)
            act[rows] = [not f for f in project_globals.after_is_arrived_flags[:n]]
            return act

        gs, ctrl = views()
        team = TeamReward(team_mode, n, beta=softmin_beta, alpha=cvar_alpha)
        T = {k: [] for k in ("gs", "ctrl", "act", "active", "team_r", "per_vehicle", "next_gs", "next_ctrl",
                             "next_active")}
        ep_reward, log, crashed, done, truncated = 0.0, [], False, False, False
        while not done and not truncated:
            active = active_rows()
            acts = [int(x) for x in act_fn(gs, ctrl, active)]
            _, reward, done, truncated, step_info = hw.step(tuple(acts[r] for r in rows))
            ep_reward += float(reward)
            log.append(tuple(acts))
            crashed = crashed or (done and any(getattr(v, "crashed", False) for v in inner.controlled_vehicles))
            per = list(step_info.get("agents_rewards") or [float(reward)] * n)[:n]
            full = np.zeros(N_CTRL, np.float32)
            full[rows] = per
            T["gs"].append(gs); T["ctrl"].append(ctrl); T["act"].append(acts); T["active"].append(active)
            T["team_r"].append(team.step(per, active[rows], float(reward))); T["per_vehicle"].append(full)
            gs, ctrl = views()
            T["next_gs"].append(gs); T["next_ctrl"].append(ctrl); T["next_active"].append(active_rows())
        traj = {k: np.asarray(v, dtype=np.int64 if k == "act" else bool if "active" in k else np.float32)
                for k, v in T.items()}
        traj["done"], traj["truncated"] = bool(done), bool(truncated and not done)
        arrived = sum(1 for v in inner.controlled_vehicles if getattr(v, "is_arrived", False))
        info = {"scenario_index": int(getattr(inner, "last_scenario_index", -1)), "static_placed": -1,
                "n_background_observed": 0, "steps": len(log), "truncated": traj["truncated"], "arrived": arrived,
                "team_return": float(sum(T["team_r"])), "n_cars": n}
        return ep_reward, log, len(log), crashed, 100.0 * arrived / n, traj, info
