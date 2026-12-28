"""
Shared env harness for the baselines.

The episode loop below mirrors ``src.training.episode_utils._run_episode_single``
step for step (same reset, same simulator-built views, same ``hw.step`` call with
a tuple of 0/1 actions, same crash / arrival bookkeeping and the same
``TeamReward`` aggregation), so a baseline and MAPS see the identical MDP. Only
the decision rule differs.

Action per controlled vehicle (``highwayenv/custom_action.py``): 0 = SLOWER
(yield), 1 = FASTER (go), applied through ``CustomMultiAgentAction`` as a tuple.
"""

from __future__ import annotations

import os
import random
import subprocess
import types

import numpy as np
import torch
import torch.nn as nn

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))

# Controlled-car count and Master slot count come from the environment (read once at
# import) so the same code trains on SC (3/5, the default), SC4 (4/6) and SC6 (6/6).
# scenario_registry.layout_env_vars(layout) gives the values per layout; the env
# config built from a manifest is checked against them (check_layout_n_ctrl).
_DEFAULT_SLOTS = {3: 5, 4: 6, 6: 6}
N_CTRL = int(os.environ.get("MAPS_N_CTRL", "3"))
N_SLOTS = int(os.environ.get("MAPS_N_SLOTS", str(_DEFAULT_SLOTS.get(N_CTRL, N_CTRL + 2))))
if N_CTRL < 1 or N_SLOTS < N_CTRL:
    raise ValueError(f"MAPS_N_CTRL={N_CTRL} / MAPS_N_SLOTS={N_SLOTS}: need 1 <= N_CTRL <= N_SLOTS")
STATE_DIM = 4
GLOBAL_DIM = N_SLOTS * (STATE_DIM + 1)   # 25 for SC, identical to the MAPS Master input
ENV_ID = "RELintersection-v0"


# ── env ──────────────────────────────────────────────────────────────────────

def check_layout_n_ctrl(layout: str) -> None:
    """Raise if this process's MAPS_N_CTRL / MAPS_N_SLOTS (or observation clip) do not match ``layout``."""
    from src.experiment.scenario_registry import layout_env_vars
    want = layout_env_vars(layout)
    for k, dflt in (("MAPS_POS_RANGE", "100"), ("MAPS_VEL_RANGE", "20")):
        if float(os.environ.get(k, dflt)) != float(want.get(k, dflt)):
            raise RuntimeError(f"layout {layout!r} needs {k}={want.get(k, dflt)} (scenario_registry.layout_env_vars)")
    if int(want["MAPS_N_CTRL"]) != N_CTRL or int(want["MAPS_N_SLOTS"]) != N_SLOTS:
        raise RuntimeError(
            f"layout {layout!r} needs MAPS_N_CTRL={want['MAPS_N_CTRL']} MAPS_N_SLOTS={want['MAPS_N_SLOTS']}, "
            f"but this process has N_CTRL={N_CTRL} N_SLOTS={N_SLOTS}; set the env vars before importing "
            "src.baseline.common (scenario_registry.layout_env_vars)")


def env_config_for_layout(layout: str, a: dict | None = None) -> dict:
    """Env config (rewards from ``a``) for a layout: exp5 for S / SC, make_env_config_n otherwise."""
    from src.experiment import scenarios_config as sc
    from src.experiment.scenario_registry import layout_cars
    a = a or {}
    rk = dict(collision_reward=a.get("collision_reward", -300), arrived_reward=a.get("arrived_reward", 50),
              starvation_reward=a.get("starvation_reward", -5), high_speed_reward=a.get("high_speed_reward", 5))
    from src.experiment.scenario_registry import HIDDEN_BG
    n_ctrl, n_bg, scen_set = layout_cars(layout)
    from src.experiment.scenario_registry import base_layout
    if base_layout(layout) in ("S", "SC", "SCH", "SCR", "SCR_J10", "SCR_J20", "SCI", "SCIS", "SCHI"):
        cfg = sc.make_env_config_exp5(**rk)
    else:
        cfg = sc.make_env_config_n(n_ctrl, n_bg, scen_set, **rk)
    if layout in HIDDEN_BG:
        cfg["hidden_bg"] = dict(HIDDEN_BG[layout])
    from src.experiment.scenario_registry import BG_ROUTES
    if layout in BG_ROUTES:   # hidden-intention layouts (E6 / SCI family), see scenario_registry
        cfg["bg_routes"] = dict(BG_ROUTES[layout])
    if a.get("intent"):       # --intent: announced turns in the Master slots' id field (E6)
        cfg["intent_obs"] = True
    from src.experiment.scenario_registry import ARRIVAL_JITTER
    from src.experiment.scenario_registry import road_for_layout
    if road_for_layout(layout) != "intersection":   # second geometry (RB family): highwayenv/roads.py
        cfg["road"] = road_for_layout(layout)
        # Paths through the 40 m roundabout are about twice as long as through the intersection
        # (approach + arc + exit). 60 steps: always-go crashes on conflict templates and always-yield
        # (5 m/s floor) times out at ~64-68 s, so neither trivial policy solves a selected template.
        from src.experiment.scenario_registry import ROAD_DURATION
        cfg["duration"] = ROAD_DURATION.get(cfg["road"], cfg.get("duration", 50))
    if layout in ARRIVAL_JITTER:   # stochastic-arrival layouts (SCR family), see scenario_registry
        cfg["arrival_jitter"] = dict(ARRIVAL_JITTER[layout])
        # Eval-time robustness shift (C7): MAPS_JITTER_LO / MAPS_JITTER_HI override the layout's range.
        # Unset (every training job) = unchanged.
        for k in ("lo", "hi"):
            v = os.environ.get(f"MAPS_JITTER_{k.upper()}")
            if v:
                cfg["arrival_jitter"][k] = float(v)
    # Eval-time robustness shift: MAPS_DYN_SPREAD varies the cars' acceleration response. Unset = unchanged.
    if os.environ.get("MAPS_DYN_SPREAD"):
        cfg["dyn_spread"] = float(os.environ["MAPS_DYN_SPREAD"])
    return cfg


def env_config_from_args(a: dict, train_manifest: str = "") -> dict:
    if not train_manifest:
        cfg = env_config_for_layout("SC" if N_CTRL == 3 else _default_layout_for_n(), a)
        return cfg
    # Sets scenario_index_pool AND the manifest layout's scenario_set (S / SC / SC4 / SC6),
    # and checks MAPS_N_CTRL against the layout.
    from src.experiment.scenario_registry import apply_train_manifest, manifest_layout
    layout = manifest_layout(train_manifest)
    check_layout_n_ctrl(layout)
    cfg = env_config_for_layout(layout, a)
    apply_train_manifest(cfg, train_manifest)
    return cfg


def _default_layout_for_n() -> str:
    from src.experiment.scenario_registry import LAYOUTS, layout_env_vars
    for name in LAYOUTS:
        if layout_env_vars(name)["MAPS_N_CTRL"] == str(N_CTRL):
            return name
    raise RuntimeError(f"no layout with {N_CTRL} controlled cars")


class BaselineEnv:
    """The MAPS env without the MAPS models: gym.make exactly as ``Driver`` does."""

    def __init__(self, env_config: dict, sees_background: bool = True):
        import gymnasium as gym
        from highwayenv.utils import patch_intersection_env, register_intersection_env
        from src import project_globals

        patch_intersection_env()
        register_intersection_env()
        project_globals.reset_globals()
        self.config = env_config
        self.highway_env = gym.make(ENV_ID, render_mode=None, config=env_config)
        # Duck-typed stand-in for the Experiment fields the MAPS view builders read.
        self.view_cfg = types.SimpleNamespace(
            CARS_AMOUNT=N_CTRL, MASTER_SEES_BACKGROUND=bool(sees_background),
            NUM_MASTER_SLOTS=N_SLOTS, AGENT_STATE_SIZE=STATE_DIM,
        )

    def _get_unwrapped_env(self):  # same contract as Driver._get_unwrapped_env
        env = self.highway_env
        while hasattr(env, "env") and not hasattr(env, "controlled_vehicles"):
            env = env.env
        return env

    @property
    def inner(self):
        return self._get_unwrapped_env()

    def views(self):
        from src.training.episode_utils import _single_master_views
        return _single_master_views(self, self.view_cfg)

    def close(self):
        try:
            self.highway_env.close()
        except Exception:
            pass


def run_episode(env: BaselineEnv, act_fn, *, team_mode: str = "return_min", softmin_beta: float = 0.05,
                cvar_alpha: float = 0.34, obs_noise_pos: float = 0.0, obs_noise_vel: float = 0.0,
                on_step=None):
    """
    One episode. ``act_fn(global_state[25], ctrl_states[3,4], active[3]) -> 3 ints``.

    Returns (env_reward_sum, actions, steps, crashed, arrival_pct, traj, info) where
    ``traj`` holds what learners need (arrays over T steps) and ``info`` has the
    same keys as the MAPS episode info.
    """
    from src import project_globals
    from src.training.episode_utils import _noisy, _sync_arrival_flags_length
    from src.training.team_reward import TeamReward

    hw, inner = env.highway_env, env.inner
    hw.reset()
    _owner = getattr(act_fn, "__self__", None)
    if _owner is not None and hasattr(_owner, "episode_reset"):
        _owner.episode_reset()
    _sync_arrival_flags_length(env.view_cfg)
    frange = (inner.config.get("observation") or {}).get("features_range") or {}
    gs, ctrl, n_bg = env.views()
    noisy = obs_noise_pos > 0 or obs_noise_vel > 0
    noise_cfg = types.SimpleNamespace(OBS_NOISE_POS=obs_noise_pos, OBS_NOISE_VEL=obs_noise_vel)
    team = TeamReward(team_mode, N_CTRL, beta=softmin_beta, alpha=cvar_alpha)

    T = {k: [] for k in ("gs", "ctrl", "act", "active", "team_r", "per_vehicle", "next_gs", "next_ctrl",
                         "next_active")}
    ep_reward, actions_log, steps, crashed = 0.0, [], 0, False
    done = truncated = False
    while not done and not truncated:
        steps += 1
        g_obs, c_obs = gs, ctrl
        if noisy:  # same two independent draws as the MAPS loop (Master slots, then Workers)
            slots = gs.reshape(N_SLOTS, -1).copy()
            slots[:, :4] = _noisy(slots[:, :4], noise_cfg, frange)
            g_obs = slots.reshape(-1)
            c_obs = _noisy(ctrl, noise_cfg, frange)
        arrived_before = list(project_globals.after_is_arrived_flags)
        active = np.array([not f for f in arrived_before[:N_CTRL]], dtype=bool)
        acts = tuple(int(a) for a in act_fn(g_obs, c_obs, active))
        _, reward, done, truncated, step_info = hw.step(acts)
        reward = float(reward)
        ep_reward += reward
        actions_log.append(acts)
        if done and any(getattr(v, "crashed", False) for v in inner.controlled_vehicles):
            crashed = True
        _sync_arrival_flags_length(env.view_cfg)
        per_vehicle = list(step_info.get("agents_rewards") or [reward] * N_CTRL)[:N_CTRL]
        team_r = team.step(per_vehicle, active, reward)

        T["gs"].append(g_obs); T["ctrl"].append(c_obs); T["act"].append(acts); T["active"].append(active)
        T["team_r"].append(team_r); T["per_vehicle"].append(per_vehicle)
        gs, ctrl, _ = env.views()
        T["next_gs"].append(gs); T["next_ctrl"].append(ctrl)
        T["next_active"].append(np.array([not f for f in project_globals.after_is_arrived_flags[:N_CTRL]]))
        if on_step is not None:
            on_step(inner, steps, np.zeros(0, dtype=np.float32), acts, step_info)

    arrived = sum(1 for v in inner.controlled_vehicles if getattr(v, "is_arrived", False))
    traj = {k: np.asarray(v, dtype=np.float32 if k not in ("act", "active", "next_active") else None)
            for k, v in T.items()}
    traj["act"] = traj["act"].astype(np.int64)
    traj["active"] = traj["active"].astype(bool)
    traj["next_active"] = traj["next_active"].astype(bool)
    traj["done"] = bool(done)                       # termination: crash or all arrived (no bootstrap)
    traj["truncated"] = bool(truncated and not done)  # time limit (bootstrapped)
    info = {
        "scenario_index": int(getattr(inner, "last_scenario_index", -1)),
        "static_placed": int(getattr(inner, "last_static_placed", -1)),
        "hidden_h": getattr(inner, "last_hidden", None),
        "bg_routes": getattr(inner, "last_routes", None),
        "n_background_observed": int(n_bg),
        "steps": int(steps),
        "truncated": traj["truncated"],
        "arrived": int(arrived),
        "team_return": float(sum(T["team_r"])),
        "z_packets_lost": 0,
    }
    return ep_reward, actions_log, steps, crashed, 100.0 * arrived / N_CTRL, traj, info


# ── observations ─────────────────────────────────────────────────────────────

POS_SCALE_M = float(os.environ.get("MAPS_POS_RANGE", "100"))   # features_range x, y = [-R, R] m -> [-1, 1]
NBR_FEAT = STATE_DIM + 1   # relative [dx, dy, dvx, dvy] + present bit


def sense_kind(base_kind: str, radius) -> str:
    """Obs kind for --sense-radius: 'local' + R -> 'nbr:R' (R in metres, 'inf' = all cars)."""
    if radius is None:
        return base_kind
    if base_kind != "local":
        raise ValueError(f"--sense-radius applies to own-state methods only (obs kind {base_kind!r})")
    r = float(radius)
    return "nbr:inf" if not np.isfinite(r) else f"nbr:{r:g}"


EGO = "ego/"
EGOF = "egof/"   # ego own state + every other block rotated into the car's own frame


def with_own_obs(kind: str, own_obs) -> str:
    """--own-obs ego: replace the own [x, y, vx, vy] block by rotation-invariant ego features."""
    if own_obs in (None, "abs"):
        return kind
    if own_obs == "egof":
        return EGOF + kind
    if own_obs != "ego":
        raise ValueError(f"own_obs {own_obs!r}")
    return EGO + kind


def ego_features(ctrl: np.ndarray) -> np.ndarray:
    """(N, 4) own states -> (N, 4) [r, v_radial, v_tangential, speed] (same normalised units).

    Rotation-invariant: a car knows how far it is from the centre and how it moves, but not
    which approach it is on, so its own state no longer identifies the scenario config.
    An arrived car (all-zero state) stays all-zero."""
    c = np.asarray(ctrl, dtype=np.float32).reshape(-1, STATE_DIM)
    x, y, vx, vy = c[:, 0], c[:, 1], c[:, 2], c[:, 3]
    r = np.sqrt(x * x + y * y)
    safe = np.maximum(r, 1e-6)
    out = np.stack([r, (x * vx + y * vy) / safe, (x * vy - y * vx) / safe, np.sqrt(vx * vx + vy * vy)], 1)
    out[r < 1e-6, 1:3] = 0.0
    return out.astype(np.float32)


def _to_own_frame(block: np.ndarray, ctrl: np.ndarray) -> np.ndarray:
    """Rotate [x, y, vx, vy] quadruples in block (N, 4k) by -theta_i, theta_i = angle of car i's
    own position about the centre, so the car's own position maps to (r, 0). Under a rotation of
    the whole scene every quadruple and theta_i rotate together, so the result is invariant.
    Rows of an arrived car (own state all-zero) are left as they are (all-zero by construction)."""
    c = np.asarray(ctrl, dtype=np.float32).reshape(-1, STATE_DIM)
    th = np.arctan2(c[:, 1], c[:, 0])
    co, si = np.cos(th)[:, None], np.sin(th)[:, None]
    b = np.asarray(block, dtype=np.float32).reshape(len(c), -1, STATE_DIM).copy()
    for i0 in (0, 2):
        x, y = b[:, :, i0].copy(), b[:, :, i0 + 1].copy()
        b[:, :, i0], b[:, :, i0 + 1] = co * x + si * y, -si * x + co * y
    return b.reshape(len(c), -1)


def canon_k(gs0: np.ndarray) -> int:
    """--master-canon: the quarter-turn k that brings controlled car 0's position at the episode's
    first step onto the +x axis (k = round(angle / 90 deg) mod 4). Fixed for the whole episode."""
    rows = np.asarray(gs0, dtype=np.float32).reshape(N_SLOTS, STATE_DIM + 1)
    present = np.flatnonzero(np.any(rows[:, :STATE_DIM] != 0, axis=1))
    # Row 0 unless it is empty (mixed-fleet training puts cars in random rows, src/baseline/mixed.py).
    x, y = rows[present[0] if len(present) and not np.any(rows[0, :STATE_DIM] != 0) else 0, :2]
    if os.environ.get("MAPS_ROAD") in ("double", "grid"):
        # the double intersection and the grid have only the half-turn symmetry: k in {0, 2}, car 0 onto x >= 0
        return 2 if x < 0 else 0
    return int(np.round(np.arctan2(y, x) / (np.pi / 2))) % 4


def canon_gs(gs: np.ndarray, k: int) -> np.ndarray:
    """Rotate every slot's [x, y, vx, vy] of a global state (..., 25) by -k quarter turns (exact)."""
    g = np.array(gs, dtype=np.float32, copy=True)
    v = g.reshape(g.shape[:-1] + (N_SLOTS, STATE_DIM + 1))
    for _ in range(int(k) % 4):
        x, y, vx, vy = (v[..., i].copy() for i in range(4))
        v[..., 0], v[..., 1], v[..., 2], v[..., 3] = y, -x, vy, -vx
    return v.reshape(g.shape)


def _nbr_radius(kind: str) -> float:
    return float("inf") if kind == "nbr:inf" else float(kind.split(":", 1)[1])


def _neighbours(gs: np.ndarray, ctrl: np.ndarray, radius_m: float) -> np.ndarray:
    """(N_CTRL, (N_SLOTS-1)*NBR_FEAT): for each controlled car i, the other occupied Master slots
    within radius_m metres, as [other - own (4-D), 1], nearest first, zero-padded. Slot i is car i
    (fixed order, see episode_utils._single_master_views); empty / arrived slots are all-zero and
    never sensed. An arrived car (own state all-zero) senses nothing."""
    slots = np.asarray(gs, dtype=np.float32).reshape(N_SLOTS, STATE_DIM + 1)[:, :STATE_DIM]
    present = np.abs(slots).sum(1) > 0
    out = np.zeros((N_CTRL, (N_SLOTS - 1) * NBR_FEAT), dtype=np.float32)
    for i in range(N_CTRL):
        own = ctrl[i]
        if not np.abs(own).sum() > 0:
            continue
        rel = slots - own
        dist = np.linalg.norm(rel[:, :2], axis=1) * POS_SCALE_M
        ok = present & (dist <= radius_m)
        ok[i] = False
        js = sorted(np.flatnonzero(ok), key=lambda j: dist[j])
        for k, j in enumerate(js[: N_SLOTS - 1]):
            out[i, k * NBR_FEAT:(k + 1) * NBR_FEAT] = np.append(rel[j], 1.0)
    return out


def local_obs(gs: np.ndarray, ctrl: np.ndarray, kind: str, agent_id: bool) -> np.ndarray:
    """Per-agent actor input, shape (N_CTRL, d).

    kind='local'   : own [x, y, vx, vy] (= MAPS Worker input without z)
    kind='full'    : own state ++ 25-D global state (the 'uncompressed' baseline)
    kind='nbr:R'   : own state ++ relative states of the other cars within R metres, nearest
                     first (local sensing; 'nbr:inf' = every car = the privileged learner)
    """
    if kind.startswith(EGO):
        o = local_obs(gs, ctrl, kind[len(EGO):], agent_id)
        o[:, :STATE_DIM] = ego_features(ctrl)
        return o
    if kind.startswith(EGOF):
        base = kind[len(EGOF):]
        o = local_obs(gs, ctrl, base, agent_id)
        live = np.abs(np.asarray(ctrl, np.float32).reshape(N_CTRL, STATE_DIM)).sum(1) > 0
        if base.startswith("nbr:"):
            nb = o[:, STATE_DIM:STATE_DIM + (N_SLOTS - 1) * NBR_FEAT].reshape(N_CTRL, N_SLOTS - 1, NBR_FEAT)
            rot = _to_own_frame(nb[:, :, :STATE_DIM].reshape(N_CTRL, -1), ctrl).reshape(N_CTRL, N_SLOTS - 1, STATE_DIM)
            nb[:, :, :STATE_DIM] = np.where(live[:, None, None], rot, nb[:, :, :STATE_DIM])
            o[:, STATE_DIM:STATE_DIM + (N_SLOTS - 1) * NBR_FEAT] = nb.reshape(N_CTRL, -1)
        elif base == "full":
            g = o[:, STATE_DIM:STATE_DIM + GLOBAL_DIM].reshape(N_CTRL, N_SLOTS, STATE_DIM + 1)
            rot = _to_own_frame(g[:, :, :STATE_DIM].reshape(N_CTRL, -1), ctrl).reshape(N_CTRL, N_SLOTS, STATE_DIM)
            g[:, :, :STATE_DIM] = np.where(live[:, None, None], rot, g[:, :, :STATE_DIM])
            o[:, STATE_DIM:STATE_DIM + GLOBAL_DIM] = g.reshape(N_CTRL, -1)
        o[:, :STATE_DIM] = ego_features(ctrl)
        return o
    ctrl = np.asarray(ctrl, dtype=np.float32).reshape(N_CTRL, STATE_DIM)
    parts = [ctrl]
    if kind == "full":
        parts.append(np.repeat(np.asarray(gs, dtype=np.float32).reshape(1, -1), N_CTRL, axis=0))
    elif kind.startswith("nbr:"):
        parts.append(_neighbours(gs, ctrl, _nbr_radius(kind)))
    elif kind != "local":
        raise ValueError(kind)
    if agent_id:
        parts.append(np.eye(N_CTRL, dtype=np.float32))
    return np.concatenate(parts, axis=1)


def local_obs_dim(kind: str, agent_id: bool) -> int:
    for pre in (EGO, EGOF):
        if kind.startswith(pre):
            kind = kind[len(pre):]
    extra = GLOBAL_DIM if kind == "full" else ((N_SLOTS - 1) * NBR_FEAT if kind.startswith("nbr:") else 0)
    return STATE_DIM + extra + (N_CTRL if agent_id else 0)


def batch_local_obs(gs: np.ndarray, ctrl: np.ndarray, kind: str, agent_id: bool) -> np.ndarray:
    """Vectorised local_obs over T steps: (T,25),(T,3,4) -> (T,3,d)."""
    return np.stack([local_obs(g, c, kind, agent_id) for g, c in zip(gs, ctrl)]) if len(gs) else \
        np.zeros((0, N_CTRL, local_obs_dim(kind, agent_id)), np.float32)


# ── nets / io ────────────────────────────────────────────────────────────────

def mlp(inp: int, hidden: list[int], out: int, act=nn.ReLU) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers += [nn.Linear(d, h), act()]
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


def n_params(*modules) -> int:
    return int(sum(p.numel() for m in modules for p in m.parameters()))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def git_sha() -> str:
    try:
        sha = subprocess.check_output(["git", "-C", _REPO, "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.call(["git", "-C", _REPO, "diff", "--quiet"]) != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def build_learner(method: str, a: dict):
    """Learner object for ``method`` from a resolved args dict (config.json 'args')."""
    if method == "idm":
        from src.baseline.idm import IDMPolicy
        return IDMPolicy.from_args(a)
    if method in ("commnet", "tarmac"):
        from src.baseline.comm import CommLearner
        return CommLearner(method, a)
    if method in ("qmix", "vdn", "qmix_full", "vdn_full", "maps_q", "central_q"):
        from src.baseline.qmix import QMixLearner
        return QMixLearner(method, a)
    if method == "copa":
        from src.baseline.copa import CopaLearner
        return CopaLearner(method, a)
    if method in ("coma", "vn_maddpg", "ma_ga_ddpg", "social_attention"):
        from src.baseline.classic import ClassicLearner
        return ClassicLearner(method, a)
    if method == "hammer":
        from src.baseline.hammer import HammerLearner
        return HammerLearner(method, a)
    from src.baseline.ppo import PPOLearner
    return PPOLearner(method, a)


def load_policy(run_dir: str, cfg: dict):
    """Deterministic policy for eval: returns act_fn(gs, ctrl, active) -> actions."""
    method = cfg["method"]
    if method == "idm":
        learner = build_learner(method, cfg.get("args", {}))
        learner.eval_mode()
        return learner.greedy_act
    state = torch.load(os.path.join(run_dir, "model.pt"), map_location="cpu", weights_only=True)
    if os.environ.get("MAPS_TRANSFER") == "1":
        learner = _build_transfer_learner(method, cfg.get("args", {}), state)
    else:
        learner = build_learner(method, cfg.get("args", {}))
        learner.load_state_dict(state)
    learner.eval_mode()
    return learner.greedy_act


def _build_transfer_learner(method: str, a: dict, state: dict):
    """Car-count transfer (eval only): a model trained with one number of controlled cars, run in
    an env with another (this process's MAPS_N_CTRL / MAPS_N_SLOTS = the TARGET layout's).

    Only the execution-time networks are loaded: the per-car Q-net (QMIX / VDN / MAPS-Q /
    CommNet / TarMAC), the actor (IPPO / MAPPO) and, for MAPS-Q, the Master. The QMIX mixer and
    the MAPPO critic depend on the training car count and are never used when acting, so they
    are skipped. The attention Master keeps the number of rows it was trained with (read from
    the checkpoint); the env's rows are padded with all-zero rows up to it, which is what a car
    that has left looks like in training. Fewer env rows than model rows is required: a model
    cannot address more cars than it has rows. Central PPO (global-state actor) cannot transfer.
    """
    if method == "central_ppo":
        raise SystemExit("central_ppo has a fixed-size global actor and cannot transfer across car counts")
    if method == "hammer":
        raise SystemExit("hammer: car-count transfer is not supported (central agent of fixed size)")
    if a.get("agent_id"):
        raise SystemExit(f"{method} was trained with --agent-id (one-hot of size N_CTRL); cannot transfer")
    if method == "copa":                       # every COPA network is per entity: the weights fit any car count
        learner = build_learner(method, a)
        learner.load_state_dict(state)
        return learner
    if method == "central_q":
        rows = int(state["q"]["pos"].shape[0])
        if rows < N_SLOTS:
            raise SystemExit(f"model has {rows} rows, the target layout has {N_SLOTS} slots")
        os.environ["MAPS_MODEL_SLOTS"] = str(rows)
    if "master" in state:
        if a.get("master_arch") != "attn":
            raise SystemExit("only the attention Master can transfer across car counts")
        rows = int(state["master"]["pos"].shape[0])
        if rows < N_SLOTS:
            raise SystemExit(f"model has {rows} Master rows, the target layout has {N_SLOTS} slots: "
                             "upward transfer needs a model trained with spare rows (MAPS_MODEL_SLOTS)")
        os.environ["MAPS_MODEL_SLOTS"] = str(rows)
    learner = build_learner(method, a)
    if "actor" in state:                       # IPPO / MAPPO
        learner.actor.load_state_dict(state["actor"])
    else:                                      # value methods and CommNet / TarMAC
        learner.q.load_state_dict(state["q"])
        if "master" in state:
            learner.master.load_state_dict(state["master"])
    if hasattr(learner, "_sync"):
        learner._sync()
    return learner
