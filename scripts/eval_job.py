"""
Frozen-protocol evaluation of a trained single-Master MAPS run (runbook §1.5).

Loads the FINAL checkpoint of a run directory, runs the deterministic policy
(argmax Workers, deterministic Master z, no exploration, no learning) on every
row of an eval manifest, and writes one row per episode:

  <out>/episodes.csv   per-episode schema (eval_flag=1)
  <out>/eval.csv       one-row summary
  <out>/DONE           sha256 of episodes.csv

  python scripts/eval_job.py --run runs/maps_s1 --manifest eval_manifests/S/eval_all.csv \\
      --out runs/maps_s1/eval_all [--proto-plan zero]

Baselines (src/baseline/, trained by scripts/training/train_baseline.py) are
detected from ``method`` in the run's config.json and evaluated with the same
manifest loop, seeds, EpisodeProbe and output files (greedy policy):

  python scripts/eval_job.py --run runs/mappo_s0 --manifest eval_manifests/S/eval_all.csv --out runs/mappo_s0/eval_all
  python scripts/eval_job.py --method idm --run runs/idm --manifest ... --out runs/idm/eval_all   # eval-only rule

--proto-plan defaults to ``auto`` = the channel the run was TRAINED with
(config.json args.proto_plan: trained / zero / random); an explicit value
overrides it. (Before this fix the default was ``trained``, so runs trained with
--proto-plan zero/random were evaluated with the Master's z.) The ``arm`` column
and eval.csv ``proto_plan`` record the resolved channel.

The paired design comes from the manifest: every method and training seed sees
the same (scenario_id, rep, env_seed) rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import numpy as np
import pandas as pd
import torch

from highwayenv.utils import patch_intersection_env, register_intersection_env
from src import project_globals
from src.experiment import scenarios_config as sc
from src.experiment.experiment_config import Experiment
from src.experiment.scenario_registry import scenario_set_for_layout
from src.model.model_handler import load_models
from src.training.episode_utils import _unwrap_driver, process_episode
from src.training.general_utils import initialize_models

VEHICLE_LENGTH = 5.0  # highway-env default Vehicle.LENGTH (m)


class EpisodeProbe:
    """Collects per-step safety / timing statistics through the on_step hook."""

    def __init__(self, n_controlled: int):
        self.arrival_step = [None] * n_controlled
        self.min_gap = float("inf")
        self.min_ttc = float("inf")
        self.collision_pair = "none"
        self.crash_step = None
        self.crash_cars = []
        self.z_trace = []

    def __call__(self, inner, step, z, actions, info):
        ctrl = list(inner.controlled_vehicles)
        ctrl_ids = {id(v) for v in ctrl}
        for i, v in enumerate(ctrl[: len(self.arrival_step)]):
            if self.arrival_step[i] is None and getattr(v, "is_arrived", False):
                self.arrival_step[i] = step
        live = [v for v in inner.road.vehicles if not getattr(v, "is_arrived", False)]
        for a in range(len(live)):
            for b in range(a + 1, len(live)):
                va, vb = live[a], live[b]
                if id(va) not in ctrl_ids and id(vb) not in ctrl_ids:
                    continue  # background-background pairs are not the policy's business
                p = np.asarray(vb.position) - np.asarray(va.position)
                d = float(np.linalg.norm(p))
                self.min_gap = min(self.min_gap, d)
                closing = -float(np.dot(p, np.asarray(vb.velocity) - np.asarray(va.velocity))) / max(d, 1e-6)
                if closing > 1e-6:
                    self.min_ttc = min(self.min_ttc, max(0.0, d - VEHICLE_LENGTH) / closing)
        if self.crash_step is None:
            crashed = [v for v in inner.road.vehicles if getattr(v, "crashed", False)]
            if crashed:
                self.crash_step = step
                n_ctrl = sum(1 for v in crashed if id(v) in ctrl_ids)
                self.collision_pair = "cc" if n_ctrl >= 2 else "cb"
                # Failure taxonomy (MAPS_CRASH_DETAIL): the controlled cars involved and where they were.
                self.crash_cars = [{"car": i, "turn": getattr(v, "intent_turn", None),
                                    "x": round(float(v.position[0]), 1), "y": round(float(v.position[1]), 1),
                                    "heading": round(float(v.heading), 2), "speed": round(float(v.speed), 1)}
                                   for i, v in enumerate(ctrl) if getattr(v, "crashed", False)]
        self.z_trace.append(np.asarray(z, dtype=np.float32).tolist())


def build_experiment(cfg: dict) -> tuple[Experiment, dict]:
    a = cfg["args"]
    exp = Experiment(
        RENDER_MODE=None, EXPERIMENT_ID="eval", LOAD_MODEL_DIRECTORY="", EPOCHS=1, CYCLES=1,
        EPISODES_PER_CYCLE=1, CARS_AMOUNT=3, AGENT_NET_ARCH=a["agent_arch"],
        EMBEDDING_SIZE=a["embedding_size"], STATE_INPUT_SIZE=a["embedding_size"] + 4,
        HIERARCHY_MODE="single", MASTER_SEES_BACKGROUND=not a["master_hides_background"],
        WARMUP_EPISODES=0, EXPLORATION_EXPLOITATION_THRESHOLD=0,
    )
    exp.ENV_ID = cfg.get("env_id", "RELintersection-v0")
    env_config = sc.make_env_config_exp5(
        collision_reward=a["collision_reward"], arrived_reward=a["arrived_reward"],
        starvation_reward=a["starvation_reward"], high_speed_reward=a["high_speed_reward"],
    )
    return exp, env_config


def episode_row(args, cfg, m, k, seed, method, arm, n, info, steps, reward, crashed, probe, t_max, t0, sha,
                eval_sha) -> dict:
    """One episodes.csv row (shared by MAPS and the baselines; column order is part of the hash)."""
    success = int(info["arrived"] == n)
    collision = int(bool(crashed))
    arr = [s if s is not None else t_max for s in probe.arrival_step]
    return {
        "eval_flag": 1, "method": method, "arm": arm, "layout": m.layout,
        "split": os.path.basename(args.manifest).replace("eval_", "").replace(".csv", ""),
        "train_seed": cfg["args"]["seed"], "episode_idx": k, "scenario_id": m.scenario_id,
        "scenario_index": int(m.scenario_index), "turn_combo": m.turn_combo, "rep": int(m.rep),
        "env_seed": seed, "success": success, "collision": collision,
        "timeout": int(not success and not collision), "n_controlled": n,
        "n_background": int(info["static_placed"]), "n_background_observed": int(info["n_background_observed"]),
        "steps": int(steps), "episode_reward": float(reward),
        "per_vehicle_arrival_step": json.dumps(probe.arrival_step),
        # censored at T_max for vehicles that never arrived (crash or timeout)
        "censored_travel_time": float(np.mean(arr)),
        "time_all_arrived": float(max(arr)) if success else float(t_max),
        "worst_vehicle_delay": float(max(arr)),
        "min_gap": probe.min_gap if np.isfinite(probe.min_gap) else None,
        "min_ttc": probe.min_ttc if np.isfinite(probe.min_ttc) else None,
        "collision_pair_type": probe.collision_pair, "collision_step": probe.crash_step,
        # baselines have no channel: z_trace holds empty vectors -> None
        "z_mean_abs": float(np.mean(np.abs(probe.z_trace))) if probe.z_trace and np.size(probe.z_trace) else None,
        "obs_noise_pos": args.obs_noise_pos, "obs_noise_vel": args.obs_noise_vel,
        "z_latency": args.z_latency, "z_loss_p": args.z_loss_p,
        "z_packets_lost": int(info.get("z_packets_lost", 0)),
        "wallclock_s": round(time.time() - t0, 3), "train_git_sha": sha, "eval_git_sha": eval_sha,
        # hidden-traffic layouts only (SCH / SC4H): the episode's hidden background value
        **({"hidden_h": float(info["hidden_h"])} if info.get("hidden_h") is not None else {}),
        **({"bg_routes": str(info["bg_routes"])} if info.get("bg_routes") is not None else {}),
        # stochastic-arrival layouts only (SCR family): spread (max - min) of the applied shifts
        **({"jitter_spread": float(max(info["jitter"]) - min(info["jitter"]))} if info.get("jitter") else {}),
        **({"crash_cars": json.dumps(probe.crash_cars)} if os.environ.get("MAPS_CRASH_DETAIL") else {}),
    }


def finalize(rows, out, args, run_dir, proto_plan, reps, extra=None) -> dict:
    df = pd.DataFrame(rows)
    ep_path = os.path.join(out, "episodes.csv")
    df.to_csv(ep_path, index=False)
    # Determinism fingerprint: everything except wall-clock timing.
    digest = hashlib.sha256(
        df.drop(columns=["wallclock_s"]).to_csv(index=False).encode()
    ).hexdigest()
    summary = {
        "run": run_dir, "manifest": os.path.abspath(args.manifest), "proto_plan": proto_plan, "reps": reps, "master_sampled": bool(args.master_sampled),
        "obs_noise_pos": args.obs_noise_pos, "obs_noise_vel": args.obs_noise_vel,
        "z_latency": args.z_latency, "z_loss_p": args.z_loss_p,
        "n_episodes": len(df), "success_rate": float(df.success.mean()),
        "collision_rate": float(df.collision.mean()), "timeout_rate": float(df.timeout.mean()),
        "censored_travel_time": float(df.censored_travel_time.mean()),
        "joint_solved_travel_time": float(df.loc[df.success == 1, "time_all_arrived"].mean())
        if df.success.any() else None,
        "episodes_sha256": digest, **(extra or {}),
    }
    pd.DataFrame([summary]).to_csv(os.path.join(out, "eval.csv"), index=False)
    with open(os.path.join(out, "DONE"), "w") as f:
        f.write(digest + "\n")
    print(json.dumps(summary))
    return summary


def load_run_config(run_dir: str, method: str = "") -> dict:
    """config.json of a run; for an eval-only rule (--method idm) a minimal one is created."""
    path = os.path.join(run_dir, "config.json")
    if not os.path.exists(path):
        if method != "idm":
            raise SystemExit(f"{path} not found")
        os.makedirs(run_dir, exist_ok=True)
        cfg = {"method": "idm", "args": {"seed": 0, "method": "idm"}, "hierarchy_mode": "baseline",
               "env_id": "RELintersection-v0"}
        with open(path, "w") as f:
            json.dump(cfg, f, indent=2)
    cfg = json.load(open(path))
    if method:
        if cfg.get("method", "maps") != method:
            raise SystemExit(f"--method {method} but {path} says {cfg.get('method', 'maps')}")
    return cfg


def resolve_proto_plan(requested: str, cfg: dict) -> str:
    """auto -> the channel the run was trained with (older runs without the key: trained)."""
    if requested != "auto":
        return requested
    return cfg.get("args", {}).get("proto_plan", "trained") or "trained"


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "-C", _REPO, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def default_reps(args, stochastic: bool, n_hidden: int = 0, jitter: bool = False) -> int:
    """Reps per config: --reps if given; jitter layouts (SCR family) 10 (scenario_registry.
    JITTER_EVAL_REPS) jittered episodes per config; hidden layouts one per hidden value; else 5
    for stochastic conditions and 1 for deterministic ones."""
    from src.experiment.scenario_registry import JITTER_EVAL_REPS
    if args.reps:
        return args.reps
    if jitter:
        return max(JITTER_EVAL_REPS, 5 if stochastic else 1)
    return 5 if stochastic and not n_hidden else (n_hidden or 1)


def _with_jitter(info: dict, inner) -> dict:
    """Attach the episode's applied arrival shifts (jitter layouts) to run_episode's info."""
    j = getattr(inner, "last_jitter", None)
    return {**info, "jitter": list(j)} if j else info


def run_baseline(args, cfg: dict, run_dir: str, out: str) -> dict:
    """Same manifest loop / seeds / probe / outputs as MAPS, with a baseline's greedy policy."""
    from src.baseline.common import (N_CTRL, BaselineEnv, check_layout_n_ctrl, env_config_for_layout, load_policy,
                                     run_episode)
    from src.experiment.scenario_registry import manifest_layout

    method = cfg["method"]
    has_z = method == "maps_q"
    if (args.proto_plan not in ("auto", "trained") and not has_z) or args.master_sampled \
            or ((args.z_latency or args.z_loss_p) and not has_z):
        raise SystemExit(f"{method}: proto-plan / z-channel interventions do not apply to baselines")
    torch.set_num_threads(1)
    a = cfg.get("args", {})
    arm, out_plan = "trained", "na"
    if has_z:
        # auto / trained -> the override the run was trained with; zero / random -> that override.
        trained_ov = a.get("z_override", "none") or "none"
        ov = trained_ov if args.proto_plan in ("auto", "trained") else args.proto_plan
        arm = out_plan = "trained" if ov == "none" else ov
        cfg = {**cfg, "args": {**a, "z_override": ov}}
    # Env sized for the manifest's layout (SC: exp5, bit-identical to before; SC4 / SC6: N cars);
    # MAPS_N_CTRL / MAPS_N_SLOTS must match it (scenario_registry.layout_env_vars).
    layout = manifest_layout(args.manifest)
    check_layout_n_ctrl(layout)
    env = BaselineEnv(env_config_for_layout(layout, a), sees_background=not a.get("hide_background", False))
    torch.manual_seed(0)
    policy = load_policy(run_dir, cfg)
    learner = getattr(policy, "__self__", None)
    if has_z and (args.z_latency or args.z_loss_p):   # eval-only z-channel interventions (maps_q)
        learner.eval_z_latency, learner.eval_z_loss_p = int(args.z_latency), float(args.z_loss_p)
    from src.baseline.disturb import Disturbance
    dist = None
    if Disturbance.requested(args):   # eval-only tests of finished policies; none requested = nothing changes
        dist = Disturbance(policy, args, has_master=has_z, scheduler=method == "fcfs", informed=getattr(args, "informed", False))
        policy = dist.greedy_act
    if getattr(args, "world", ""):     # realistic conditions, all at once (src/baseline/realworld.py)
        if dist or args.obs_noise_pos or args.obs_noise_vel or args.z_latency or args.z_loss_p:
            raise SystemExit("--world draws every condition itself; leave the other disturbance flags out")
        from src.baseline.realworld import TestWorld
        dist = TestWorld(args.world, args.world_draw, policy, scheduler=method == "fcfs",
                         has_master=has_z or method in ("hammer", "copa", "central_q"))
        policy = dist.greedy_act
    inner = env.inner
    manifest = pd.read_csv(args.manifest)
    stochastic = args.obs_noise_pos > 0 or args.obs_noise_vel > 0 or arm == "random" or args.z_loss_p > 0
    # Hidden-traffic layouts (SCH / SC4H): rep r plays hidden value index r % n_values, and a
    # deterministic policy is evaluated on reps 0..n_values-1, i.e. every config once per value.
    hidden = inner.config.get("hidden_bg")
    n_hidden = len(hidden["values"]) if hidden else 0
    # Stochastic-arrival layouts (SCR family): rep r of a config is the jittered episode drawn
    # from jitter_seed = env_seed (set per row below); default 10 reps per config.
    jitter = bool(inner.config.get("arrival_jitter"))
    # Hidden-intention layouts (E6 / SCI family): rep r of a config draws the background turns from
    # route_seed = env_seed (set per row below); default reps as for jitter layouts (10 per config).
    routes = bool(inner.config.get("bg_routes"))
    reps = default_reps(args, stochastic, n_hidden, jitter or routes)
    manifest = manifest[manifest["rep"] < reps].reset_index(drop=True)
    if args.limit:
        manifest = manifest.head(args.limit)
    sha, eval_sha = cfg.get("git_sha", "unknown"), _git_head()
    t_max = int(env.config.get("duration", 50))
    rows = []
    for k, m in enumerate(manifest.itertuples(index=False)):
        seed = int(m.env_seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        inner.config["scenario_set"] = scenario_set_for_layout(m.layout)  # S -> 3_cars, SC -> 3_cars_conflict
        inner.config["force_scenario_index"] = int(m.scenario_index)
        if getattr(args, "action_delay", 0):
            inner.config["action_delay_frames"] = int(args.action_delay)
        if hidden:
            inner.config["hidden_bg_index"] = int(m.rep) % n_hidden
        if jitter:
            inner.config["jitter_seed"] = int(m.env_seed)
        if routes:
            inner.config["route_seed"] = int(m.env_seed)
        if dist:
            dist.begin(seed, inner)
        probe = EpisodeProbe(N_CTRL)
        on_step = probe
        if has_z or method == "copa":   # feed the broadcast z of this step to the probe (z_mean_abs)
            on_step = lambda inner_, st, _z, acts, si: probe(inner_, st, learner.last_z, acts, si)
        t0 = time.time()
        reward, _, steps, crashed, _, _, info = run_episode(
            env, policy, team_mode=a.get("team_reward", "return_min"),
            softmin_beta=a.get("softmin_beta", 0.05), cvar_alpha=a.get("cvar_alpha", 0.34),
            obs_noise_pos=args.obs_noise_pos, obs_noise_vel=args.obs_noise_vel, on_step=on_step)
        if info["scenario_index"] != int(m.scenario_index):
            raise RuntimeError(f"env played {info['scenario_index']}, manifest asked {m.scenario_index}")
        rows.append(episode_row(args, cfg, m, k, seed, method, arm, N_CTRL, _with_jitter(info, inner), steps,
                                reward, crashed, probe, t_max, t0, sha, eval_sha))
        if dist:
            rows[-1].update(dist.row(probe.arrival_step))
    env.close()
    extra = {"disturbance": json.dumps(dist.settings())} if dist else {}
    if getattr(args, "action_delay", 0):
        extra["action_delay_frames"] = int(args.action_delay)
    return finalize(rows, out, args, run_dir, out_plan, reps, extra or None)


def run(args) -> dict:
    out = os.path.abspath(args.out)
    if os.path.exists(os.path.join(out, "DONE")) and not args.force:
        print(f"[skip] {out} already has DONE")
        return {}
    os.makedirs(out, exist_ok=True)
    run_dir = os.path.abspath(args.run)
    cfg = load_run_config(run_dir, args.method)
    method = cfg.get("method", "maps")
    if method != "maps":
        return run_baseline(args, cfg, run_dir, out)
    from src.baseline.disturb import Disturbance
    if Disturbance.requested(args):
        raise SystemExit("--uncontrolled / --outage-at / --slot-perm / --safety need a baseline-harness run (maps_q, qmix, ...)")
    if cfg.get("hierarchy_mode") != "single":
        raise SystemExit("eval_job.py currently supports single-Master runs only")
    proto_plan = resolve_proto_plan(args.proto_plan, cfg)
    from src.experiment.scenario_registry import LAYOUT_CARS, manifest_layout
    _layout = manifest_layout(args.manifest)
    if LAYOUT_CARS[_layout][0] != 3:
        raise SystemExit(f"MAPS (Driver) eval is 3-car only; layout {_layout} needs a baseline-harness run")

    patch_intersection_env()
    register_intersection_env()
    project_globals.reset_globals()
    exp, env_config = build_experiment(cfg)
    from src.experiment.scenario_registry import ARRIVAL_JITTER
    jitter = _layout in ARRIVAL_JITTER   # SCR family: exp5 env + per-episode arrival jitter
    if jitter:
        env_config["arrival_jitter"] = dict(ARRIVAL_JITTER[_layout])
    exp.EXPERIMENT_PATH = out
    exp.PROTO_PLAN_OVERRIDE = None if proto_plan == "trained" else proto_plan
    exp.OBS_NOISE_POS, exp.OBS_NOISE_VEL = args.obs_noise_pos, args.obs_noise_vel
    exp.Z_LATENCY, exp.Z_LOSS_P = args.z_latency, args.z_loss_p
    stochastic = (proto_plan == "random" or args.master_sampled or args.obs_noise_pos > 0 or args.obs_noise_vel > 0
                  or args.z_loss_p > 0)

    torch.manual_seed(0)
    master_model, agent_model, env = initialize_models(exp, env_config)
    if not load_models(agent_model, master_model, os.path.join(run_dir, "trained_model")):
        raise SystemExit(f"could not load checkpoint from {run_dir}")
    if args.master_sampled:
        # Exploratory: sample z from the Master's policy as during training.
        from src.model.master_model import MasterModel
        MasterModel.DETERMINISTIC_PROTO = False
        master_model.is_frozen = False
    else:
        master_model.freeze()                   # deterministic z
    agent_model.policy.set_training_mode(False)

    inner = _unwrap_driver(env)._get_unwrapped_env()
    manifest = pd.read_csv(args.manifest)
    # With deterministic dynamics and a deterministic policy every rep of a
    # config is an exact copy, so only stochastic conditions use rep > 0.
    reps = default_reps(args, stochastic, 0, jitter)
    manifest = manifest[manifest["rep"] < reps].reset_index(drop=True)
    if args.limit:
        manifest = manifest.head(args.limit)
    sha = cfg.get("git_sha", "unknown")
    try:
        eval_sha = subprocess.check_output(["git", "-C", _REPO, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        eval_sha = "unknown"
    t_max = int(env_config.get("duration", 50))
    rows = []
    for k, m in enumerate(manifest.itertuples(index=False)):
        seed = int(m.env_seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        inner.config["scenario_set"] = scenario_set_for_layout(m.layout)  # S -> 3_cars, SC -> 3_cars_conflict
        inner.config["force_scenario_index"] = int(m.scenario_index)
        if jitter:
            inner.config["jitter_seed"] = int(m.env_seed)
        probe = EpisodeProbe(int(exp.CARS_AMOUNT))
        t0 = time.time()
        reward, _, steps, crashed, arrival_pct, _, info = process_episode(
            k + 1, 0, env, master_model, agent_model, exp,
            train_both=False, training_local_master=False, training_agent=False,
            training_global_master=False, collect_bootstrap=True, on_step=probe,
        )
        if info["scenario_index"] != int(m.scenario_index):
            raise RuntimeError(f"env played {info['scenario_index']}, manifest asked {m.scenario_index}")
        rows.append(episode_row(args, cfg, m, k, seed, "maps", proto_plan, int(exp.CARS_AMOUNT),
                                _with_jitter(info, inner), steps, reward, crashed, probe, t_max, t0, sha, eval_sha))
    return finalize(rows, out, args, run_dir, proto_plan, reps)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="Training run dir (has config.json + trained_model_*.pth)")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--proto-plan", choices=("auto", "trained", "zero", "random"), default="auto",
                   help="Eval-time channel intervention (paper Table 3a). auto = as trained "
                        "(config.json args.proto_plan).")
    p.add_argument("--method", default="",
                   help="Override / supply the method (e.g. idm for an eval-only rule; a minimal "
                        "config.json is created in --run if missing). Default: config.json 'method' or maps.")
    p.add_argument("--obs-noise-pos", type=float, default=0.0, help="Gaussian position noise σ (m).")
    p.add_argument("--obs-noise-vel", type=float, default=0.0, help="Gaussian velocity noise σ (m/s).")
    p.add_argument("--z-latency", type=int, default=0, help="Workers receive z from k steps ago.")
    p.add_argument("--z-loss-p", type=float, default=0.0, help="iid broadcast loss prob; Workers hold last z.")
    p.add_argument("--uncontrolled", type=int, default=0,
                   help="K controlled cars are driven by the IDM rule (src/baseline/disturb.py); same cars for every method.")
    p.add_argument("--outage-at", default="", help="Roadside failure: no message from this step on (>= 1), or 'random'.")
    p.add_argument("--outage-typical", type=int, default=0, help="--outage-at random draws from 1 .. this - 1.")
    p.add_argument("--outage-mode", choices=("hold", "zero", "idm"), default="hold")
    p.add_argument("--slot-perm", type=int, default=0, help="Seed > 0: the policy reads the cars in another order.")
    p.add_argument("--slot-perm-net", type=int, default=0, help="Seed > 0: reorder the Master network's rows only.")
    p.add_argument("--world", choices=["", "mix", "mild", "noise", "dynamics", "uncontrolled", "delay", "loss", "no_delay", "short", "short_wait"],
                   default="", help="Realistic conditions drawn per episode (src/baseline/realworld.py).")
    p.add_argument("--world-draw", type=int, default=0, help="Another independent draw of the same conditions.")
    p.add_argument("--action-delay", type=int, default=0,
                   help="Every action after the first takes effect this many simulation frames (1/15 s) into its step.")
    p.add_argument("--safety", action="store_true", help="Add TTC, gap, braking and colliding-pair columns.")
    p.add_argument("--master-sampled", action="store_true",
                   help="Exploratory: sample z from the Master policy (training-time behaviour).")
    p.add_argument("--reps", type=int, default=0,
                   help="Reps per config (default: 1 for deterministic conditions, 5 for --proto-plan random; "
                        "hidden layouts: one per hidden value; jitter layouts (SCR family): 10).")
    p.add_argument("--limit", type=int, default=0, help="Only the first N manifest rows (smoke).")
    p.add_argument("--force", action="store_true", help="Re-run even if DONE exists.")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
