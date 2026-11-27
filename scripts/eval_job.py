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


def run(args) -> dict:
    out = os.path.abspath(args.out)
    if os.path.exists(os.path.join(out, "DONE")) and not args.force:
        print(f"[skip] {out} already has DONE")
        return {}
    os.makedirs(out, exist_ok=True)
    run_dir = os.path.abspath(args.run)
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    if cfg.get("hierarchy_mode") != "single":
        raise SystemExit("eval_job.py currently supports single-Master runs only")

    patch_intersection_env()
    register_intersection_env()
    project_globals.reset_globals()
    exp, env_config = build_experiment(cfg)
    exp.EXPERIMENT_PATH = out
    exp.PROTO_PLAN_OVERRIDE = None if args.proto_plan == "trained" else args.proto_plan
    exp.OBS_NOISE_POS, exp.OBS_NOISE_VEL = args.obs_noise_pos, args.obs_noise_vel
    exp.Z_LATENCY, exp.Z_LOSS_P = args.z_latency, args.z_loss_p
    stochastic = (args.proto_plan == "random" or args.master_sampled or args.obs_noise_pos > 0 or args.obs_noise_vel > 0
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
    reps = args.reps if args.reps else (5 if stochastic else 1)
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
        inner.config["force_scenario_index"] = int(m.scenario_index)
        probe = EpisodeProbe(int(exp.CARS_AMOUNT))
        t0 = time.time()
        reward, _, steps, crashed, arrival_pct, _, info = process_episode(
            k + 1, 0, env, master_model, agent_model, exp,
            train_both=False, training_local_master=False, training_agent=False,
            training_global_master=False, collect_bootstrap=True, on_step=probe,
        )
        if info["scenario_index"] != int(m.scenario_index):
            raise RuntimeError(f"env played {info['scenario_index']}, manifest asked {m.scenario_index}")
        n = int(exp.CARS_AMOUNT)
        success = int(info["arrived"] == n)
        collision = int(bool(crashed))
        arr = [s if s is not None else t_max for s in probe.arrival_step]
        rows.append({
            "eval_flag": 1, "method": "maps", "arm": args.proto_plan, "layout": m.layout,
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
            "z_mean_abs": float(np.mean(np.abs(probe.z_trace))) if probe.z_trace else None,
            "obs_noise_pos": args.obs_noise_pos, "obs_noise_vel": args.obs_noise_vel,
            "z_latency": args.z_latency, "z_loss_p": args.z_loss_p,
            "z_packets_lost": int(info.get("z_packets_lost", 0)),
            "wallclock_s": round(time.time() - t0, 3), "train_git_sha": sha, "eval_git_sha": eval_sha,
        })
    df = pd.DataFrame(rows)
    ep_path = os.path.join(out, "episodes.csv")
    df.to_csv(ep_path, index=False)
    # Determinism fingerprint: everything except wall-clock timing.
    digest = hashlib.sha256(
        df.drop(columns=["wallclock_s"]).to_csv(index=False).encode()
    ).hexdigest()
    summary = {
        "run": run_dir, "manifest": os.path.abspath(args.manifest), "proto_plan": args.proto_plan, "reps": reps, "master_sampled": bool(args.master_sampled),
        "obs_noise_pos": args.obs_noise_pos, "obs_noise_vel": args.obs_noise_vel,
        "z_latency": args.z_latency, "z_loss_p": args.z_loss_p,
        "n_episodes": len(df), "success_rate": float(df.success.mean()),
        "collision_rate": float(df.collision.mean()), "timeout_rate": float(df.timeout.mean()),
        "censored_travel_time": float(df.censored_travel_time.mean()),
        "joint_solved_travel_time": float(df.loc[df.success == 1, "time_all_arrived"].mean())
        if df.success.any() else None,
        "episodes_sha256": digest,
    }
    pd.DataFrame([summary]).to_csv(os.path.join(out, "eval.csv"), index=False)
    with open(os.path.join(out, "DONE"), "w") as f:
        f.write(digest + "\n")
    print(json.dumps(summary))
    return summary


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="Training run dir (has config.json + trained_model_*.pth)")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--proto-plan", choices=("trained", "zero", "random"), default="trained",
                   help="Eval-time channel intervention (paper Table 3a).")
    p.add_argument("--obs-noise-pos", type=float, default=0.0, help="Gaussian position noise σ (m).")
    p.add_argument("--obs-noise-vel", type=float, default=0.0, help="Gaussian velocity noise σ (m/s).")
    p.add_argument("--z-latency", type=int, default=0, help="Workers receive z from k steps ago.")
    p.add_argument("--z-loss-p", type=float, default=0.0, help="iid broadcast loss prob; Workers hold last z.")
    p.add_argument("--master-sampled", action="store_true",
                   help="Exploratory: sample z from the Master policy (training-time behaviour).")
    p.add_argument("--reps", type=int, default=0,
                   help="Reps per config (default: 1 for deterministic conditions, 5 for --proto-plan random).")
    p.add_argument("--limit", type=int, default=0, help="Only the first N manifest rows (smoke).")
    p.add_argument("--force", action="store_true", help="Re-run even if DONE exists.")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
