"""
Train the paper's MAPS configuration: ONE Master broadcasting one proto-plan z_t
to parameter-shared Workers (3 controlled + 2 constant-speed background cars,
72-scenario intersection pool).

Every knob the resubmission experiments vary is a CLI flag, and the resolved
config is written next to the results, so a run directory is self-describing.

Examples:
  python scripts/training/train_single_master.py --episodes 1800 --seed 1 --out runs/maps_s1
  python scripts/training/train_single_master.py --episodes 6 --seed 0 --out /tmp/smoke   # smoke
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, os.pardir, os.pardir))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import numpy as np
import torch

from highwayenv.utils import patch_intersection_env, register_intersection_env
from src import project_globals
from src.experiment import scenarios_config as sc
from src.experiment.experiment_config import Experiment
from src.model.model_handler import save_models
from src.training.general_utils import initialize_models, setup_loggers
from src.training.training_handler import training_loop


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="Run directory (created; must not already hold DONE).")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--episodes", type=int, default=1800, help="Total training episodes.")
    p.add_argument("--cycles", type=int, default=1,
                   help="Cycles; with --joint every cycle trains Master+Workers.")
    p.add_argument("--no-joint", action="store_true",
                   help="Alternate Master / Worker training across cycles instead of joint updates.")
    p.add_argument("--embedding-size", type=int, default=4)
    p.add_argument("--master-hides-background", action="store_true",
                   help="Master slots hold controlled vehicles only (background invisible).")
    p.add_argument("--proto-plan", choices=("trained", "zero", "random"), default="trained",
                   help="Train-time channel override (controls for WP-M).")
    p.add_argument("--train-manifest", default="",
                   help="eval_manifests/<layout>/<split>_train.csv; train only on these configs "
                        "(default: all 72).")
    p.add_argument("--master-reward", default="step_min",
                   choices=("step_min", "mean", "return_min", "softmin", "cvar"))
    p.add_argument("--softmin-beta", type=float, default=0.05)
    p.add_argument("--cvar-alpha", type=float, default=0.34)
    p.add_argument("--worker-reward", choices=("team", "own"), default="team",
                   help="team: Workers get the Master's team signal; own: per-vehicle reward (Eq. 5).")
    p.add_argument("--episodes-per-update", type=int, default=3)
    p.add_argument("--warmup-episodes", type=int, default=0)
    p.add_argument("--ent-coef", type=float, default=0.05)
    p.add_argument("--agent-lr", type=float, default=3e-3)
    p.add_argument("--master-lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.90)
    p.add_argument("--gae-lambda", type=float, default=0.90)
    p.add_argument("--agent-arch", default="wide")
    p.add_argument("--collision-reward", type=float, default=-300)
    p.add_argument("--arrived-reward", type=float, default=50)
    p.add_argument("--starvation-reward", type=float, default=-5)
    p.add_argument("--high-speed-reward", type=float, default=5)
    # ── Stability knobs (src/training/stability.py). Every default = legacy behaviour. ──
    s = p.add_argument_group("stability (defaults reproduce the legacy run bit-for-bit)")
    s.add_argument("--lr-schedule", choices=("constant", "linear"), default="constant",
                   help="linear: anneal Master and Worker lr to --lr-floor x lr0 over the budget.")
    s.add_argument("--lr-floor", type=float, default=0.0,
                   help="Final lr as a fraction of the initial lr (linear schedule).")
    s.add_argument("--reward-scale", type=float, default=1.0,
                   help="Multiply every reward stored in Master and Worker buffers.")
    s.add_argument("--ent-coef-final", type=float, default=0.0,
                   help="Entropy coefficient at the last episode (linear anneal from --ent-coef; "
                        "legacy: 0.0). Set equal to --ent-coef for a constant coefficient.")
    s.add_argument("--vf-coef", type=float, default=1.0, help="Value-loss coefficient (legacy 1.0).")
    s.add_argument("--max-grad-norm", type=float, default=0.5, help="Global grad-norm clip (legacy 0.5).")
    s.add_argument("--n-epochs", type=int, default=1,
                   help=">1 (or any of --clip-range/--target-kl/--batch-size) switches to a "
                        "clipped-surrogate PPO update; Worker buffers are then pooled.")
    s.add_argument("--clip-range", type=float, default=None, help="PPO ratio clip (PPO mode; default 0.2).")
    s.add_argument("--target-kl", type=float, default=None, help="PPO early stop at KL > 1.5 x target.")
    s.add_argument("--batch-size", type=int, default=None, help="PPO minibatch size (default: full batch).")
    s.add_argument("--master-log-std-init", type=float, default=None,
                   help="Initial log-std of the Master's Gaussian z (legacy SB3 default 0.0, std 1).")
    s.add_argument("--worker-sample", action="store_true",
                   help="Workers sample actions during training (legacy: argmax actions).")
    s.add_argument("--fix-worker-logprob", action="store_true",
                   help="Use each transition's own action in the Worker log-prob (legacy evaluates "
                        "(T,1) float actions, broadcasting to T x T and using row 0 = the first "
                        "buffered action). Always on in PPO mode.")
    s.add_argument("--ema", type=float, default=0.0,
                   help="Polyak-average decay per update (0 = off). trained_model_*.pth then holds "
                        "the average; raw final weights go to trained_model_raw_*.pth.")
    s.add_argument("--save-at", default="",
                   help="Comma-separated episodes, e.g. 1800,3600: write ckpt_ep<k>/ "
                        "(trained_model_*.pth + config.json) evaluable with eval_job.py --run.")
    s.add_argument("--diag-log", action="store_true", help="Write per-update diagnostics to ppo_diag.csv.")
    # ── v2 knobs (src/training/stability.py docstring). Defaults = legacy. ──
    s.add_argument("--separate-clip", action="store_true",
                   help="Clip the policy(+entropy)-loss gradient and the value-loss gradient "
                        "separately, each to --max-grad-norm (Worker and Master).")
    s.add_argument("--master-std-schedule", default="",
                   help="START:END (std units, e.g. 1.0:0.05): Master std not learned, linear "
                        "from START at episode 0 to END at the last episode (set per rollout batch).")
    s.add_argument("--diff-z", action="store_true",
                   help="Differentiable channel: Worker PPO loss back-propagates into the Master "
                        "mean network through a reparameterised z (PPO path only).")
    s.add_argument("--diff-z-master-pg", type=int, choices=(0, 1), default=1,
                   help="With --diff-z: 0 drops the Master's own policy-gradient term "
                        "(its value head is still trained).")
    return p.parse_args(argv)


def stability_config(args):
    from src.training.stability import StabilityConfig, parse_std_schedule
    return StabilityConfig(
        lr_schedule=args.lr_schedule, lr_floor=args.lr_floor, reward_scale=args.reward_scale,
        n_epochs=args.n_epochs, clip_range=args.clip_range, target_kl=args.target_kl,
        batch_size=args.batch_size, max_grad_norm=args.max_grad_norm, ema=args.ema,
        save_at=tuple(int(x) for x in str(args.save_at).split(",") if x.strip()),
        worker_sample=args.worker_sample, fix_worker_logprob=args.fix_worker_logprob,
        diag=args.diag_log,
        separate_clip=bool(args.separate_clip),
        master_std_schedule=parse_std_schedule(args.master_std_schedule),
        diff_z=bool(args.diff_z),
        diff_z_master_pg=bool(args.diff_z_master_pg),
    )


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


def main(argv=None) -> None:
    args = parse_args(argv)
    out = os.path.abspath(args.out)
    if os.path.exists(os.path.join(out, "DONE")):
        print(f"[skip] {out} already has DONE")
        return
    os.makedirs(out, exist_ok=True)
    seed_everything(args.seed)

    patch_intersection_env()
    register_intersection_env()
    project_globals.reset_globals()

    if args.episodes % args.cycles:
        raise SystemExit("--episodes must be divisible by --cycles")

    exp = Experiment(
        RENDER_MODE=None,
        EXPERIMENT_ID=f"single_master_s{args.seed}",
        LOAD_MODEL_DIRECTORY="",
        EPOCHS=1,
        CYCLES=args.cycles,
        EPISODES_PER_CYCLE=args.episodes // args.cycles,
        CARS_AMOUNT=3,
        ENT_COEF=args.ent_coef,
        COLLISION_REWARD=args.collision_reward,
        REACHED_TARGET_REWARD=args.arrived_reward,
        STARVATION_REWARD=args.starvation_reward,
        HIGH_SPEED_REWARD=args.high_speed_reward,
        AGENT_REWARD_MODE="global",
        FULL_JOINT_TRAINING=not args.no_joint,
        COTRAIN_CYCLES=True,
        AGENT_LR=args.agent_lr,
        MASTER_LR=args.master_lr,
        CLIP_RANGE=0.2,
        GAMMA=args.gamma,
        GAE_LAMBDA=args.gae_lambda,
        AGENT_NET_ARCH=args.agent_arch,
        EPISODE_AMOUNT_FOR_TRAIN=args.episodes_per_update,
        VF_COEF=args.vf_coef,
        ENT_COEF_FINAL=args.ent_coef_final,
        N_PPO_EPOCHS=5,
        WARMUP_EPISODES=args.warmup_episodes,
        EMBEDDING_SIZE=args.embedding_size,
        STATE_INPUT_SIZE=args.embedding_size + 4,
        HIERARCHY_MODE="single",
        MASTER_SEES_BACKGROUND=not args.master_hides_background,
        MASTER_REWARD_MODE=args.master_reward,
        SOFTMIN_BETA=args.softmin_beta,
        CVAR_ALPHA=args.cvar_alpha,
        WORKER_REWARD=args.worker_reward,
    )
    exp.PROTO_PLAN_OVERRIDE = None if args.proto_plan == "trained" else args.proto_plan
    stab = stability_config(args)
    warnings = []
    if stab.diff_z and exp.PROTO_PLAN_OVERRIDE is not None:
        warnings.append(f"--diff-z ignored: --proto-plan {args.proto_plan} overrides z (no gradient path)")
        stab.diff_z = False
    if stab.diff_z and not stab.ppo_mode():
        raise SystemExit("--diff-z requires the PPO update path (set --n-epochs/--batch-size/--target-kl)")
    if stab.master_std_schedule is not None and args.master_log_std_init is not None:
        raise SystemExit("--master-std-schedule and --master-log-std-init are mutually exclusive")
    for w in warnings:
        print(f"[warn] {w}")
    exp.STAB = stab
    exp.WORKER_SAMPLE_ACTIONS = bool(args.worker_sample)
    if args.master_log_std_init is not None:
        from src.model.master_model import MasterModel
        MasterModel.LOG_STD_INIT = float(args.master_log_std_init)
    exp.ENV_ID = "RELintersection-v0"
    exp.EXPERIMENT_PATH = out
    exp.SAVE_MODEL_DIRECTORY = os.path.join(out, "trained_model")

    env_config = sc.make_env_config_exp5(
        collision_reward=args.collision_reward,
        arrived_reward=args.arrived_reward,
        starvation_reward=args.starvation_reward,
        high_speed_reward=args.high_speed_reward,
    )
    if args.train_manifest:
        from src.experiment.scenario_registry import apply_train_manifest
        apply_train_manifest(env_config, args.train_manifest)

    resolved = {"args": vars(args), "git_sha": git_sha(), "env_id": exp.ENV_ID,
                "hierarchy_mode": exp.HIERARCHY_MODE, "stability": stab.to_dict(),
                "env_config": env_config}
    if warnings:
        resolved["warnings"] = warnings
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(resolved, f, indent=2, default=str)

    master_model, agent_model, wrapped_env = initialize_models(exp, env_config)
    agent_logger, master_logger = setup_loggers(out)
    agent_model.set_logger(agent_logger)
    master_model.set_logger(master_logger)

    _, _, collisions, _, _, results, _ = training_loop(
        experiment=exp, env=wrapped_env, agent_model=agent_model, master_model=master_model,
    )
    if getattr(exp, "STAB_EMAS", None):
        from src.training.stability import save_checkpoint
        save_checkpoint(agent_model, master_model, out, None, exp.STAB_EMAS)
    else:
        save_models(agent_model, master_model, exp.SAVE_MODEL_DIRECTORY)

    arr = [v for v in results.get("arrival_rates", []) if v is not None]
    summary = {
        "episodes": len(arr),
        "training_collisions": int(collisions),
        "arrival_rate_avg_pct": float(np.mean(arr)) if arr else None,
        "arrival_rate_last50_pct": float(np.mean(arr[-50:])) if arr else None,
    }
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    try:
        wrapped_env.env.highway_env.close()
    except Exception:
        pass
    open(os.path.join(out, "DONE"), "w").close()
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
