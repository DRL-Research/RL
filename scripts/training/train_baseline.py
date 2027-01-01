"""
Train a baseline under the MAPS resubmission protocol: same env, 72-config pool
(or --train-manifest), episode budget counted in env episodes, team reward
(MAPS* ``return_min`` by default), seeds; outputs evaluable by scripts/eval_job.py.

  python scripts/training/train_baseline.py --method mappo --out runs/mappo_s0 --seed 0 --episodes 1800
  python scripts/training/train_baseline.py --method idm   --out runs/idm_s0  --seed 0   # eval-only rule

Writes config.json (incl. ``method`` and git SHA), episode_metrics.csv (MAPS columns),
summary.json, model.pt (learned methods), DONE.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, os.pardir, os.pardir))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import numpy as np
import torch

from src.baseline import METHODS
from src.baseline.common import ENV_ID, BaselineEnv, build_learner, env_config_from_args, git_sha, run_episode, \
    seed_everything
from src.baseline.mixed import MixedEnv
from src.baseline.realworld import TrainingWorld

# Per-method defaults (applied when the flag is not given on the command line).
METHOD_DEFAULTS = {
    "central_ppo": {"lr": 3e-4, "ent_coef": 0.05},
    "mappo": {"lr": 3e-4, "ent_coef": 0.05},
    "ippo": {"lr": 3e-4, "ent_coef": 0.05},
    "uncompressed": {"lr": 3e-4, "ent_coef": 0.05},
    "qmix": {"lr": 5e-4, "hidden": "128,128"},
    "vdn": {"lr": 5e-4, "hidden": "128,128"},
    "qmix_full": {"lr": 5e-4, "hidden": "128,128"},
    "vdn_full": {"lr": 5e-4, "hidden": "128,128"},
    "maps_q": {"lr": 5e-4, "hidden": "128,128"},
    "central_q": {"lr": 5e-4, "hidden": "128,128"},
    "copa": {"lr": 3e-4},
    "commnet": {"lr": 5e-4, "hidden": "128,128"},
    "tarmac": {"lr": 5e-4, "hidden": "128,128"},
    "hammer": {"lr": 3e-4, "ent_coef": 0.05},
    "coma": {"lr": 5e-4, "hidden": "128,128", "ent_coef": 0.0},
    "vn_maddpg": {"lr": 5e-4, "hidden": "128,128"},
    "ma_ga_ddpg": {"lr": 5e-4, "hidden": "64"},
    "social_attention": {"lr": 5e-4, "hidden": "64"},
    "idm": {},
}
COMMON_DEFAULTS = {"lr": 3e-4, "ent_coef": 0.05, "hidden": "256,256"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--episodes", type=int, default=1800, help="Training budget in env episodes.")
    p.add_argument("--train-manifest", default="")
    p.add_argument("--team-reward", default="return_min",
                   choices=("step_min", "mean", "return_min", "softmin", "cvar"),
                   help="Team reward aggregation (src/training/team_reward.py); MAPS* uses return_min.")
    p.add_argument("--softmin-beta", type=float, default=0.05)
    p.add_argument("--cvar-alpha", type=float, default=0.34)
    p.add_argument("--agent-reward", choices=("team", "own"), default="team",
                   help="Agent-level PPO (ippo/mappo/uncompressed): team signal or own env reward.")
    p.add_argument("--reward-scale", type=float, default=0.01,
                   help="Positive constant applied to the learning signal (objective unchanged).")
    p.add_argument("--hide-background", action="store_true",
                   help="Global state holds controlled vehicles only (= --master-hides-background).")
    p.add_argument("--agent-id", action="store_true", help="Append a one-hot vehicle id to local obs.")
    p.add_argument("--hidden", default=None, help="MLP hidden sizes, e.g. 256,256")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--gamma", type=float, default=0.99)
    # PPO
    p.add_argument("--ent-coef", type=float, default=None)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--n-epochs", type=int, default=5)
    p.add_argument("--minibatch", type=int, default=128)
    p.add_argument("--batch-episodes", type=int, default=3, help="Episodes per PPO update (MAPS: 3).")
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    # QMIX / VDN
    p.add_argument("--eps-decay-episodes", type=int, default=900)
    p.add_argument("--eps-final", type=float, default=0.05)
    p.add_argument("--q-batch", type=int, default=128, help="Transitions per TD update.")
    p.add_argument("--updates-per-episode", type=int, default=2)
    p.add_argument("--learning-starts", type=int, default=20)
    p.add_argument("--target-update-episodes", type=int, default=50)
    p.add_argument("--buffer-transitions", type=int, default=100_000)
    p.add_argument("--mixer-embed", type=int, default=32)
    p.add_argument("--q-grad-clip", type=float, default=10.0)
    p.add_argument("--no-double-q", action="store_true")
    # MAPS-Q (maps_q): Master M(s) -> z, trained end-to-end by the TD loss
    p.add_argument("--mixer", choices=("vdn", "qmix"), default="vdn", help="maps_q / central_q mixer.")
    p.add_argument("--embedding-size", type=int, default=4, help="maps_q: dimension d of z.")
    p.add_argument("--master-lr", type=float, default=None, help="maps_q: Master lr; copa: coach + posterior lr (default: --lr).")
    p.add_argument("--z-noise", type=float, default=0.0,
                   help="maps_q: Gaussian σ added to z when acting and in the online TD forward.")
    # MAPS-Q v3 (all off by default)
    p.add_argument("--z-residual", action="store_true", help="maps_q: Q = base(o) + delta(o,z), delta zero-init.")
    p.add_argument("--z-dropout", type=float, default=0.0, help="maps_q: P(z zeroed per sample) in training.")
    p.add_argument("--z-train-latency", type=int, default=0, help="maps_q / hammer / copa / central_q (its commands): per-episode message delay drawn from 0..K steps in training.")
    p.add_argument("--z-train-loss", type=float, default=0.0, help="same methods: per-episode message loss rate drawn from [0, P] in training.")
    p.add_argument("--train-noise-pos", type=float, default=0.0, help="Sensing noise in training, m: level per episode from [0, P] (src/baseline/realworld.py).")
    p.add_argument("--train-noise-vel", type=float, default=0.0, help="Same for speeds, m/s.")
    p.add_argument("--train-dyn", type=float, default=0.0, help="Per-car acceleration gain from U[1 - S, 1 + S] in training.")
    p.add_argument("--train-uncontrolled", type=int, default=0, help="0..K cars per training episode follow the IDM rule.")
    p.add_argument("--label-at-use", action="store_true", help="maps_q / central_q: train a late message towards the scheduler's decision for the step that uses it.")
    p.add_argument("--z-warmup-frac", type=float, default=0.0, help="maps_q: z = 0 for this fraction of episodes.")
    p.add_argument("--per-agent-z", action="store_true", help="maps_q: Master outputs one z_i per controlled car.")
    p.add_argument("--mixer-z", action="store_true", help="maps_q + qmix mixer: hyper-net conditioned on z, not s.")
    p.add_argument("--z-period", type=int, default=1, help="maps_q / copa: Master (coach) refreshes z every k steps (held).")
    p.add_argument("--z-ib", type=float, default=0.0, help="maps_q: beta * E[z^2] bottleneck penalty.")
    p.add_argument("--master-aux", type=float, default=0.0,
                   help="maps_q + --per-agent-z: weight of the self-supervised arrival-order loss on z_i.")
    p.add_argument("--aux-target", choices=("order", "sched", "both"), default="order",
                   help="maps_q --master-aux target: order = arrival rank/gap regression (default); "
                        "sched = BCE on the FCFS reservation scheduler's go/yield decision per car, "
                        "computed while acting (training-time target only); both = sum, two heads")
    p.add_argument("--aux-fcfs-margin", type=float, default=0.25,
                   help="--aux-target sched/both: FCFS margin (s); default = E5 tune.json selection")
    p.add_argument("--aux-fcfs-box", type=float, default=11.0,
                   help="--aux-target sched/both: FCFS conflict-box half-size (m); default = E5 tune.json")
    p.add_argument("--aux-corrupt", type=float, default=0.0,
                   help="--aux-target sched/both: the scheduler that makes the labels is wrong with this probability "
                        "per car (src/baseline/weak_sched.py); arrival-order labels stay clean")
    p.add_argument("--aux-corrupt-hold", type=int, default=4, help="--aux-corrupt, random mode: steps a mistake lasts")
    p.add_argument("--aux-corrupt-mode", choices=("random", "fixed"), default="random",
                   help="--aux-corrupt: random = mistakes independent of the state; fixed = the same situation is "
                        "always labelled wrongly (table drawn from --seed)")
    p.add_argument("--imitate", choices=("none", "sched"), default="none",
                   help="maps_q: train the same networks only to copy the scheduler's actions (DAgger, cross-entropy, "
                        "no reward; src/baseline/qmix.py docstring). Uses --aux-fcfs-margin / --aux-fcfs-box")
    p.add_argument("--guide-weight", type=float, default=0.0,
                   help="maps_q: guided MAPS. Adds a copying loss (large margin on the scheduler's action) to the TD loss, at this weight at the start")
    p.add_argument("--guide-final", type=float, default=0.0, help="--guide-weight: the weight it falls to (linearly)")
    p.add_argument("--guide-episodes", type=int, default=6000, help="--guide-weight: episodes over which it falls")
    p.add_argument("--guide-margin", type=float, default=0.1, help="--guide-weight: margin in units of the scaled return")
    p.add_argument("--aux-pretrain-episodes", type=int, default=0,
                   help="maps_q: for the first N episodes the TD loss does not update the Master "
                        "(z detached on the TD path); Master + aux head trained by the aux loss only")
    p.add_argument("--aux-warmup-episodes", type=int, default=0,
                   help="maps_q: ramp the aux weight linearly from 0 to --master-aux over M episodes")
    p.add_argument("--z-override", choices=("none", "zero", "random"), default="none",
                   help="maps_q: zero -> z ≡ 0 (no channel), random -> z ~ U(-1,1) iid per step "
                        "(train and, via eval_job --proto-plan auto, eval).")
    # central_q (src/baseline/qmix.py CentralQ) and copa (src/baseline/copa.py)
    p.add_argument("--central-width", type=int, default=64, help="central_q: attention encoder width")
    p.add_argument("--central-layers", type=int, default=2, help="central_q: attention encoder layers")
    p.add_argument("--copa-hidden", type=int, default=128, help="copa: hidden size of every module (paper: 128)")
    p.add_argument("--copa-lambda1", type=float, default=0.001,
                   help="copa: weight of the variational term -log q(z | next T steps, s) (paper: 0.001)")
    p.add_argument("--copa-lambda2", type=float, default=0.0001,
                   help="copa: weight of the strategy's entropy bonus (paper: 0.0001)")
    # COMA / MADDPG family (src/baseline/classic.py)
    p.add_argument("--critic-lr", type=float, default=None, help="coma / *_maddpg / *_ddpg: critic lr (default: --lr).")
    p.add_argument("--critic-hidden", default="128,128", help="coma / *_maddpg / *_ddpg: critic MLP sizes")
    p.add_argument("--noise-init", type=float, default=1.0, help="*_maddpg / *_ddpg: Gumbel exploration scale at the start")
    p.add_argument("--noise-final", type=float, default=1.0, help="*_maddpg / *_ddpg: scale at the end of training (linear)")
    p.add_argument("--tau", type=float, default=0.01, help="*_maddpg / *_ddpg: soft target update rate")
    # IDM
    # ── P0 (z-coordination plan): sensing, MAPS variants and controls, communication ──
    p.add_argument("--own-obs", choices=("abs", "ego", "egof"), default="abs",
                   help="own-state block of every agent input: abs = [x, y, vx, vy] (default); ego = "
                        "rotation-invariant [r, v_radial, v_tangential, speed] (does not identify the config)")
    p.add_argument("--sense-radius", type=float, default=None,
                   help="local-sensing obs: own state ++ relative states of other cars within R metres "
                        "(inf = all cars, the privileged learner). Default: own state only.")
    p.add_argument("--master-arch", choices=("mlp", "attn"), default="mlp",
                   help="maps_q Master: MLP over the flat global state, or attention over slots "
                        "(with --per-agent-z: z_i read out at controlled slot i)")
    p.add_argument("--worker-arch", choices=("mlp", "attn"), default="mlp",
                   help="value methods: per-car Q-net = MLP on the flat obs, or attention over the own "
                        "state and sensed neighbours (permutation-invariant; masks empty slots)")
    p.add_argument("--z-discrete", type=int, default=0,
                   help="maps_q: K>0 = discrete plan tokens (straight-through Gumbel-softmax, K codes "
                        "embedded to --embedding-size); 0 = continuous tanh z")
    p.add_argument("--intent", action="store_true",
                   help="E6: announced turns in the Master slots' id field (global state), so the Master, "
                        "the mixer state and 'full'-observation methods see every car's intention")
    p.add_argument("--shared-aux", action="store_true",
                   help="maps_q with one broadcast z (no --per-agent-z): --master-aux heads read every "
                        "car's targets from the single z")
    p.add_argument("--agent-aux", type=float, default=0.0,
                   help="qmix / vdn / central_q: weight of MAPS's label losses (--aux-target) on the last hidden layer of the car's own Q-net")
    p.add_argument("--mix-layouts", default="",
                   help="train on several car counts: comma list of layouts (e.g. SC8RW,SC10RW); every episode "
                        "draws one uniformly and plays its <split>_train.csv configs, with the cars in random "
                        "rows of this process's N_CTRL rows (src/baseline/mixed.py)")
    p.add_argument("--master-canon", action="store_true",
                   help="maps_q: rotate the Master's global state so controlled car 0 starts on the +x axis")
    p.add_argument("--z-control", choices=("none", "randproj", "shuffled"), default="none",
                   help="maps_q controls: randproj = frozen random Master (z = fixed random projection "
                        "of s); shuffled = z computed from another episode's state at train and eval")
    p.add_argument("--msg-dim", type=int, default=4, help="commnet / tarmac / hammer message size")
    p.add_argument("--comm-rounds", type=int, default=1, help="commnet / tarmac communication rounds")
    p.add_argument("--hammer-variant", choices=("v2", "v3"), default="v3",
                   help="hammer: v3 = message through the regularisation unit Logistic(N(m, sigma)); v2 = m itself")
    p.add_argument("--hammer-relu", action="store_true", help="hammer: ReLU hidden layers instead of the paper's tanh")
    p.add_argument("--hammer-sigma", type=float, default=0.2, help="hammer v3: channel noise in training")
    p.add_argument("--idm-headway", type=float, default=1.5)
    p.add_argument("--idm-radius", type=float, default=50.0)
    p.add_argument("--idm-box", type=float, default=10.0)
    # env reward (identical defaults to train_single_master.py)
    p.add_argument("--collision-reward", type=float, default=-300)
    p.add_argument("--arrived-reward", type=float, default=50)
    p.add_argument("--starvation-reward", type=float, default=-5)
    p.add_argument("--high-speed-reward", type=float, default=5)
    p.add_argument("--log-every", type=int, default=100)
    args = p.parse_args(argv)
    if args.aux_corrupt and args.method not in ("maps_q", "qmix", "vdn", "central_q"):
        p.error(f"--aux-corrupt: {args.method} has no scheduler labels")
    if args.imitate != "none" and args.method not in ("maps_q", "central_q"):
        p.error("--imitate needs --method maps_q or central_q")
    if args.guide_weight and args.method != "maps_q":
        p.error("--guide-weight needs --method maps_q")
    for k, v in {**COMMON_DEFAULTS, **METHOD_DEFAULTS[args.method]}.items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    return args


CKPT = "ckpt.pt"


def _rng_state():
    return {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state()}


def _set_rng_state(st):
    random.setstate(st["py"])
    np.random.set_state(st["np"])
    torch.set_rng_state(st["torch"])


def save_ckpt(out, state):
    """Atomic: write to a temp file, then rename (a kill mid-write leaves the previous checkpoint)."""
    tmp = os.path.join(out, CKPT + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, os.path.join(out, CKPT))


def save_snapshot(out, ep, learner):
    """Weights at episode ep as a self-contained run dir that scripts/eval_job.py --run can load.
    Reads only the learner's state (no RNG draws), so the training stream is unchanged."""
    d = os.path.join(out, f"snap_{ep}")
    os.makedirs(d, exist_ok=True)
    torch.save(learner.state_dict(), os.path.join(d, "model.pt.tmp"))
    os.replace(os.path.join(d, "model.pt.tmp"), os.path.join(d, "model.pt"))
    with open(os.path.join(out, "config.json")) as f:
        cfg = json.load(f)
    cfg["snapshot_episode"] = ep
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2, default=str)
    for m in ("DONE", "JOB_DONE"):
        open(os.path.join(d, m), "w").close()


def load_ckpt(out):
    p = os.path.join(out, CKPT)
    if not os.path.exists(p):
        return None
    with open(p, "rb") as f:
        return pickle.load(f)


def main(argv=None) -> None:
    args = parse_args(argv)
    torch.set_num_threads(1)
    out = os.path.abspath(args.out)
    if os.path.exists(os.path.join(out, "DONE")):
        print(f"[skip] {out} already has DONE")
        return
    os.makedirs(out, exist_ok=True)
    seed_everything(args.seed)
    a = vars(args)
    env_config = env_config_from_args(a, args.train_manifest)
    learner = build_learner(args.method, a)
    if args.method in ("maps_q", "hammer") and a.get("master_lr") is None:
        a["master_lr"] = a["lr"]
    resolved = {"method": args.method, "args": a, "git_sha": git_sha(), "env_id": ENV_ID,
                "hierarchy_mode": "baseline", "env_config": env_config,
                "param_counts": learner.param_counts()}
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(resolved, f, indent=2, default=str)

    # Checkpoint / resume (MAPS_CKPT_EVERY=N episodes; env var, so job hashes and config.json args are
    # unchanged). The checkpoint pickles the learner (nets, optimisers, replay buffer, counters), the env
    # (incl. its own RNG) and the python/numpy/torch global RNG states, so a resumed run continues the
    # same random stream as an uninterrupted one (tests/test_ckpt_resume.py checks bit-identity).
    ckpt_every = int(os.environ.get("MAPS_CKPT_EVERY", "0") or 0)
    # MAPS_SNAPSHOT_AT="2000,4000,8000": also save <out>/snap_<ep>/{model.pt,config.json,DONE} at those
    # episodes (env var, so job hashes and config.json args are unchanged; training itself is untouched).
    snap_at = {int(x) for x in os.environ.get("MAPS_SNAPSHOT_AT", "").split(",") if x.strip()}
    t0 = time.time()
    rows, arr = [], []
    if args.method != "idm":
        if args.mix_layouts:
            env = MixedEnv(args.mix_layouts.split(","), a, args.train_manifest)
        else:
            env = BaselineEnv(env_config, sees_background=not args.hide_background)
        last, start = None, 1
        ck = load_ckpt(out) if ckpt_every else None
        if ck is not None and ck["episodes_total"] == args.episodes and ck["seed"] == args.seed:
            env.close()
            learner, env, rows, arr, last = ck["learner"], ck["env"], ck["rows"], ck["arr"], ck["last"]
            _set_rng_state(ck["rng"])
            start = ck["ep"] + 1
            t0 -= ck["elapsed"]
            print(f"[resume] {out} from episode {ck['ep']}", flush=True)
            with open(os.path.join(out, "resumed.json"), "a") as f:
                f.write(json.dumps({"from_episode": ck["ep"], "time": time.time()}) + "\n")
        world = getattr(learner, "training_world", None) or TrainingWorld.from_args(a, learner)
        if world is not None:
            if args.mix_layouts:
                raise SystemExit("--train-noise / --train-dyn / --train-uncontrolled do not support --mix-layouts")
            learner.training_world, world.inner = world, env.inner
        for ep in range(start, args.episodes + 1):
            reward, _, steps, crashed, arrival, traj, info = (MixedEnv.run_episode if args.mix_layouts else run_episode)(
                env, learner.act if world is None else world.act, team_mode=args.team_reward, softmin_beta=args.softmin_beta,
                cvar_alpha=args.cvar_alpha)
            stats = learner.observe(traj if world is None else world.finish(traj))
            last = stats or last
            rows.append(f"{ep},{reward:.6f},{arrival:.6f},{int(crashed)},{info['scenario_index']},"
                        f"{info['static_placed']},{info['n_background_observed']},{steps},"
                        f"{int(info['truncated'])},{info['arrived']},{info['team_return']:.6f}")
            arr.append(arrival)
            if args.log_every and ep % args.log_every == 0:
                print(f"[{args.method}] ep {ep} arrival(last {args.log_every})="
                      f"{np.mean(arr[-args.log_every:]):.1f}% {json.dumps(last)} t={time.time() - t0:.0f}s",
                      flush=True)
            if ep in snap_at:   # MAPS_SNAPSHOT_AT: keep the weights at these episodes (C7 learning curve)
                save_snapshot(out, ep, learner)
            if ckpt_every and ep % ckpt_every == 0 and ep < args.episodes:
                save_ckpt(out, {"ep": ep, "episodes_total": args.episodes, "seed": args.seed, "learner": learner,
                                "env": env, "rows": rows, "arr": arr, "last": last, "rng": _rng_state(),
                                "elapsed": time.time() - t0})
                if int(os.environ.get("MAPS_CKPT_EXIT_AT", "0") or 0) == ep:   # test hook: simulate a kill
                    sys.exit(75)
        learner.finish()
        env.close()
        torch.save(learner.state_dict(), os.path.join(out, "model.pt"))
    with open(os.path.join(out, "episode_metrics.csv"), "w") as f:
        f.write("episode,reward,arrival_pct,collision,scenario_index,static_placed,n_background_observed,"
                "steps,truncated,arrived,team_return\n")
        f.write("\n".join(rows) + ("\n" if rows else ""))
    cols = [r.split(",") for r in rows]
    summary = {
        "method": args.method,
        "episodes": len(arr),
        "training_collisions": int(sum(int(c[3]) for c in cols)),
        "arrival_rate_avg_pct": float(np.mean(arr)) if arr else None,
        "arrival_rate_last50_pct": float(np.mean(arr[-50:])) if arr else None,
        "wallclock_min": round((time.time() - t0) / 60, 2),
    }
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    open(os.path.join(out, "DONE"), "w").close()
    if os.path.exists(os.path.join(out, CKPT)):
        os.remove(os.path.join(out, CKPT))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
