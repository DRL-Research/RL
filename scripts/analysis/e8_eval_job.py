"""E8 robustness eval: scripts/eval_job.py (baseline harness) plus channel / sensing perturbations
that eval_job.py does not offer for MAPS-Q (method maps_q) runs.

The file name ends in ``eval_job.py`` on purpose: the slot gating of concurrent pipelines counts
``pgrep -f "...|eval_job.py"`` processes, and E8 jobs must be counted.

Nothing in src/ is changed; the learner instance returned by ``src.baseline.common.load_policy`` is
patched in this process only.

  --z-latency K     Workers act on the z of K steps ago; for t < K they get z_0 (the oldest z), the
                    same rule as the MAPS loop (src/training/episode_utils.py: z_history[max(0, t-K)]).
  --z-loss-p P      iid per-step broadcast loss; a lost step leaves the Workers with the LAST
                    RECEIVED z (stale z, not zero); step 0 is never lost (MAPS-loop rule). Loss
                    draws use a private RNG seeded by the episode's env_seed, so the env's own
                    random stream is untouched and every arm / seed sees the same loss pattern.
  --obs-noise-pos/-vel σ  with --noise-target:
      all      eval_job.py's flag as is: independent Gaussian noise on the Master's slots and on the
               Workers' own-state input (all observations).
      workers  same draws, but the Master reads the CLEAN global state (Worker-observation noise).
      master   only the Master's input is noisy; Workers see clean observations.
"""
from __future__ import annotations

import argparse
import os
import sys
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, os.pardir, os.pardir))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.join(_REPO, "scripts"))

import numpy as np  # noqa: E402

import eval_job as EJ  # noqa: E402

_STATE = {"clean_gs": None, "learner": None, "row_seed": None}


def patch(args, real):
    """Install the patches. ``real`` holds the perturbation values the run must record."""
    import src.baseline.common as C
    from src.training.episode_utils import _noisy

    orig_views = C.BaselineEnv.views

    def views(self):
        out = orig_views(self)
        _STATE["clean_gs"] = np.array(out[0], dtype=np.float32, copy=True)
        return out

    C.BaselineEnv.views = views
    orig_load = C.load_policy

    def load_policy(run_dir, cfg):
        act = orig_load(run_dir, cfg)
        lr = getattr(act, "__self__", None)
        _STATE["learner"] = lr
        # the eval_job.py guard has passed: record the real perturbation values from here on
        args.z_latency, args.z_loss_p = real["z_latency"], real["z_loss_p"]
        has_master = lr is not None and getattr(lr, "has_master", False)
        if (real["z_latency"] or real["z_loss_p"] or real["noise_target"] != "all") and not has_master:
            if real["z_latency"] or real["z_loss_p"]:
                raise SystemExit(f"{cfg['method']}: no Master z channel; z latency / loss do not apply")
        if not has_master:
            return act
        lr._e8_hist, lr._e8_held, lr._e8_lost, lr._e8_rng = [], None, 0, np.random.default_rng(0)
        orig_reset = lr.episode_reset

        def episode_reset():
            orig_reset()
            lr._e8_hist, lr._e8_held, lr._e8_lost = [], None, 0
            seed = _STATE["row_seed"] if _STATE["row_seed"] is not None else 0
            lr._e8_rng = np.random.default_rng(int(seed) * 1_000_003 + 8)

        lr.episode_reset = episode_reset
        orig_mi = lr._master_input

        def master_input(gs):
            tgt, sp, sv = real["noise_target"], real["obs_noise_pos"], real["obs_noise_vel"]
            if tgt == "workers" and (sp > 0 or sv > 0):
                gs = _STATE["clean_gs"]
            elif tgt == "master" and (sp > 0 or sv > 0):
                slots = np.asarray(_STATE["clean_gs"], dtype=np.float32).reshape(C.N_SLOTS, -1).copy()
                cfg_ = types.SimpleNamespace(OBS_NOISE_POS=sp, OBS_NOISE_VEL=sv)
                slots[:, :4] = _noisy(slots[:, :4], cfg_, {})   # default ranges x,y ±100 m, v ±20 m/s
                gs = slots.reshape(-1)
            return orig_mi(gs)

        lr._master_input = master_input
        orig_z = lr._z
        K, P = int(real["z_latency"]), float(real["z_loss_p"])

        def z_fn(master, s, noise=0.0):
            z = orig_z(master, s, noise)
            if K == 0 and P == 0:
                return z
            lr._e8_hist.append(z.clone())
            z_rx = lr._e8_hist[max(0, len(lr._e8_hist) - 1 - K)]
            if P > 0 and lr._e8_held is not None and lr._e8_rng.random() < P:
                z_rx = lr._e8_held
                lr._e8_lost += 1
            lr._e8_held = z_rx
            return z_rx

        lr._z = z_fn
        return act

    C.load_policy = load_policy

    orig_row = EJ.episode_row

    def episode_row(a, cfg, m, k, seed, *rest):
        row = orig_row(a, cfg, m, k, seed, *rest)
        lr = _STATE["learner"]
        row["z_packets_lost"] = int(getattr(lr, "_e8_lost", 0)) if lr is not None else 0
        row["obs_noise_pos"], row["obs_noise_vel"] = real["obs_noise_pos"], real["obs_noise_vel"]
        row["noise_target"] = real["noise_target"]
        return row

    EJ.episode_row = episode_row

    # the env seed of the coming episode, for the loss RNG: seeded right before run_episode
    orig_seed = np.random.seed

    def seed_hook(s=None):
        _STATE["row_seed"] = s
        return orig_seed(s)

    np.random.seed = seed_hook

    orig_fin = EJ.finalize

    def finalize(rows, out, a, *rest):
        a.obs_noise_pos, a.obs_noise_vel = real["obs_noise_pos"], real["obs_noise_vel"]
        return orig_fin(rows, out, a, *rest)

    EJ.finalize = finalize


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--obs-noise-pos", type=float, default=0.0)
    p.add_argument("--obs-noise-vel", type=float, default=0.0)
    p.add_argument("--noise-target", choices=("all", "workers", "master"), default="all")
    p.add_argument("--z-latency", type=int, default=0)
    p.add_argument("--z-loss-p", type=float, default=0.0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--force", action="store_true")
    a = p.parse_args(argv)
    real = {"z_latency": a.z_latency, "z_loss_p": a.z_loss_p, "noise_target": a.noise_target,
            "obs_noise_pos": a.obs_noise_pos, "obs_noise_vel": a.obs_noise_vel}
    ns = argparse.Namespace(run=a.run, manifest=a.manifest, out=a.out, proto_plan="auto", method="",
                            obs_noise_pos=a.obs_noise_pos, obs_noise_vel=a.obs_noise_vel,
                            z_latency=0, z_loss_p=0.0, master_sampled=False, reps=0, limit=a.limit,
                            force=a.force)
    if a.noise_target == "master":       # run_episode must not add noise; the Master patch does
        ns.obs_noise_pos = ns.obs_noise_vel = 0.0
    patch(ns, real)
    EJ.run(ns)


if __name__ == "__main__":
    main()
