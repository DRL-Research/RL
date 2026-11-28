"""
Optional stability knobs for the single-Master training path.

Everything here is opt-in: an ``Experiment`` without a ``STAB`` attribute (or
with ``StabilityConfig()`` defaults) takes exactly the legacy code path, so old
configs reproduce bit-for-bit.

Knobs (all exposed as CLI flags of ``scripts/training/train_single_master.py``):
  lr_schedule / lr_floor   linear LR anneal of Master and Workers to ``lr_floor × lr0``.
  reward_scale             multiply every reward stored in Master/Worker buffers.
  n_epochs / clip_range /  switch the single full-batch policy-gradient step to a
  target_kl / batch_size   clipped-surrogate PPO update (several epochs, minibatches,
                           KL early stop). The three Worker buffers are pooled.
  max_grad_norm            global gradient-norm clip (legacy 0.5).
  ema                      Polyak average of the policy weights; the saved
                           ``trained_model_*`` checkpoint holds the average and the
                           raw final weights go to ``trained_model_raw_*``.
  save_at                  write ``ckpt_ep<k>/`` checkpoints (+ config.json) mid-run.
  worker_sample            Workers sample their action during training (legacy: argmax).
  fix_worker_logprob       Evaluate Worker log-probs on flattened integer actions. The
                           legacy step passes (T,1) float actions to a Categorical over T
                           states, which broadcasts to T×T; taking row 0 means every
                           transition's advantage multiplies log π(a_0 | s_j), the log-prob
                           of the FIRST buffered action, not its own. (Always on in PPO mode.)
  diag                     per-update diagnostics written to ``ppo_diag.csv``.

v2 knobs (also opt-in; see ``separate_backward`` / ``DiffZ`` below):
  separate_clip            back-propagate the policy loss (pg + entropy) and the value
                           loss in two passes and clip EACH gradient to ``max_grad_norm``
                           before summing them into one optimiser step (Worker and Master).
                           The norm of each pass is taken over every parameter it touches,
                           so the Master's shared ResNet feature extractor receives
                           clip(grad_pi) + clip(grad_vf) (the Worker has separate pi/vf
                           MLPs and a parameter-free extractor, so there it is an exact
                           actor/critic split).
  master_std_schedule      (start, end): the Master's Gaussian std is not learned; log_std
                           is overwritten (requires_grad=False) with a linear schedule in
                           std units, START at episode 0 → END at the last episode. It is set
                           once per rollout batch (before the batch's first episode), so all
                           transitions of a batch and the PPO update on them share one std.
  diff_z                   differentiable channel: in the Worker PPO update z is recomputed
                           as clip(mu_M(s_t) + sigma_t * eps_t) with the rollout's eps_t and
                           sigma_t (reparameterisation), so the Worker loss back-propagates
                           into the Master's mean network, stepped by the Master optimiser.
                           The clip is straight-through (forward = clamp, backward = identity).
  diff_z_master_pg         0 drops the Master's own policy-gradient (+entropy) term; its
                           value head is still trained.
"""

from __future__ import annotations

import copy
import csv
import os
import shutil
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch


@dataclass
class StabilityConfig:
    lr_schedule: str = "constant"        # constant | linear
    lr_floor: float = 0.0                # final lr as a fraction of the initial lr (linear)
    reward_scale: float = 1.0
    n_epochs: int = 1
    clip_range: Optional[float] = None
    target_kl: Optional[float] = None
    batch_size: Optional[int] = None
    max_grad_norm: float = 0.5
    ema: float = 0.0                     # 0 = off; else decay per update
    save_at: Sequence[int] = field(default_factory=tuple)
    worker_sample: bool = False
    fix_worker_logprob: bool = False     # PPO mode always uses the correct log-prob
    diag: bool = False
    separate_clip: bool = False
    master_std_schedule: Optional[Sequence[float]] = None   # (start_std, end_std) or None
    diff_z: bool = False
    diff_z_master_pg: bool = True

    def ppo_mode(self) -> bool:
        return (self.n_epochs != 1 or self.clip_range is not None
                or self.target_kl is not None or self.batch_size is not None)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["save_at"] = list(self.save_at)
        d["ppo_mode"] = self.ppo_mode()
        if self.master_std_schedule is not None:
            d["master_std_schedule"] = list(self.master_std_schedule)
        return d


def parse_std_schedule(spec: str):
    """'1.0:0.05' → (1.0, 0.05); '' / None → None."""
    if not spec:
        return None
    a, b = str(spec).split(":")
    a, b = float(a), float(b)
    if a <= 0 or b <= 0:
        raise ValueError("--master-std-schedule values must be > 0 (std units)")
    return (a, b)


def scheduled_master_std(stab: StabilityConfig, episode0: int, total: int) -> float:
    """Linear std from start (episode0 = 0) to end (episode0 = total-1). The trainer passes
    total = budget - episodes_per_update + 1, so the last rollout batch (starting at
    episode0 = budget - episodes_per_update) runs exactly at END."""
    a, b = stab.master_std_schedule
    frac = min(1.0, max(0.0, episode0 / max(1, total - 1)))
    return float(a + (b - a) * frac)


def apply_master_std(master_model, std: float) -> None:
    """Overwrite the Master's log_std with log(std) and keep it out of the optimiser."""
    pol = master_model.model.policy
    with torch.no_grad():
        pol.log_std.data.fill_(float(np.log(std)))
    pol.log_std.requires_grad_(False)
    pol.log_std.grad = None
    master_model.fixed_log_std = True


def get_stab(experiment) -> StabilityConfig:
    s = getattr(experiment, "STAB", None)
    return s if isinstance(s, StabilityConfig) else StabilityConfig()


# ── learning-rate schedule ────────────────────────────────────────────────────

def lr_factor(stab: StabilityConfig, episode: int, total: int) -> float:
    if stab.lr_schedule == "constant":
        return 1.0
    if stab.lr_schedule == "linear":
        frac = min(1.0, max(0.0, episode / max(1, total)))
        return stab.lr_floor + (1.0 - stab.lr_floor) * (1.0 - frac)
    raise ValueError(f"unknown lr schedule {stab.lr_schedule!r}")


def set_lr(optimizer, lr: float) -> None:
    for g in optimizer.param_groups:
        g["lr"] = lr


# ── EMA of policy weights ─────────────────────────────────────────────────────

class PolicyEMA:
    """Polyak average of a torch module's floating-point state (params + buffers)."""

    def __init__(self, module: torch.nn.Module, decay: float):
        self.decay = float(decay)
        self.module = module
        self.shadow = {k: v.detach().clone() for k, v in module.state_dict().items()}

    @torch.no_grad()
    def update(self) -> None:
        d = self.decay
        for k, v in self.module.state_dict().items():
            if torch.is_floating_point(v):
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v)

    def swap_in(self) -> Dict[str, torch.Tensor]:
        """Load EMA weights into the module; return the raw weights for ``restore``."""
        raw = {k: v.detach().clone() for k, v in self.module.state_dict().items()}
        self.module.load_state_dict(self.shadow)
        return raw

    def restore(self, raw: Dict[str, torch.Tensor]) -> None:
        self.module.load_state_dict(raw)


def save_checkpoint(agent_model, master_model, out_dir: str, config_src: Optional[str],
                    emas: Optional[List[PolicyEMA]] = None) -> None:
    """
    Write ``out_dir/trained_model_{agent,master}.pth`` (EMA weights if ``emas``)
    and, with EMA, also ``trained_model_raw_{agent,master}.pth``. Copies
    ``config.json`` so ``scripts/eval_job.py --run out_dir`` works.
    """
    from src.model.model_handler import save_models

    os.makedirs(out_dir, exist_ok=True)
    if emas:
        save_models(agent_model, master_model, os.path.join(out_dir, "trained_model_raw"))
        raws = [e.swap_in() for e in emas]
        try:
            save_models(agent_model, master_model, os.path.join(out_dir, "trained_model"))
        finally:
            for e, r in zip(emas, raws):
                e.restore(r)
    else:
        save_models(agent_model, master_model, os.path.join(out_dir, "trained_model"))
    if config_src and os.path.exists(config_src):
        dst = os.path.join(out_dir, "config.json")
        if os.path.abspath(dst) != os.path.abspath(config_src):
            shutil.copyfile(config_src, dst)


# ── diagnostics ───────────────────────────────────────────────────────────────

DIAG_COLS = [
    "episode", "who", "lr", "n_samples", "ret_mean", "ret_std", "val_mean", "adv_raw_std",
    "value_loss", "policy_loss", "entropy", "grad_norm", "grad_norm_pi", "grad_norm_vf",
    "clip_coef", "approx_kl", "clip_frac", "epochs_run", "master_std", "p_act1_mean",
    "p_margin_mean", "grad_norm_master_dz",
]


class DiagLogger:
    def __init__(self, path: str):
        self.path = path
        self.rows: List[Dict[str, Any]] = []
        self.episode = -1
        with open(path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=DIAG_COLS).writeheader()

    def add(self, row: Dict[str, Any]) -> None:
        row = dict(row)
        row.setdefault("episode", self.episode)
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=DIAG_COLS, extrasaction="ignore").writerow(row)


def head_grad_norms(policy) -> tuple[float, float]:
    """(‖∇‖ policy-only params, ‖∇‖ value-only params); shared trunk counted in neither."""
    pi, vf = 0.0, 0.0
    for name, p in policy.named_parameters():
        if p.grad is None:
            continue
        g = float(p.grad.detach().pow(2).sum())
        if "value" in name or name.startswith("vf_"):
            vf += g
        elif "policy_net" in name or name.startswith("action_net") or name == "log_std":
            pi += g
    return pi ** 0.5, vf ** 0.5


def dist_stats(policy, obs: torch.Tensor) -> Dict[str, float]:
    out: Dict[str, float] = {}
    with torch.no_grad():
        dist = policy.get_distribution(obs)
        d = dist.distribution
        if hasattr(d, "probs") and d.probs.dim() == 2 and d.probs.shape[-1] == 2:
            p1 = d.probs[:, 1]
            out["p_act1_mean"] = float(p1.mean())
            out["p_margin_mean"] = float((p1 - 0.5).abs().mean())
        if hasattr(policy, "log_std"):
            out["master_std"] = float(policy.log_std.exp().mean())
    return out


# ── clipped-surrogate PPO update ──────────────────────────────────────────────

def discrete_actions(policy, act: torch.Tensor) -> torch.Tensor:
    """(T,1) float → (T,) long for Discrete action spaces (what SB3's own PPO.train does)."""
    from gymnasium import spaces
    if isinstance(getattr(policy, "action_space", None), spaces.Discrete):
        return act.long().flatten()
    return act


def _clip_coef(norm: torch.Tensor, max_norm: float) -> torch.Tensor:
    # identical to torch.nn.utils.clip_grad_norm_
    return torch.clamp(max_norm / (norm + 1e-6), max=1.0)


def separate_backward(loss_pi: torch.Tensor, loss_vf: torch.Tensor, groups: List[List[torch.nn.Parameter]],
                      max_norm: float) -> List[tuple]:
    """
    Two backward passes; for each parameter group, grad = clip(∇loss_pi) + clip(∇loss_vf),
    each clipped to ``max_norm`` by its own L2 norm over the group. Returns, per group,
    (pre-clip norm of the summed gradient, ‖∇loss_pi‖, ‖∇loss_vf‖) as floats.
    Grads must be zeroed by the caller beforehand.
    """
    loss_pi.backward(retain_graph=True)
    g_pi = [[None if p.grad is None else p.grad.detach().clone() for p in ps] for ps in groups]
    for ps in groups:
        for p in ps:
            p.grad = None
    loss_vf.backward()
    out = []
    for ps, gp in zip(groups, g_pi):
        gv = [None if p.grad is None else p.grad.detach().clone() for p in ps]
        sq = lambda gs: sum((g.pow(2).sum() for g in gs if g is not None), torch.zeros(()))
        n_pi, n_vf = sq(gp).sqrt(), sq(gv).sqrt()
        tot = [a if b is None else (b if a is None else a + b) for a, b in zip(gp, gv)]
        n_tot = sq(tot).sqrt()
        c_pi, c_vf = _clip_coef(n_pi, max_norm), _clip_coef(n_vf, max_norm)
        for p, a, b in zip(ps, gp, gv):
            if a is None and b is None:
                p.grad = None
                continue
            g = torch.zeros_like(p)
            if a is not None:
                g = g + a * c_pi
            if b is not None:
                g = g + b * c_vf
            p.grad = g
        out.append((float(n_tot), float(n_pi), float(n_vf)))
    return out


class DiffZ:
    """
    Differentiable-channel context for one Worker PPO update.

    ``s`` (N, obs_M) preprocessed Master inputs, ``eps`` (N, d) the standard-normal noise
    used at rollout and ``sigma`` (N, d) the rollout std, all aligned with the pooled
    Worker batch. ``z_slice`` = columns of the Worker obs that hold z.
    """

    def __init__(self, master_policy, s, eps, sigma, z_slice: slice, max_norm: float):
        self.policy = master_policy
        self.s, self.eps, self.sigma = s, eps, sigma
        self.z_slice = z_slice
        self.max_norm = float(max_norm)
        self.optimizer = master_policy.optimizer
        self.params = [p for p in master_policy.parameters() if p.requires_grad]
        self.norms: List[float] = []

    def obs(self, idx, worker_obs: torch.Tensor) -> torch.Tensor:
        mu = self.policy.get_distribution(self.s[idx]).distribution.mean
        z_raw = mu + self.sigma[idx] * self.eps[idx]
        # straight-through clip: forward value is exactly clamp(z_raw), gradient is identity
        z = z_raw.detach().clamp(-1.0, 1.0) + (z_raw - z_raw.detach())
        sl = self.z_slice
        return torch.cat([worker_obs[:, :sl.start], z, worker_obs[:, sl.stop:]], dim=1)

    def zero_grad(self):
        self.optimizer.zero_grad()

    def step(self, preclip_norm: Optional[float] = None):
        if preclip_norm is None:
            preclip_norm = float(torch.nn.utils.clip_grad_norm_(self.params, self.max_norm))
        self.norms.append(preclip_norm)
        self.optimizer.step()


def ppo_update(policy, obs: torch.Tensor, act: torch.Tensor, old_logp: torch.Tensor,
               adv: torch.Tensor, returns: torch.Tensor, *, ent_coef: float, vf_coef: float,
               stab: StabilityConfig, diag: Optional[Dict[str, Any]] = None,
               diffz: Optional[DiffZ] = None, use_pg: bool = True) -> Optional[list]:
    """
    Standard PPO-clip on one pooled batch. Advantages are normalised once over
    the whole batch (as in the legacy step). Returns [policy, value, total] of
    the last minibatch, or None if nothing was trained.

    ``diffz``: the Worker obs' z columns are recomputed with gradient from the Master's
    mean network (old_logp stays the rollout's), and the Master is stepped as well.
    ``use_pg=False``: value-only update (``--diff-z-master-pg 0`` for the Master).
    """
    from src.training.training_loop_utils import _normalize_advantages_ppo

    n = int(obs.shape[0])
    if n == 0:
        return None
    act = discrete_actions(policy, act)
    clip = 0.2 if stab.clip_range is None else float(stab.clip_range)
    bs = n if not stab.batch_size else min(n, int(stab.batch_size))
    adv = _normalize_advantages_ppo(torch.nan_to_num(adv, nan=0.0, posinf=0.0, neginf=0.0))
    optimizer = policy.optimizer
    last = None
    kls, cfs, gns, gpi, gvf = [], [], [], [], []
    epochs_run = 0
    stop = False
    for _ in range(max(1, int(stab.n_epochs))):
        perm = torch.randperm(n) if bs < n else torch.arange(n)
        epoch_kls = []
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            o = diffz.obs(idx, obs[idx]) if diffz is not None else obs[idx]
            values, logp, entropy = policy.evaluate_actions(o, act[idx])
            values = values.reshape(-1)
            logp = logp.reshape(-1)
            log_ratio = logp - old_logp[idx]
            ratio = torch.exp(log_ratio)
            a = adv[idx]
            pg = -torch.min(a * ratio, a * torch.clamp(ratio, 1 - clip, 1 + clip)).mean()
            vl = ((values - returns[idx]) ** 2).mean()
            el = -entropy.mean() if entropy is not None else obs.new_zeros(())
            if use_pg:
                loss = pg + vf_coef * vl + ent_coef * el
            else:
                loss = vf_coef * vl
            with torch.no_grad():
                kl = float(((ratio - 1) - log_ratio).mean())
                cfs.append(float(((ratio - 1).abs() > clip).float().mean()))
            epoch_kls.append(kl)
            if stab.target_kl is not None and kl > 1.5 * float(stab.target_kl):
                stop = True
                break
            optimizer.zero_grad()
            if diffz is not None:
                diffz.zero_grad()
            if not torch.isfinite(loss).all():
                continue
            if stab.separate_clip:
                groups = [[p for p in policy.parameters() if p.requires_grad]]
                if diffz is not None:
                    groups.append(diffz.params)
                lp = (pg + ent_coef * el) if use_pg else None
                if lp is None:
                    # value-only loss: a single pass, clipped as the critic gradient
                    (vf_coef * vl).backward()
                    n = float(torch.nn.utils.clip_grad_norm_(groups[0], stab.max_grad_norm))
                    res = [(n, 0.0, n)]
                    if diffz is not None:
                        res.append((float(torch.nn.utils.clip_grad_norm_(groups[1], stab.max_grad_norm)),
                                    0.0, 0.0))
                else:
                    res = separate_backward(lp, vf_coef * vl, groups, stab.max_grad_norm)
                gns.append(res[0][0])
                gpi.append(res[0][1])
                gvf.append(res[0][2])
                optimizer.step()
                if diffz is not None:
                    diffz.step(preclip_norm=res[1][0])
            else:
                loss.backward()
                if diag is not None:
                    p_, v_ = head_grad_norms(policy)
                    gpi.append(p_)
                    gvf.append(v_)
                gn = torch.nn.utils.clip_grad_norm_(policy.parameters(), stab.max_grad_norm)
                gns.append(float(gn))
                optimizer.step()
                if diffz is not None:
                    diffz.step()
            last = [float(pg), float(vl), float(loss)]
        kls.extend(epoch_kls)
        epochs_run += 1
        if stop:
            break
    if diag is not None:
        diag.update({
            "value_loss": last[1] if last else None, "policy_loss": last[0] if last else None,
            "grad_norm": float(np.mean(gns)) if gns else None,
            "grad_norm_pi": float(np.mean(gpi)) if gpi else None,
            "grad_norm_vf": float(np.mean(gvf)) if gvf else None,
            "approx_kl": float(np.mean(kls)) if kls else None,
            "clip_frac": float(np.mean(cfs)) if cfs else None,
            "epochs_run": epochs_run,
        })
        if diffz is not None and diffz.norms:
            diag["grad_norm_master_dz"] = float(np.mean(diffz.norms))
    return last
