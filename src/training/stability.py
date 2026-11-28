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

    def ppo_mode(self) -> bool:
        return (self.n_epochs != 1 or self.clip_range is not None
                or self.target_kl is not None or self.batch_size is not None)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["save_at"] = list(self.save_at)
        d["ppo_mode"] = self.ppo_mode()
        return d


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
    "p_margin_mean",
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


def ppo_update(policy, obs: torch.Tensor, act: torch.Tensor, old_logp: torch.Tensor,
               adv: torch.Tensor, returns: torch.Tensor, *, ent_coef: float, vf_coef: float,
               stab: StabilityConfig, diag: Optional[Dict[str, Any]] = None) -> Optional[list]:
    """
    Standard PPO-clip on one pooled batch. Advantages are normalised once over
    the whole batch (as in the legacy step). Returns [policy, value, total] of
    the last minibatch, or None if nothing was trained.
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
            values, logp, entropy = policy.evaluate_actions(obs[idx], act[idx])
            values = values.reshape(-1)
            logp = logp.reshape(-1)
            log_ratio = logp - old_logp[idx]
            ratio = torch.exp(log_ratio)
            a = adv[idx]
            pg = -torch.min(a * ratio, a * torch.clamp(ratio, 1 - clip, 1 + clip)).mean()
            vl = ((values - returns[idx]) ** 2).mean()
            el = -entropy.mean() if entropy is not None else obs.new_zeros(())
            loss = pg + vf_coef * vl + ent_coef * el
            with torch.no_grad():
                kl = float(((ratio - 1) - log_ratio).mean())
                cfs.append(float(((ratio - 1).abs() > clip).float().mean()))
            epoch_kls.append(kl)
            if stab.target_kl is not None and kl > 1.5 * float(stab.target_kl):
                stop = True
                break
            optimizer.zero_grad()
            if not torch.isfinite(loss).all():
                continue
            loss.backward()
            if diag is not None:
                p_, v_ = head_grad_norms(policy)
                gpi.append(p_)
                gvf.append(v_)
            gn = torch.nn.utils.clip_grad_norm_(policy.parameters(), stab.max_grad_norm)
            gns.append(float(gn))
            optimizer.step()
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
    return last
