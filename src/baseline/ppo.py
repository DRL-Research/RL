"""
PPO family baselines (plain torch, on-policy, clip 0.2, GAE).

  central_ppo   actor  π(a_1..a_3 | s) = Π_i Bern(a_i; σ(f(s)_i)), s = 25-D global state;
                critic V(s). One trajectory per episode; the joint log-prob / entropy
                sum only over still-active vehicles (an arrived vehicle's action is a no-op).
  mappo         shared actor π(a_i | o_i), o_i = own 4-D state (MAPS Worker without z);
                centralised critic V(s, onehot(i)) (agent-specific global state, MAPPO "EP+id").
  ippo          shared actor π(a_i | o_i) and shared critic V(o_i), same o_i.
  uncompressed  IPPO with o_i = [own 4-D state, 25-D global state] (MAPS Worker with z
                replaced by the full Master input).

Agent-level methods use the MAPS Worker transition semantics: vehicle i contributes
transitions while it is active; its trajectory terminates when it arrives or the
episode terminates (crash / all arrived) and is bootstrapped at the time limit.
Every transition carries the team reward (``--agent-reward team``, the MAPS*
``--worker-reward team``) or the vehicle's own env reward (``own``).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.baseline.common import (GLOBAL_DIM, N_CTRL, batch_local_obs, local_obs, local_obs_dim, mlp,
                                 n_params, sense_kind, with_own_obs)

OBS_KIND = {"mappo": "local", "ippo": "local", "uncompressed": "full"}


def _hidden(a: dict) -> list[int]:
    h = a.get("hidden", "256,256")
    return [int(x) for x in str(h).split(",") if x] if not isinstance(h, list) else list(h)


def gae(r: np.ndarray, v: np.ndarray, last_v: float, terminal: bool, gamma: float, lam: float):
    T = len(r)
    adv = np.zeros(T, dtype=np.float32)
    nxt_v, nxt_adv = (0.0 if terminal else float(last_v)), 0.0
    for t in reversed(range(T)):
        delta = r[t] + gamma * nxt_v - v[t]
        nxt_adv = delta + gamma * lam * nxt_adv
        adv[t] = nxt_adv
        nxt_v = v[t]
    return adv, adv + v


class PPOLearner:
    def __init__(self, method: str, a: dict):
        self.method = method
        self.a = a
        self.gamma = float(a.get("gamma", 0.99))
        self.lam = float(a.get("gae_lambda", 0.95))
        self.clip = float(a.get("clip", 0.2))
        self.ent_coef = float(a.get("ent_coef", 0.05))
        self.n_epochs = int(a.get("n_epochs", 5))
        self.minibatch = int(a.get("minibatch", 128))
        self.batch_episodes = int(a.get("batch_episodes", 3))
        self.max_grad_norm = float(a.get("max_grad_norm", 0.5))
        self.reward_scale = float(a.get("reward_scale", 0.01))
        self.agent_id = bool(a.get("agent_id", False))
        self.own_reward = a.get("agent_reward", "team") == "own"
        hid = _hidden(a)
        if method == "central_ppo":
            self.actor = mlp(GLOBAL_DIM, hid, N_CTRL)
            self.critic = mlp(GLOBAL_DIM, hid, 1)
        else:
            self.kind = with_own_obs(sense_kind(OBS_KIND[method], a.get("sense_radius")), a.get("own_obs"))   # --sense-radius: local sensing
            d = local_obs_dim(self.kind, self.agent_id)
            self.actor = mlp(d, hid, 1)
            self.critic = mlp(GLOBAL_DIM + N_CTRL if method == "mappo" else d, hid, 1)
        lr = float(a.get("lr", 3e-4))
        self.opt_pi = torch.optim.Adam(self.actor.parameters(), lr=lr, eps=1e-5)
        self.opt_v = torch.optim.Adam(self.critic.parameters(), lr=lr, eps=1e-5)
        self.buffer: list[dict] = []
        self.n_updates = 0

    # ── acting ──
    def _logits(self, gs, ctrl):
        if self.method == "central_ppo":
            x = torch.as_tensor(np.asarray(gs, np.float32)).unsqueeze(0)
            return self.actor(x).squeeze(0)
        x = torch.as_tensor(local_obs(gs, ctrl, self.kind, self.agent_id))
        return self.actor(x).squeeze(-1)

    @torch.no_grad()
    def act(self, gs, ctrl, active):
        p = torch.sigmoid(self._logits(gs, ctrl))
        return torch.bernoulli(p).long().tolist()

    @torch.no_grad()
    def greedy_act(self, gs, ctrl, active):
        return (self._logits(gs, ctrl) > 0).long().tolist()

    def eval_mode(self):
        self.actor.eval(); self.critic.eval()

    def state_dict(self):
        return {"actor": self.actor.state_dict(), "critic": self.critic.state_dict()}

    def load_state_dict(self, sd):
        self.actor.load_state_dict(sd["actor"]); self.critic.load_state_dict(sd["critic"])

    def param_counts(self) -> dict:
        return {"actor": n_params(self.actor), "critic": n_params(self.critic),
                "execution": n_params(self.actor)}

    # ── learning ──
    def observe(self, traj: dict) -> dict | None:
        self.buffer.append(traj)
        if len(self.buffer) < self.batch_episodes:
            return None
        stats = self._update(self.buffer)
        self.buffer = []
        return stats

    def finish(self):
        """Train on a final partial batch so every collected episode is used."""
        if self.buffer:
            self._update(self.buffer)
            self.buffer = []

    @torch.no_grad()
    def _v(self, x: np.ndarray) -> np.ndarray:
        return self.critic(torch.as_tensor(x, dtype=torch.float32)).squeeze(-1).numpy()

    def _samples(self, trajs):
        S = {k: [] for k in ("x", "a", "m", "cx", "adv", "ret")}
        for tr in trajs:
            if self.method == "central_ppo":
                r = tr["team_r"] * self.reward_scale
                v = self._v(tr["gs"])
                last_v = self._v(tr["next_gs"][-1:])[0]
                adv, ret = gae(r, v, last_v, tr["done"], self.gamma, self.lam)
                S["x"].append(tr["gs"]); S["a"].append(tr["act"]); S["m"].append(tr["active"])
                S["cx"].append(tr["gs"]); S["adv"].append(adv); S["ret"].append(ret)
                continue
            obs = batch_local_obs(tr["gs"], tr["ctrl"], self.kind, self.agent_id)
            nobs = batch_local_obs(tr["next_gs"], tr["next_ctrl"], self.kind, self.agent_id)
            for i in range(N_CTRL):
                idx = np.flatnonzero(tr["active"][:, i])
                if len(idx) == 0:
                    continue
                if self.method == "mappo":
                    oh = np.eye(N_CTRL, dtype=np.float32)[i]
                    cx = np.concatenate([tr["gs"][idx], np.repeat(oh[None], len(idx), 0)], 1)
                    ncx = np.concatenate([tr["next_gs"][idx[-1]], oh])[None]
                else:
                    cx, ncx = obs[idx, i], nobs[idx[-1]:idx[-1] + 1, i]
                r = (tr["per_vehicle"][idx, i] if self.own_reward else tr["team_r"][idx]) * self.reward_scale
                t_last = idx[-1]
                terminal = tr["done"] or not tr["next_active"][t_last, i]
                adv, ret = gae(r, self._v(cx), self._v(ncx)[0], terminal, self.gamma, self.lam)
                S["x"].append(obs[idx, i]); S["a"].append(tr["act"][idx, i]); S["m"].append(np.ones(len(idx), bool))
                S["cx"].append(cx); S["adv"].append(adv); S["ret"].append(ret)
        return {k: torch.as_tensor(np.concatenate(v)) for k, v in S.items()}

    def _logp_ent(self, x, a, m):
        logits = self.actor(x)
        if self.method != "central_ppo":
            logits = logits.squeeze(-1)
        a = a.float()
        logp = -F.binary_cross_entropy_with_logits(logits, a, reduction="none")
        p = torch.sigmoid(logits)
        ent = F.binary_cross_entropy_with_logits(logits, p, reduction="none")
        if self.method == "central_ppo":
            mf = m.float()
            return (logp * mf).sum(-1), (ent * mf).sum(-1)
        return logp, ent

    def _update(self, trajs) -> dict:
        D = self._samples(trajs)
        D["x"], D["cx"] = D["x"].float(), D["cx"].float()
        with torch.no_grad():
            old_logp, _ = self._logp_ent(D["x"], D["a"], D["m"])
        adv = D["adv"].float()
        adv = (adv - adv.mean()) / (adv.std() + 1e-8) if len(adv) > 1 else adv * 0
        ret = D["ret"].float()
        N = len(adv)
        stats = []
        for _ in range(self.n_epochs):
            perm = torch.randperm(N)
            for s in range(0, N, self.minibatch):
                b = perm[s:s + self.minibatch]
                logp, ent = self._logp_ent(D["x"][b], D["a"][b], D["m"][b])
                ratio = torch.exp(logp - old_logp[b])
                pg = -torch.min(ratio * adv[b], ratio.clamp(1 - self.clip, 1 + self.clip) * adv[b]).mean()
                loss_pi = pg - self.ent_coef * ent.mean()
                self.opt_pi.zero_grad(); loss_pi.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm); self.opt_pi.step()
                v = self.critic(D["cx"][b]).squeeze(-1)
                loss_v = 0.5 * F.mse_loss(v, ret[b])
                self.opt_v.zero_grad(); loss_v.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm); self.opt_v.step()
                stats.append((pg.item(), loss_v.item(), ent.mean().item()))
        self.n_updates += 1
        s = np.mean(stats, 0)
        return {"pg_loss": float(s[0]), "v_loss": float(s[1]), "entropy": float(s[2]), "samples": N}
