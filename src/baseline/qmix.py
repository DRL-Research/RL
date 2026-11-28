"""
QMIX / VDN (plain torch, off-policy).

  agent net   Q(o_i, ·) ∈ R^2, shared over the 3 controlled vehicles, o_i = own 4-D state
              (+ one-hot id with --agent-id). Feed-forward (the state is Markov enough:
              same input as the MAPS Worker minus z), so the episode replay buffer is
              stored flattened into transitions.
  mixer       qmix: monotonic hyper-network mixer conditioned on the 25-D global state
              (Rashid et al. 2018: |W1(s)|, b1(s), |W2(s)|, V(s), ELU).
              vdn : Q_tot = Σ_i Q_i (no state input).
  target      team reward (MAPS* ``return_min`` by default), terminal on crash / all
              arrived, bootstrapped at the time limit; double-Q (online argmax, target
              evaluation); hard target update every --target-update-episodes.
  exploration ε-greedy, linear 1.0 → --eps-final over --eps-decay-episodes, per vehicle.
  inactive    an arrived vehicle's Q is masked to 0 in the mixer (its action is a no-op).
"""

from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.baseline.common import GLOBAL_DIM, N_CTRL, batch_local_obs, local_obs, local_obs_dim, mlp, n_params
from src.baseline.ppo import _hidden


class QMixer(nn.Module):
    def __init__(self, n_agents: int, state_dim: int, embed: int = 32, hyper: int = 64):
        super().__init__()
        self.n, self.embed = n_agents, embed
        self.w1 = nn.Sequential(nn.Linear(state_dim, hyper), nn.ReLU(), nn.Linear(hyper, n_agents * embed))
        self.b1 = nn.Linear(state_dim, embed)
        self.w2 = nn.Sequential(nn.Linear(state_dim, hyper), nn.ReLU(), nn.Linear(hyper, embed))
        self.v = nn.Sequential(nn.Linear(state_dim, embed), nn.ReLU(), nn.Linear(embed, 1))

    def forward(self, q, s):            # q (B, n), s (B, state_dim) -> (B,)
        w1 = torch.abs(self.w1(s)).view(-1, self.n, self.embed)
        h = F.elu(torch.bmm(q.unsqueeze(1), w1).squeeze(1) + self.b1(s))
        w2 = torch.abs(self.w2(s)).view(-1, self.embed, 1)
        return (torch.bmm(h.unsqueeze(1), w2).view(-1) + self.v(s).view(-1))


class VDNMixer(nn.Module):
    def forward(self, q, s):
        return q.sum(-1)


class Replay:
    def __init__(self, cap: int, obs_dim: int):
        self.cap, self.n, self.i = cap, 0, 0
        z = lambda *s, dt=np.float32: np.zeros((cap, *s), dtype=dt)
        self.o, self.no = z(N_CTRL, obs_dim), z(N_CTRL, obs_dim)
        self.s, self.ns = z(GLOBAL_DIM), z(GLOBAL_DIM)
        self.a = z(N_CTRL, dt=np.int64)
        self.m, self.nm = z(N_CTRL, dt=bool), z(N_CTRL, dt=bool)
        self.r, self.d = z(), z()

    def add(self, o, s, a, m, r, no, ns, nm, d):
        for k in range(len(r)):
            j = self.i
            self.o[j], self.s[j], self.a[j], self.m[j], self.r[j] = o[k], s[k], a[k], m[k], r[k]
            self.no[j], self.ns[j], self.nm[j], self.d[j] = no[k], ns[k], nm[k], d[k]
            self.i = (self.i + 1) % self.cap
            self.n = min(self.n + 1, self.cap)

    def sample(self, b: int):
        idx = np.random.randint(0, self.n, size=b)
        t = lambda x: torch.as_tensor(x[idx])
        return (t(self.o), t(self.s), t(self.a), t(self.m), t(self.r), t(self.no), t(self.ns), t(self.nm),
                t(self.d))


class QMixLearner:
    def __init__(self, method: str, a: dict):
        self.method, self.a = method, a
        self.gamma = float(a.get("gamma", 0.99))
        self.reward_scale = float(a.get("reward_scale", 0.01))
        self.agent_id = bool(a.get("agent_id", False))
        self.batch = int(a.get("q_batch", 128))
        self.updates_per_episode = int(a.get("updates_per_episode", 2))
        self.learning_starts = int(a.get("learning_starts", 20))
        self.target_every = int(a.get("target_update_episodes", 50))
        self.eps_final = float(a.get("eps_final", 0.05))
        self.eps_decay = max(1, int(a.get("eps_decay_episodes", 900)))
        self.grad_clip = float(a.get("q_grad_clip", 10.0))
        self.double_q = not bool(a.get("no_double_q", False))
        d = local_obs_dim("local", self.agent_id)
        hid = _hidden(a)
        self.q = mlp(d, hid, 2)
        self.q_t = mlp(d, hid, 2)
        self.mixer = QMixer(N_CTRL, GLOBAL_DIM, int(a.get("mixer_embed", 32))) if method == "qmix" else VDNMixer()
        self.mixer_t = QMixer(N_CTRL, GLOBAL_DIM, int(a.get("mixer_embed", 32))) if method == "qmix" else VDNMixer()
        self._sync()
        params = list(self.q.parameters()) + list(self.mixer.parameters())
        self.opt = torch.optim.Adam(params, lr=float(a.get("lr", 5e-4)))
        self.replay = Replay(int(a.get("buffer_transitions", 100_000)), d)
        self.episodes = 0
        self.eps = 1.0

    def _sync(self):
        self.q_t.load_state_dict(self.q.state_dict())
        self.mixer_t.load_state_dict(self.mixer.state_dict())

    @torch.no_grad()
    def _qvals(self, gs, ctrl):
        return self.q(torch.as_tensor(local_obs(gs, ctrl, "local", self.agent_id)))

    @torch.no_grad()
    def act(self, gs, ctrl, active):
        greedy = self._qvals(gs, ctrl).argmax(-1).tolist()
        return [random.randint(0, 1) if random.random() < self.eps else g for g in greedy]

    @torch.no_grad()
    def greedy_act(self, gs, ctrl, active):
        return self._qvals(gs, ctrl).argmax(-1).tolist()

    def eval_mode(self):
        self.q.eval(); self.mixer.eval()

    def state_dict(self):
        return {"q": self.q.state_dict(), "mixer": self.mixer.state_dict()}

    def load_state_dict(self, sd):
        self.q.load_state_dict(sd["q"]); self.mixer.load_state_dict(sd["mixer"])

    def param_counts(self) -> dict:
        return {"agent_q": n_params(self.q), "mixer": n_params(self.mixer), "execution": n_params(self.q)}

    def observe(self, traj: dict) -> dict | None:
        T = len(traj["team_r"])
        o = batch_local_obs(traj["gs"], traj["ctrl"], "local", self.agent_id)
        no = batch_local_obs(traj["next_gs"], traj["next_ctrl"], "local", self.agent_id)
        d = np.zeros(T, np.float32)
        d[-1] = float(traj["done"])          # truncation is NOT terminal → bootstrapped
        self.replay.add(o, traj["gs"], traj["act"], traj["active"], traj["team_r"] * self.reward_scale,
                        no, traj["next_gs"], traj["next_active"], d)
        self.episodes += 1
        self.eps = max(self.eps_final, 1.0 - (1.0 - self.eps_final) * self.episodes / self.eps_decay)
        if self.episodes % self.target_every == 0:
            self._sync()
        if self.episodes < self.learning_starts:
            return None
        losses = [self._train_step() for _ in range(self.updates_per_episode)]
        return {"td_loss": float(np.mean(losses)), "epsilon": self.eps}

    def finish(self):
        pass

    def _train_step(self) -> float:
        o, s, a, m, r, no, ns, nm, d = self.replay.sample(self.batch)
        B = o.shape[0]
        q = self.q(o.view(B * N_CTRL, -1)).view(B, N_CTRL, 2)
        q_a = q.gather(-1, a.unsqueeze(-1)).squeeze(-1) * m.float()
        q_tot = self.mixer(q_a, s)
        with torch.no_grad():
            q_next_t = self.q_t(no.view(B * N_CTRL, -1)).view(B, N_CTRL, 2)
            if self.double_q:
                a_star = self.q(no.view(B * N_CTRL, -1)).view(B, N_CTRL, 2).argmax(-1, keepdim=True)
            else:
                a_star = q_next_t.argmax(-1, keepdim=True)
            q_next = q_next_t.gather(-1, a_star).squeeze(-1) * nm.float()
            y = r + self.gamma * (1.0 - d) * self.mixer_t(q_next, ns)
        loss = F.mse_loss(q_tot, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(list(self.q.parameters()) + list(self.mixer.parameters()), self.grad_clip)
        self.opt.step()
        return float(loss.item())
