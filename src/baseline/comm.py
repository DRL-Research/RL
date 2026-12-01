"""
Learned peer-to-peer communication baselines (CommNet, TarMAC), off-policy VDN.

Deliberately matched to MAPS-Q so the comparison is "central compact plan (MAPS) vs
decentralised messages":

  agent input  ONLY the agent's own 4-D state (local_obs kind 'local', + one-hot id with
               --agent-id). No global state at execution.
  network      parameter-shared over the N_CTRL controlled vehicles:
                 h_i = enc(o_i)
                 for r in 1..--comm-rounds:
                   commnet (Sukhbaatar et al. 2016):
                     m_i = W_msg h_i ∈ R^{msg_dim};  c_i = mean_{j≠i, j active} m_j
                   tarmac (Das et al. 2019):
                     k_i ∈ R^8, q_i ∈ R^8, v_i ∈ R^{msg_dim};
                     c_i = Σ_{j≠i, j active} softmax_j(q_i·k_j / √8) v_j
                   h_i = g_r([h_i, c_i])
                 Q_i = head(h_i) ∈ R^2
               Messages (size --msg-dim, default 4 = the MAPS z size) are the only cross-agent
               channel. With hidden "128,128": enc = Linear(d,128)+ReLU, g = Linear(128+m,128)+ReLU,
               head = Linear(128,2) — the same depth/width as the VDN / MAPS-Q agent MLP.
  inactive     an arrived vehicle sends no message (masked by active / next_active) and its Q is
               masked to 0 in the VDN mixer, as in qmix.py. With no active peer c_i = 0.
  training     identical to VDN in qmix.py: team reward, Q_tot = Σ active Q_i, double-Q, hard
               target update every --target-update-episodes, ε-greedy schedule, episode replay
               flattened into transitions. Messages are differentiable end-to-end through the
               TD loss (centralised training, decentralised execution with communication).
"""

from __future__ import annotations

import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.baseline.common import N_CTRL, batch_local_obs, local_obs, local_obs_dim, n_params, with_own_obs
from src.baseline.ppo import _hidden
from src.baseline.qmix import Replay, VDNMixer

KEY_DIM = 8


class CommAgentQ(nn.Module):
    """Shared per-agent Q-net with ``rounds`` rounds of CommNet / TarMAC messaging.

    forward(o (B, N, d), active (B, N) bool) -> Q (B, N, 2)."""

    def __init__(self, kind: str, d_in: int, hidden, msg_dim: int = 4, rounds: int = 1):
        super().__init__()
        if kind not in ("commnet", "tarmac"):
            raise ValueError(kind)
        hidden = list(hidden) or [128]
        self.kind, self.msg_dim, self.rounds = kind, int(msg_dim), int(rounds)
        enc, d = [], d_in
        for h in hidden[:-1] if len(hidden) > 1 else hidden:
            enc += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.enc = nn.Sequential(*enc)
        H = hidden[-1]
        self.g, self.msg, self.key, self.query = nn.ModuleList(), nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for _ in range(self.rounds):
            self.msg.append(nn.Linear(d, self.msg_dim))                 # m_i (commnet) / v_i (tarmac)
            if kind == "tarmac":
                self.key.append(nn.Linear(d, KEY_DIM))
                self.query.append(nn.Linear(d, KEY_DIM))
            self.g.append(nn.Sequential(nn.Linear(d + self.msg_dim, H), nn.ReLU()))
            d = H
        self.head = nn.Linear(d, 2)

    @staticmethod
    def _peer_mask(active):
        """(B, N) -> (B, N_recv, N_send): sender j active and j ≠ receiver i."""
        N = active.shape[-1]
        eye = torch.eye(N, dtype=torch.bool, device=active.device)
        return active.unsqueeze(1) & ~eye.unsqueeze(0)

    def _comm(self, r, h, peer):
        v = self.msg[r](h)                                              # (B, N, m)
        pf = peer.float()
        if self.kind == "commnet":
            cnt = pf.sum(-1, keepdim=True).clamp_min(1.0)
            return torch.bmm(pf, v) / cnt
        q, k = self.query[r](h), self.key[r](h)
        logits = torch.bmm(q, k.transpose(1, 2)) / math.sqrt(KEY_DIM)   # (B, recv, send)
        logits = logits.masked_fill(~peer, float("-inf"))
        has = peer.any(-1, keepdim=True)
        w = torch.softmax(logits.masked_fill(~has, 0.0), -1) * has.float()
        return torch.bmm(w, v)

    def forward(self, o, active):
        active = active.bool()
        peer = self._peer_mask(active)
        h = self.enc(o)
        for r in range(self.rounds):
            c = self._comm(r, h, peer)
            h = self.g[r](torch.cat([h, c], -1))
        return self.head(h)


class CommLearner:
    def __init__(self, method: str, a: dict):
        if method not in ("commnet", "tarmac"):
            raise ValueError(method)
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
        self.obs_kind = with_own_obs("local", a.get("own_obs"))
        self.msg_dim = int(a.get("msg_dim") or 4)
        self.comm_rounds = int(a.get("comm_rounds") or 1)
        d = local_obs_dim(self.obs_kind, self.agent_id)
        hid = _hidden(a)
        mk = lambda: CommAgentQ(method, d, hid, self.msg_dim, self.comm_rounds)
        self.q, self.q_t = mk(), mk()
        self.mixer, self.mixer_t = VDNMixer(), VDNMixer()
        self._sync()
        self.opt = torch.optim.Adam(self.q.parameters(), lr=float(a.get("lr", 5e-4)))
        self.replay = Replay(int(a.get("buffer_transitions", 100_000)), d)
        self.episodes = 0
        self.eps = 1.0

    def _sync(self):
        self.q_t.load_state_dict(self.q.state_dict())

    @torch.no_grad()
    def _qvals(self, gs, ctrl, active):
        o = torch.as_tensor(local_obs(gs, ctrl, self.obs_kind, self.agent_id)).unsqueeze(0)
        m = torch.as_tensor(np.asarray(active, dtype=bool).reshape(1, N_CTRL))
        return self.q(o, m)[0]

    @torch.no_grad()
    def act(self, gs, ctrl, active):
        greedy = self._qvals(gs, ctrl, active).argmax(-1).tolist()
        return [random.randint(0, 1) if random.random() < self.eps else g for g in greedy]

    @torch.no_grad()
    def greedy_act(self, gs, ctrl, active):
        return self._qvals(gs, ctrl, active).argmax(-1).tolist()

    def episode_reset(self):
        pass

    def eval_mode(self):
        self.q.eval()

    def state_dict(self):
        return {"q": self.q.state_dict(), "mixer": self.mixer.state_dict()}

    def load_state_dict(self, sd):
        self.q.load_state_dict(sd["q"])
        self._sync()

    def param_counts(self) -> dict:
        n = n_params(self.q)
        return {"agent_q": n, "mixer": 0, "execution": n}

    def observe(self, traj: dict) -> dict | None:
        T = len(traj["team_r"])
        o = batch_local_obs(traj["gs"], traj["ctrl"], self.obs_kind, self.agent_id)
        no = batch_local_obs(traj["next_gs"], traj["next_ctrl"], self.obs_kind, self.agent_id)
        d = np.zeros(T, np.float32)
        if T:
            d[-1] = float(traj["done"])      # truncation is NOT terminal → bootstrapped
        self.replay.add(o, traj["gs"], traj["act"], traj["active"], traj["team_r"] * self.reward_scale,
                        no, traj["next_gs"], traj["next_active"], d)
        self.episodes += 1
        self.eps = max(self.eps_final, 1.0 - (1.0 - self.eps_final) * self.episodes / self.eps_decay)
        if self.episodes % self.target_every == 0:
            self._sync()
        if self.episodes < self.learning_starts or self.replay.n == 0:
            return None
        losses = [self._train_step() for _ in range(self.updates_per_episode)]
        return {"td_loss": float(np.mean(losses)), "epsilon": self.eps}

    def finish(self):
        pass

    def _train_step(self) -> float:
        o, s, a, m, r, no, ns, nm, d = self.replay.sample(self.batch)
        q = self.q(o, m)                                                 # messages carry gradient
        q_a = q.gather(-1, a.unsqueeze(-1)).squeeze(-1) * m.float()
        q_tot = self.mixer(q_a, s)
        with torch.no_grad():
            q_next_t = self.q_t(no, nm)
            src = self.q(no, nm) if self.double_q else q_next_t
            a_star = src.argmax(-1, keepdim=True)
            q_next = q_next_t.gather(-1, a_star).squeeze(-1) * nm.float()
            y = r + self.gamma * (1.0 - d) * self.mixer_t(q_next, ns)
        loss = F.mse_loss(q_tot, y)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), self.grad_clip)
        self.opt.step()
        return float(loss.item())
