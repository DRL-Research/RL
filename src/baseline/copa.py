"""
COPA (coach and player): Liu et al., "Coach-Player Multi-Agent Reinforcement Learning for Dynamic Team
Composition", ICML 2021, arXiv 2105.08692. Written from the paper, with the authors' code
(github.com/Cranial-XIX/marl-copa) used for what the paper leaves open. No code is copied.

Followed
  coach      f_phi(s): entity encoders + one multi-head attention layer over all vehicles (4 full-width heads,
             averaged), then for each car a mean and a log-variance (clamped to [-10, 0]). The strategy
             z^a ~ N(mu^a, Sigma^a) is sampled with the reparametrisation trick at t = 0, T, 2T, ... and held
             for T steps (--z-period T, paper 4). The TD gradient reaches the coach through z.
  players    shared net: attention over the entities the car observes -> MLP -> GRU -> [h, z^a] -> MLP -> Q^a;
             the previous action is an input.
  mixer      attention QMIX (A-QMIX) mixing on the coach's hidden layer h_team of the CURRENT state, one
             hyper-network row per car, softmax weights (monotonic), absent cars masked.
  objective  TD loss + L_var, L_var = -lambda1 E[log q_xi(z^a | zeta^a, s_t)] - lambda2 H(z^a | s_t), where
             q_xi = q(z | s_t, u_t) * prod_{k=t+1}^{t+T-1} q(z | o_k, u_k), each factor a diagonal Gaussian.
             lambda1 = 0.001, lambda2 = 0.0001 (paper, Table 3). As in the authors' code, each factor's
             per-dimension log-density is clamped to [-1000, 0] and the entropy to [0, 10].
  replay     windows of T steps that start when the coach speaks; z is recomputed by the current coach
             (target: target coach), and the bootstrap state after a full window gets a new strategy.
  optimisers one for players + mixer, one for coach + posterior, each with its own gradient clipping.
  evaluation z = mu (the authors' test code acts on the mean; the paper's text does not say).

Deviations, and why
  1. Training protocol of this repo instead of the paper's: Adam (not RMSprop), double Q (--no-double-q = the
     paper's max), linear epsilon, target sync in episodes, --q-batch transitions per update (= q_batch / T
     windows). All value-based methods here are trained this way.
  2. The GRU state (and the previous action) restarts whenever the coach speaks. The authors carry it through
     the episode when acting but start every replayed window from zero; restarting makes acting and training
     agree. A car's own state holds position and velocity, so the longer history carries little.
  3. Windows cut short by the end of an episode are kept and masked (the authors' episodes have a fixed
     length; here most of the reward arrives in the last steps). A car that has arrived is masked from the
     attention, the mixer and the variational terms.
  4. The size of z is --embedding-size (the authors use the hidden size, 128), so the message can have the
     same size as MAPS's.
  5. The posterior's factor on s_t and its factors on o_k have separate input encoders and share the output
     heads: here a car's observation (--own-obs / --sense-radius) is not in the format of the global state.
  6. --master-canon rotates the coach's (and the posterior's) global state as for MAPS's Master.
  7. Matrices of the attention heads use Xavier initialisation (the authors' N(0, 1) saturates the softmax).
  8. Not included: the adaptive broadcast threshold (execution-time communication saving) and the REFIL
     imaginary-grouping loss (used by the paper on StarCraft only).
There are no hand-built labels: --master-aux / --agent-aux are refused.
"""

from __future__ import annotations

import copy
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from src.baseline.common import (N_CTRL, N_SLOTS, NBR_FEAT, STATE_DIM, batch_local_obs, canon_gs, canon_k, local_obs,
                                 local_obs_dim, n_params, sense_kind, with_own_obs)
from src.baseline.realworld import Channel

SLOT_DIM = STATE_DIM + 1
N_ACT = 2


class MHA(nn.Module):
    """Multi-head attention of the first n_q tokens over all tokens; heads have full width and are averaged."""

    def __init__(self, dim: int, heads: int = 4):
        super().__init__()
        self.enc = nn.Linear(dim, dim)
        self.wq, self.wk, self.wv = (nn.Parameter(torch.empty(heads, dim, dim)) for _ in range(3))
        for w in (self.wq, self.wk, self.wv):
            for h in w:
                nn.init.xavier_uniform_(h)
        self.scale = dim ** -0.5

    def forward(self, x, mask, n_q: int):
        """x (B, n, d), mask (B, n) 1 = present -> (B, n_q, d); an all-absent row gives 0."""
        h = self.enc(F.leaky_relu(x))
        # one (n, d) x (d, H d) product per matrix (broadcasting w over the batch would copy it B times)
        proj = lambda y, w: (y @ w.transpose(0, 1).flatten(1)).unflatten(-1, (len(w), -1)).transpose(1, 2)
        q, k, v = proj(h[:, :n_q], self.wq), proj(h, self.wk), proj(h, self.wv)     # (B, H, ., d)
        logit = (q @ k.transpose(-1, -2)) * self.scale
        m = mask[:, None, None, :].float()
        att = logit.masked_fill(m == 0, -1e9).softmax(-1) * m
        return (att @ v).mean(1)


class GlobalEncoder(nn.Module):
    """Global state (B, GLOBAL_DIM) [+ per-car input] -> one hidden vector per controlled car."""

    def __init__(self, dim: int, extra: int = 0):
        super().__init__()
        self.agent = nn.Linear(SLOT_DIM + extra, dim)
        self.other = nn.Linear(SLOT_DIM, dim)
        self.mha = MHA(dim)

    def forward(self, s, extra=None):
        x = s.view(-1, N_SLOTS, SLOT_DIM)
        present = x[:, :, :STATE_DIM].abs().sum(-1) > 0
        a = x[:, :N_CTRL] if extra is None else torch.cat([x[:, :N_CTRL], extra], -1)
        return self.mha(torch.cat([self.agent(a), self.other(x[:, N_CTRL:])], 1), present, N_CTRL)


class LocalEncoder(nn.Module):
    """A car's own observation [own state, neighbour blocks, id] + extra -> hidden: attention of the own token
    over the observed cars. Without neighbour blocks the own token is alone and attention is a linear map."""

    def __init__(self, d_o: int, n_nbr: int, extra: int, dim: int):
        super().__init__()
        self.n_nbr = n_nbr
        self.own = nn.Linear(d_o - n_nbr * NBR_FEAT + extra, dim)
        if n_nbr:
            self.nbr = nn.Linear(NBR_FEAT, dim)
            self.mha = MHA(dim)
        else:
            self.lin = nn.Linear(dim, dim)

    def forward(self, o, extra):                    # (B, d_o), (B, extra) -> (B, dim)
        e = STATE_DIM + self.n_nbr * NBR_FEAT
        own = self.own(torch.cat([o[:, :STATE_DIM], o[:, e:], extra], -1))
        if not self.n_nbr:
            return self.lin(F.leaky_relu(own))
        nb = o[:, STATE_DIM:e].view(-1, self.n_nbr, NBR_FEAT)
        mask = torch.cat([torch.ones(len(o), 1, dtype=torch.bool), nb[:, :, -1] > 0.5], 1)
        return self.mha(torch.cat([own.unsqueeze(1), self.nbr(nb)], 1), mask, 1)[:, 0]


class Coach(nn.Module):
    def __init__(self, dim: int, d_z: int):
        super().__init__()
        self.enc = GlobalEncoder(dim)
        self.mean, self.logvar = nn.Linear(dim, d_z), nn.Linear(dim, d_z)

    def strategy(self, h, sample: bool = True):
        """h_team (B, N, dim) -> z, mu, logvar, each (B, N, d_z)."""
        mu, logvar = self.mean(h), self.logvar(h).clamp(-10, 0)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp() if sample else mu
        return z, mu, logvar


class Player(nn.Module):
    def __init__(self, d_o: int, n_nbr: int, d_z: int, dim: int):
        super().__init__()
        self.dim = dim
        self.enc = LocalEncoder(d_o, n_nbr, N_ACT, dim)
        self.body = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.rnn = nn.GRUCell(dim, dim)
        self.head = nn.Sequential(nn.Linear(dim + d_z, dim), nn.ReLU(), nn.Linear(dim, N_ACT))

    def forward(self, o, prev_a, z, hidden):        # all (B, .)
        hidden = self.rnn(self.body(self.enc(o, prev_a)), hidden)
        return self.head(torch.cat([hidden, z], -1)), hidden


class Posterior(nn.Module):
    """q_xi(z^a | zeta^a, s_t) as a product of Gaussians, one per step of the window."""

    def __init__(self, d_o: int, n_nbr: int, d_z: int, dim: int):
        super().__init__()
        self.first = GlobalEncoder(dim, N_ACT)
        self.later = LocalEncoder(d_o, n_nbr, N_ACT, dim)
        self.mean = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, d_z))
        self.logvar = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, d_z))

    def forward(self, s0, o, u, z, mask):
        """s0 (B, G), o (B, T, N, d_o), u one-hot (B, T, N, 2), z (B, N, d_z), mask (B, T, N) -> -log q, mean over
        the cars present at the start of the window."""
        B, T = o.shape[:2]
        h = [self.first(s0, u[:, 0]).unsqueeze(1)]
        if T > 1:
            h.append(self.later(o[:, 1:].flatten(0, 2), u[:, 1:].flatten(0, 2)).view(B, T - 1, N_CTRL, -1))
        h = torch.cat(h, 1)
        std = (0.5 * self.logvar(h).clamp(-10, 0)).exp()
        lp = Normal(self.mean(h), std).log_prob(z.unsqueeze(1)).clamp(-1000, 0).sum(-1) * mask
        return -lp.sum() / mask[:, 0].sum().clamp_min(1.0)


class CoachMixer(nn.Module):
    """A-QMIX mixing network generated per car from the coach's hidden layer."""

    def __init__(self, dim: int, embed: int):
        super().__init__()
        mk = lambda: nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, embed))
        self.w1, self.b1, self.w2, self.b2 = mk(), mk(), mk(), mk()

    def forward(self, q, h, mask):                  # q (B, N), h (B, N, dim), mask (B, N) -> (B,)
        m = mask.unsqueeze(-1)
        n = m.sum(1).clamp_min(1.0)
        w1, w2 = self.w1(h).softmax(-1) * m, (self.w2(h).softmax(-1) * m).sum(1) / n
        b1, b2 = (self.b1(h) * m).sum(1) / n, (self.b2(h) * m).sum(1) / n
        hid = F.elu(torch.einsum("bn,bne->be", q * mask, w1) + b1)
        return (hid * w2).sum(-1) + b2.mean(-1)


class WindowReplay:
    """Ring buffer of coach windows: T steps plus the state after them. A window cut by the end of the episode
    has n < T steps; its last next-state sits at index n and everything after it is zero."""

    def __init__(self, cap: int, T: int, d_o: int):
        self.cap, self.T, self.n, self.i = cap, T, 0, 0
        z = lambda *s, dt=np.float32: np.zeros((cap, *s), dtype=dt)
        self.o, self.s = z(T + 1, N_CTRL, d_o), z(T + 1, N_SLOTS * SLOT_DIM)
        self.m = z(T + 1, N_CTRL)
        self.a = z(T, N_CTRL, dt=np.int64)
        self.r, self.d, self.valid = z(T), z(T), z(T)
        self.sp = None          # late or lost messages: the states behind the strategies of this window and of the next

    def add_episode(self, o, s, a, m, r, last_o, last_s, last_m, done: bool, src=None):
        """src: the step whose strategy the cars held at each step and after the last one (None: always the newest)."""
        L, T = len(r), self.T
        o, s, m = (np.concatenate([x, y[None]]) for x, y in ((o, last_o), (s, last_s), (m, last_m)))
        for t0 in range(0, L, T):
            n, j = min(T, L - t0), self.i
            for buf, x, k in ((self.o, o, n + 1), (self.s, s, n + 1), (self.m, m, n + 1), (self.a, a, n), (self.r, r, n)):
                buf[j] = 0
                buf[j, :k] = x[t0:t0 + k]
            if src is not None:
                if self.sp is None:
                    self.sp = np.zeros((self.cap, 2, s.shape[1]), np.float32)
                self.sp[j] = s[src[t0]], s[src[t0 + n]]
            self.d[j], self.valid[j] = 0, 0
            self.valid[j, :n] = 1
            if t0 + n == L:
                self.d[j, n - 1] = float(done)
            self.i = (self.i + 1) % self.cap
            self.n = min(self.n + 1, self.cap)

    def sample(self, b: int):
        idx = np.random.randint(0, self.n, size=b)
        return tuple(torch.as_tensor(x[idx]) for x in (self.o, self.s, self.m, self.a, self.r, self.d, self.valid)
                     + (() if self.sp is None else (self.sp,)))


class CopaLearner:
    """--z-train-latency K --z-train-loss P: messages arrive late or not at all, as for MAPS (src/baseline/realworld.py). The coach then
    has a strategy ready at every step, and players take the newest that arrived when their window starts."""
    eval_z_latency, eval_z_lost = 0, None       # evaluation: delay and lost steps, fixed beforehand (realworld.py)

    def __init__(self, method: str, a: dict):
        self.method, self.a = method, a
        for k in ("master_aux", "agent_aux"):
            if float(a.get(k) or 0.0) > 0:
                raise ValueError(f"copa has no label loss (--{k.replace('_', '-')})")
        self.T = int(a.get("z_period") or 1)
        if self.T < 2:
            raise ValueError("copa needs --z-period T >= 2 (paper: 4)")
        self.gamma = float(a.get("gamma", 0.99))
        self.reward_scale = float(a.get("reward_scale", 0.01))
        self.agent_id = bool(a.get("agent_id", False))
        self.windows = max(1, round(int(a.get("q_batch", 128)) / self.T))
        self.updates_per_episode = int(a.get("updates_per_episode", 2))
        self.learning_starts = int(a.get("learning_starts", 20))
        self.target_every = int(a.get("target_update_episodes", 50))
        self.eps_final = float(a.get("eps_final", 0.05))
        self.eps_decay = max(1, int(a.get("eps_decay_episodes", 900)))
        self.grad_clip = float(a.get("q_grad_clip", 10.0))
        self.double_q = not bool(a.get("no_double_q", False))
        self.lambda1, self.lambda2 = float(a.get("copa_lambda1", 0.001)), float(a.get("copa_lambda2", 0.0001))
        self.master_canon = bool(a.get("master_canon", False))
        self.obs_kind = with_own_obs(sense_kind("local", a.get("sense_radius")), a.get("own_obs"))
        d_o = local_obs_dim(self.obs_kind, self.agent_id)
        n_nbr = (N_SLOTS - 1) if "nbr:" in self.obs_kind else 0
        dim, self.z_dim = int(a.get("copa_hidden") or 128), int(a.get("embedding_size") or 4)
        self.coach = Coach(dim, self.z_dim)
        self.q = Player(d_o, n_nbr, self.z_dim, dim)
        self.mixer = CoachMixer(dim, int(a.get("mixer_embed", 32)))
        self.posterior = Posterior(d_o, n_nbr, self.z_dim, dim)
        self.coach_t, self.q_t, self.mixer_t = (copy.deepcopy(x) for x in (self.coach, self.q, self.mixer))
        lr = float(a.get("lr") or 3e-4)
        clr = a.get("master_lr")
        self._player_params = list(self.q.parameters()) + list(self.mixer.parameters())
        self._coach_params = list(self.coach.parameters()) + list(self.posterior.parameters())
        self.opt = torch.optim.Adam(self._player_params, lr=lr)
        self.coach_opt = torch.optim.Adam(self._coach_params, lr=float(clr) if clr is not None else lr)
        self.replay = WindowReplay(max(1, int(a.get("buffer_transitions", 100_000)) // self.T), self.T, d_o)
        self.episodes, self.eps, self.last_z, self._training = 0, 1.0, None, True
        self._canon_k, self.channel = 0, Channel(a)
        self.episode_reset()

    def _sync(self):
        for t, o in ((self.coach_t, self.coach), (self.q_t, self.q), (self.mixer_t, self.mixer)):
            t.load_state_dict(o.state_dict())

    # ── acting ──
    def episode_reset(self):
        self._step, self._z, self._h, self._prev, self._sent = 0, None, None, None, []
        self.channel.reset()

    @torch.no_grad()
    def _qvals(self, gs, ctrl, sample: bool):
        if self._step == 0 and self.master_canon:
            self._canon_k = canon_k(gs)
        test = not self._training and self.eval_z_lost is not None
        src = None
        if test or (self._training and self.channel.on):
            self._sent.append(gs)
            src = self.channel.step((self.eval_z_latency, self.eval_z_lost) if test else None)
        if self._step % self.T == 0:                # the coach speaks: new strategy, players restart their GRU
            s = np.asarray(gs if src is None else self._sent[src], np.float32)
            s = canon_gs(s, self._canon_k) if self.master_canon else s
            self._z = self.coach.strategy(self.coach.enc(torch.as_tensor(s).view(1, -1)), sample)[0][0]
            self._h, self._prev = torch.zeros(N_CTRL, self.q.dim), torch.zeros(N_CTRL, N_ACT)
        self._step += 1
        self.last_z = self._z.reshape(-1).numpy().copy()
        o = torch.as_tensor(local_obs(gs, ctrl, self.obs_kind, self.agent_id))
        q, self._h = self.q(o, self._prev, self._z, self._h)
        return q

    def _played(self, acts):
        self._prev = F.one_hot(torch.as_tensor(acts), N_ACT).float()
        return acts

    def act(self, gs, ctrl, active):
        greedy = self._qvals(gs, ctrl, sample=True).argmax(-1).tolist()
        return self._played([random.randint(0, 1) if random.random() < self.eps else g for g in greedy])

    def greedy_act(self, gs, ctrl, active):
        return self._played(self._qvals(gs, ctrl, sample=False).argmax(-1).tolist())

    def eval_mode(self):
        self._training = False
        for m in (self.coach, self.q, self.mixer, self.posterior):
            m.eval()

    def state_dict(self):
        return {"q": self.q.state_dict(), "mixer": self.mixer.state_dict(), "coach": self.coach.state_dict(),
                "posterior": self.posterior.state_dict()}

    def load_state_dict(self, sd):
        for k in ("q", "mixer", "coach", "posterior"):
            getattr(self, k).load_state_dict(sd[k])

    def param_counts(self) -> dict:
        return {"agent_q": n_params(self.q), "mixer": n_params(self.mixer), "coach": n_params(self.coach),
                "posterior": n_params(self.posterior), "execution": n_params(self.q, self.coach)}

    # ── learning ──
    def observe(self, traj: dict) -> dict | None:
        L = len(traj["team_r"])
        if L:
            obs = lambda g, c: batch_local_obs(g, c, self.obs_kind, self.agent_id)
            gs, last = traj["gs"], traj["next_gs"][-1]
            if self.master_canon:
                k = canon_k(gs[0])
                gs, last = canon_gs(gs, k), canon_gs(last, k)
            self.replay.add_episode(obs(traj["gs"], traj["ctrl"]), gs, traj["act"], traj["active"],
                                    traj["team_r"] * self.reward_scale,
                                    obs(traj["next_gs"][-1:], traj["next_ctrl"][-1:])[0], last,
                                    traj["next_active"][-1], traj["done"], self.channel.sources(L) if self.channel.on else None)
        self.episode_reset()
        self.episodes += 1
        self.eps = max(self.eps_final, 1.0 - (1.0 - self.eps_final) * self.episodes / self.eps_decay)
        if self.episodes % self.target_every == 0:
            self._sync()
        if self.episodes < self.learning_starts:
            return None
        logs = [self._train_step() for _ in range(self.updates_per_episode)]
        return {**{k: float(np.mean([d[k] for d in logs])) for k in logs[0]}, "epsilon": self.eps}

    def finish(self):
        pass

    def _unroll(self, player, coach, o, s, u, sp=None):
        """Q-values at the T + 1 states of each window, (B, T+1, N, 2); the coach's hidden layer at each of them;
        and the window's strategy (z, mu, logvar). The state after a full window opens a new one: new strategy,
        fresh GRU. (A short window never uses index T.) sp: the states behind these two strategies if not these."""
        B, T = o.shape[0], self.T
        h_team = coach.enc(s.flatten(0, 1)).view(B, T + 1, N_CTRL, -1)
        h_z = h_team[:, [0, T]] if sp is None else coach.enc(sp.flatten(0, 1)).view(B, 2, N_CTRL, -1)
        strat = coach.strategy(h_z[:, 0])
        zero_h, zero_a = torch.zeros(B * N_CTRL, player.dim), torch.zeros(B * N_CTRL, N_ACT)
        qs, h, prev, z = [], zero_h, zero_a, strat[0].flatten(0, 1)
        for t in range(T + 1):
            if t == T:
                h, prev, z = zero_h, zero_a, coach.strategy(h_z[:, 1])[0].flatten(0, 1)
            q, h = player(o[:, t].flatten(0, 1), prev, z, h)
            qs.append(q.view(B, N_CTRL, N_ACT))
            if t < T:
                prev = u[:, t].flatten(0, 1)
        return torch.stack(qs, 1), h_team, strat

    def _mix(self, mixer, q, h, m):                 # (B, T, N), (B, T, N, dim), (B, T, N) -> (B, T)
        return mixer(q.flatten(0, 1), h.flatten(0, 1), m.flatten(0, 1)).view(q.shape[:2])

    def _losses(self, batch) -> dict:
        o, s, m, a, r, d, valid, *sp = batch
        u = F.one_hot(a, N_ACT).float()
        q, h_team, (z, mu, logvar) = self._unroll(self.q, self.coach, o, s, u, *sp)
        q_a = q[:, :-1].gather(-1, a.unsqueeze(-1)).squeeze(-1)
        q_tot = self._mix(self.mixer, q_a, h_team[:, :-1], m[:, :-1])
        with torch.no_grad():
            qn, hn, _ = self._unroll(self.q_t, self.coach_t, o, s, u, *sp)
            qn = qn[:, 1:]
            a_star = (q[:, 1:] if self.double_q else qn).argmax(-1, keepdim=True)
            y = r + self.gamma * (1.0 - d) * self._mix(self.mixer_t, qn.gather(-1, a_star).squeeze(-1),
                                                       hn[:, 1:], m[:, 1:])
        td = ((q_tot - y) ** 2 * valid).sum() / valid.sum()
        step_mask = m[:, :-1] * valid.unsqueeze(-1)
        nll = self.posterior(s[:, 0], o[:, :-1], u, z, step_mask)
        m0 = m[:, 0].unsqueeze(-1)
        ent = Normal(mu, (0.5 * logvar).exp()).entropy().clamp(0, 10)
        ent = (ent * m0).sum() / (m0.sum() * self.z_dim).clamp_min(1.0)
        return {"td_loss": td, "vi_nll": nll, "z_entropy": ent}

    def _train_step(self) -> dict:
        ls = self._losses(self.replay.sample(self.windows))
        loss = ls["td_loss"] + self.lambda1 * ls["vi_nll"] - self.lambda2 * ls["z_entropy"]
        self.opt.zero_grad()
        self.coach_opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self._player_params, self.grad_clip)
        nn.utils.clip_grad_norm_(self._coach_params, self.grad_clip)
        self.opt.step()
        self.coach_opt.step()
        return {k: float(v.item()) for k, v in ls.items()}
