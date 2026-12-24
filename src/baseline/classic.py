"""
Four baselines of the submitted paper, ported to the current setup (same environment, team reward, episode budget,
observations and evaluation as every other method; one network shared by all controlled cars).

  coma              Foerster et al. 2018. Actor on the car's own state; centralised critic Q(s, u_-i, i, .) with the
                    counterfactual advantage Q(u_i) - sum_a pi(a) Q(a). TD(lambda) critic targets from a target critic,
                    epsilon-floor exploration, on-policy. --n-epochs 1 is the original single policy step per batch;
                    more epochs use the PPO clip (as in our submitted implementation).
  vn_maddpg         Zhang et al. 2024. MADDPG on the car's own state, with exploration noise that decays over training
                    and prioritised replay with importance-sampling weights.
  ma_ga_ddpg        Liu et al. 2025. MADDPG whose actor attends over all other cars, plus a rule-based inspector that
                    checks cars in priority order and changes an action whose short prediction conflicts with the cars
                    of higher priority (the level-k priors). The inspector acts in training and at test time.
  social_attention  Leurent and Mercat 2019. Independent double DQN with 2-head ego-attention over all other cars.

coma and vn_maddpg see what a MAPS Worker sees without its message; ma_ga_ddpg and social_attention see every car.
Actions are binary, so the MADDPG actors output two logits: Gumbel-softmax gives the policy gradient and Gumbel noise,
scaled by --noise-init -> --noise-final, the exploration. Because the reward is shared, one centralised critic serves
all cars. An arrived car's action is masked out everywhere.
"""

from __future__ import annotations

import math
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.baseline.common import (GLOBAL_DIM, N_CTRL, N_SLOTS, NBR_FEAT, STATE_DIM, batch_local_obs, local_obs, local_obs_dim,
                                 mlp, n_params, sense_kind, with_own_obs)
from src.baseline.ppo import _hidden
from src.baseline.qmix import Replay

CLASSIC_METHODS = ("coma", "vn_maddpg", "ma_ga_ddpg", "social_attention")
SEES_ALL = ("ma_ga_ddpg", "social_attention")


class EgoAttentionNet(nn.Module):
    """Ego-attention of Leurent and Mercat: the car's own embedding queries all cars; residual average; MLP head."""

    def __init__(self, width: int = 64, heads: int = 2):
        super().__init__()
        if width % heads:
            raise ValueError("--hidden must be divisible by the number of heads")
        self.width, self.heads = width, heads
        self.own = nn.Sequential(nn.Linear(STATE_DIM, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())
        self.others = nn.Sequential(nn.Linear(NBR_FEAT, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())
        self.key, self.value, self.query, self.combine = (nn.Linear(width, width, bias=False) for _ in range(4))
        self.head = mlp(width, [width, width], 2)

    def forward(self, x):                                  # (..., d) -> (..., 2)
        shape = x.shape[:-1]
        x = x.reshape(-1, x.shape[-1])
        nb = x[:, STATE_DIM:STATE_DIM + (N_SLOTS - 1) * NBR_FEAT].view(-1, N_SLOTS - 1, NBR_FEAT)
        ego = self.own(x[:, :STATE_DIM]).unsqueeze(1)
        tok = torch.cat([ego, self.others(nb)], 1)
        absent = torch.cat([torch.zeros(len(x), 1, dtype=torch.bool), nb[..., -1] < 0.5], 1)
        B, n, hd = len(x), N_SLOTS, self.width // self.heads
        sp = lambda t: t.view(B, -1, self.heads, hd).transpose(1, 2)
        att = sp(self.query(ego)) @ sp(self.key(tok)).transpose(-1, -2) / math.sqrt(hd)
        att = att.masked_fill(absent.view(B, 1, 1, n), -1e9).softmax(-1)
        ctx = (att @ sp(self.value(tok))).transpose(1, 2).reshape(B, self.width)
        return self.head((self.combine(ctx) + ego.squeeze(1)) / 2).view(*shape, 2)


class PriorityReplay(Replay):
    """Replay with proportional priorities (max TD error for new transitions) and importance-sampling weights."""

    def __init__(self, cap: int, obs_dim: int, alpha: float = 0.6):
        super().__init__(cap, obs_dim)
        self.alpha, self.p, self.p_max = alpha, np.zeros(cap), 1.0

    def add(self, o, s, a, m, r, no, ns, nm, d):
        idx = (self.i + np.arange(len(r))) % self.cap
        super().add(o, s, a, m, r, no, ns, nm, d)
        self.p[idx] = self.p_max

    def sample_weighted(self, b: int, beta: float):
        c = np.cumsum(self.p[:self.n])
        idx = np.minimum(np.searchsorted(c, np.random.rand(b) * c[-1], side="right"), self.n - 1)
        self._idx = idx
        w = (self.n * self.p[idx] / c[-1]) ** (-beta)
        t = lambda x: torch.as_tensor(x[idx])
        return (t(self.o), t(self.s), t(self.a), t(self.m), t(self.r), t(self.no), t(self.ns), t(self.nm),
                t(self.d)), torch.as_tensor((w / w.max()).astype(np.float32))

    def update(self, td_abs):
        self.p[self._idx] = (td_abs + 1e-6) ** self.alpha
        self.p_max = max(self.p_max, float(self.p[self._idx].max()))


class Inspector:
    """Level-k priors: cars are checked from the first to the last expected at the centre. A car keeps its action unless
    the other action gives fewer predicted conflicts with the cars already checked and with uncontrolled cars.
    Prediction: constant heading, speed moving to the target the action sets (as the environment's controller does)."""

    def __init__(self, horizon: float = 6.0, dt: float = 0.5, radius: float = 6.0):
        self.t, self.dt, self.radius = np.arange(1, int(horizon / dt) + 1) * dt, dt, radius

    def _path(self, pos, vel, act):
        v = float(np.linalg.norm(vel))
        if v < 1e-6:
            return np.repeat(pos[None], len(self.t), 0)
        if act is None:
            s = v * self.t
        else:
            tgt = float(np.clip(round(v / 5) * 5 + (5 if act else -5), 5, 30))
            s = tgt * self.t + (v - tgt) * 0.6 * (1 - np.exp(-self.t / 0.6))
        return pos + (vel / v) * s[:, None]

    def __call__(self, gs, active, acts):
        from src.baseline.fcfs import decode
        pos, vel, present = decode(gs)
        acts = list(acts)
        cars = [i for i in range(N_CTRL) if active[i] and present[i]]
        speed = np.maximum(np.linalg.norm(vel, axis=1), 1.0)
        inbound = (pos * vel).sum(1) < 0
        eta = np.where(inbound, 1, -1) * np.linalg.norm(pos, axis=1) / speed     # cars past the centre come first
        done = [self._path(pos[j], vel[j], None) for j in range(N_CTRL, N_SLOTS) if present[j]]
        for i in sorted(cars, key=lambda j: eta[j]):
            paths = {a: self._path(pos[i], vel[i], a) for a in (acts[i], 1 - acts[i])}
            n = {a: sum(int((np.linalg.norm(p - q, axis=1) < self.radius).sum()) for q in done) for a, p in paths.items()}
            if n[1 - acts[i]] < n[acts[i]]:
                acts[i] = 1 - acts[i]
            done.append(paths[acts[i]])
        return acts


def _joint(a, m):
    """Joint one-hot actions (B, N, 2), zero for arrived cars."""
    return F.one_hot(a, 2).float() * m.unsqueeze(-1).float()


class ClassicLearner:
    def __init__(self, method: str, a: dict):
        if method not in CLASSIC_METHODS:
            raise ValueError(method)
        self.method, self.a = method, a
        self.gamma = float(a.get("gamma", 0.99))
        self.reward_scale = float(a.get("reward_scale", 0.01))
        self.agent_id = bool(a.get("agent_id", False))
        base = sense_kind("local", "inf") if method in SEES_ALL else "local"
        self.kind = with_own_obs(base, a.get("own_obs"))
        self.total = max(1, int(a.get("episodes") or 1))
        self.episodes, self.eps, self.training = 0, 1.0, True
        self.eps_final = float(a.get("eps_final", 0.05))
        self.eps_decay = max(1, int(a.get("eps_decay_episodes", 900)))
        self.grad_clip = float(a.get("q_grad_clip", 10.0))
        d, hid, lr = local_obs_dim(self.kind, self.agent_id), _hidden(a), float(a.get("lr", 5e-4))
        self.off_policy = method != "coma"
        attn = method in SEES_ALL
        mk = lambda: EgoAttentionNet(hid[0]) if attn else mlp(d, hid, 2)
        self.actor = mk()                                 # Q-network for social_attention, policy logits otherwise
        self.actor_t = mk() if self.off_policy else None
        ch = [int(x) for x in str(a.get("critic_hidden") or "128,128").split(",")]
        n_in = {"coma": GLOBAL_DIM + 2 * N_CTRL + N_CTRL, "social_attention": 0}.get(method, GLOBAL_DIM + 2 * N_CTRL)
        mkc = lambda: mlp(n_in, ch, 2 if method == "coma" else 1) if n_in else None
        self.critic, self.critic_t = mkc(), mkc()
        self.opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.opt_c = torch.optim.Adam(self.critic.parameters(), lr=float(a.get("critic_lr") or lr)) if n_in else None
        self.inspector = Inspector() if method == "ma_ga_ddpg" else None
        self.overrides = 0
        self._sync()
        if self.off_policy:
            cap = int(a.get("buffer_transitions", 100_000))
            self.replay = PriorityReplay(cap, d) if method == "vn_maddpg" else Replay(cap, d)
            self.batch = int(a.get("q_batch", 128))
            self.updates = int(a.get("updates_per_episode", 2))
            self.learning_starts = int(a.get("learning_starts", 20))
            self.target_every = int(a.get("target_update_episodes", 50))
            self.tau = float(a.get("tau") or 0.01)
            self.noise = (float(a.get("noise_init", 1.0)), float(a.get("noise_final", 1.0)))
        else:
            self.buffer, self.batch_episodes = [], int(a.get("batch_episodes", 3))
            self.lam, self.clip = float(a.get("gae_lambda", 0.95)), float(a.get("clip", 0.2))
            self.n_epochs, self.minibatch = int(a.get("n_epochs", 5)), int(a.get("minibatch", 128))
            self.ent_coef, self.updates_done = float(a.get("ent_coef", 0.0) or 0.0), 0
            self.target_updates = max(1, int(a.get("target_update_episodes", 50)) // self.batch_episodes)

    def _sync(self):
        if self.actor_t is not None:
            self.actor_t.load_state_dict(self.actor.state_dict())
        if self.critic is not None:
            self.critic_t.load_state_dict(self.critic.state_dict())

    # ── acting ──
    @torch.no_grad()
    def _out(self, gs, ctrl):
        return self.actor(torch.as_tensor(local_obs(gs, ctrl, self.kind, self.agent_id)))

    def _noise_scale(self):
        a, b = self.noise
        return b + (a - b) * max(0.0, 1.0 - self.episodes / self.total)

    @torch.no_grad()
    def act(self, gs, ctrl, active):
        out = self._out(gs, ctrl)
        if self.method == "coma":
            acts = torch.bernoulli(self._pi(out)[:, 1]).long().tolist()
        elif self.method == "social_attention":
            acts = [random.randint(0, 1) if random.random() < self.eps else g for g in out.argmax(-1).tolist()]
        elif self.episodes < self.learning_starts:
            acts = [random.randint(0, 1) for _ in range(N_CTRL)]
        else:
            g = -torch.log(-torch.log(torch.rand_like(out).clamp(1e-9, 1 - 1e-7)))
            acts = (out + self._noise_scale() * g).argmax(-1).tolist()
        return self._inspect(gs, active, acts)

    def _inspect(self, gs, active, acts):
        if self.inspector is None:
            return acts
        new = self.inspector(gs, active, acts)
        self.overrides += sum(x != y for x, y in zip(acts, new))
        return new

    @torch.no_grad()
    def greedy_act(self, gs, ctrl, active):
        return self._inspect(gs, active, self._out(gs, ctrl).argmax(-1).tolist())

    def episode_reset(self):
        pass

    def eval_mode(self):
        self.training = False
        self.actor.eval()

    def state_dict(self):
        sd = {"actor": self.actor.state_dict()}
        if self.critic is not None:
            sd["critic"] = self.critic.state_dict()
        return sd

    def load_state_dict(self, sd):
        self.actor.load_state_dict(sd["actor"])
        if self.critic is not None:
            self.critic.load_state_dict(sd["critic"])
        self._sync()

    def param_counts(self) -> dict:
        return {"actor": n_params(self.actor), "critic": n_params(self.critic) if self.critic is not None else 0,
                "execution": n_params(self.actor)}

    # ── learning ──
    def observe(self, traj: dict) -> dict | None:
        self.episodes += 1
        stats = self._observe_off(traj) if self.off_policy else self._observe_coma(traj)
        self.eps = max(self.eps_final, 1.0 - (1.0 - self.eps_final) * self.episodes / self.eps_decay)
        return stats

    def finish(self):
        if not self.off_policy and self.buffer:
            self._coma_update()

    def _obs(self, tr):
        return (batch_local_obs(tr["gs"], tr["ctrl"], self.kind, self.agent_id),
                batch_local_obs(tr["next_gs"], tr["next_ctrl"], self.kind, self.agent_id))

    def _observe_off(self, tr):
        T = len(tr["team_r"])
        o, no = self._obs(tr)
        d = np.zeros(T, np.float32)
        d[-1] = float(tr["done"])                         # the time limit is not terminal: bootstrapped
        self.replay.add(o, tr["gs"], tr["act"], tr["active"], tr["team_r"] * self.reward_scale, no, tr["next_gs"],
                        tr["next_active"], d)
        if self.method == "social_attention" and self.episodes % self.target_every == 0:
            self._sync()
        if self.episodes < self.learning_starts:
            return None
        step = self._dqn_step if self.method == "social_attention" else self._ddpg_step
        s = np.mean([step() for _ in range(self.updates)], 0)
        return {"td_loss": float(s[0]), "actor_loss": float(s[1]), "epsilon": self.eps, "overrides": self.overrides}

    def _dqn_step(self):
        o, _, a, m, r, no, _, nm, d = self.replay.sample(self.batch)
        q = self.actor(o).gather(-1, a.unsqueeze(-1)).squeeze(-1)
        with torch.no_grad():
            best = self.actor(no).argmax(-1, keepdim=True)
            nq = self.actor_t(no).gather(-1, best).squeeze(-1)
            y = r.unsqueeze(-1) + self.gamma * (1 - d).unsqueeze(-1) * nm.float() * nq     # own arrival ends the return
        mf = m.float()
        loss = (F.mse_loss(q, y, reduction="none") * mf).sum() / mf.sum().clamp_min(1)
        self._step(self.opt, self.actor, loss)
        return loss.item(), 0.0

    def _step(self, opt, net, loss):
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), self.grad_clip)
        opt.step()

    def _ddpg_step(self):
        w = None
        if self.method == "vn_maddpg":
            beta = min(1.0, 0.4 + 0.6 * self.episodes / self.total)
            batch, w = self.replay.sample_weighted(self.batch, beta)
        else:
            batch = self.replay.sample(self.batch)
        o, s, a, m, r, no, ns, nm, d = batch
        B = len(r)
        u = _joint(a, m)
        with torch.no_grad():
            nu = _joint(self.actor_t(no).argmax(-1), nm)
            y = r + self.gamma * (1 - d) * self.critic_t(torch.cat([ns, nu.view(B, -1)], -1)).squeeze(-1)
        td = y - self.critic(torch.cat([s, u.view(B, -1)], -1)).squeeze(-1)
        loss = (td ** 2 * (1.0 if w is None else w)).mean()
        self._step(self.opt_c, self.critic, loss)
        if w is not None:
            self.replay.update(td.detach().abs().numpy().astype(np.float64))
        # Each car's own action comes from its policy, the others' from the replay (Lowe et al. 2017).
        logits = self.actor(o)
        pi = F.gumbel_softmax(logits, tau=1.0, hard=True) * m.unsqueeze(-1).float()
        eye = torch.eye(N_CTRL).view(1, N_CTRL, N_CTRL, 1)
        uu = u.unsqueeze(1) * (1 - eye) + pi.unsqueeze(1) * eye                              # (B, car, N, 2)
        q = self.critic(torch.cat([s.unsqueeze(1).expand(-1, N_CTRL, -1), uu.reshape(B, N_CTRL, -1)], -1)).squeeze(-1)
        mf = m.float()
        la = ((-q + 1e-3 * (logits ** 2).mean(-1)) * mf).sum() / mf.sum().clamp_min(1)
        self._step(self.opt, self.actor, la)
        with torch.no_grad():
            for net, tgt in ((self.actor, self.actor_t), (self.critic, self.critic_t)):
                for p, pt in zip(net.parameters(), tgt.parameters()):
                    pt.lerp_(p, self.tau)
        return loss.item(), la.item()

    # ── COMA ──
    def _pi(self, logits):
        return (1 - self.eps) * logits.softmax(-1) + self.eps / 2 if self.training else logits.softmax(-1)

    def _critic_in(self, s, a, m):
        """(T, N, d): global state, the other cars' actions (own entry zeroed), car number."""
        T = len(s)
        u = _joint(a, m).unsqueeze(1) * (1 - torch.eye(N_CTRL).view(1, N_CTRL, N_CTRL, 1))
        return torch.cat([s.unsqueeze(1).expand(-1, N_CTRL, -1), u.reshape(T, N_CTRL, -1),
                          torch.eye(N_CTRL).expand(T, -1, -1)], -1)

    def _observe_coma(self, tr):
        self.buffer.append(tr)
        return self._coma_update() if len(self.buffer) >= self.batch_episodes else None

    def _coma_update(self):
        X, C, A, M, Y = [], [], [], [], []
        for tr in self.buffer:
            o, no = self._obs(tr)
            s, a, m = torch.as_tensor(tr["gs"]), torch.as_tensor(tr["act"]), torch.as_tensor(tr["active"])
            cx, T = self._critic_in(s, a, m), len(a)
            with torch.no_grad():
                q = self.critic_t(cx).gather(-1, a.unsqueeze(-1)).squeeze(-1)
                nxt = torch.zeros(T, N_CTRL)
                nxt[:-1] = q[1:]
                if not tr["done"]:                        # time limit: expected value of the next state under the policy
                    na = self._pi(self.actor(torch.as_tensor(no[-1:])))
                    nm = torch.as_tensor(tr["next_active"][-1:])
                    nq = self.critic_t(self._critic_in(torch.as_tensor(tr["next_gs"][-1:]), na.argmax(-1), nm))
                    nxt[-1] = (na * nq).sum(-1)[0]
                nxt = nxt * torch.as_tensor(tr["next_active"]).float()
                r = torch.as_tensor(tr["team_r"] * self.reward_scale).unsqueeze(-1)
                y, g = torch.zeros(T, N_CTRL), nxt[-1]
                for t in reversed(range(T)):
                    alive = torch.as_tensor(tr["next_active"][t]).float()
                    g = r[t] + self.gamma * ((1 - self.lam) * nxt[t] + self.lam * g * alive)
                    y[t] = g
            X.append(torch.as_tensor(o)[m]), C.append(cx[m]), A.append(a[m]), Y.append(y[m])
        self.buffer = []
        x, c, a, y = (torch.cat(v) for v in (X, C, A, Y))
        N, lc = len(a), []
        for _ in range(max(1, self.n_epochs)):
            for b in torch.randperm(N).split(self.minibatch):
                loss = F.mse_loss(self.critic(c[b]).gather(-1, a[b].unsqueeze(-1)).squeeze(-1), y[b])
                self._step(self.opt_c, self.critic, loss)
                lc.append(loss.item())
        with torch.no_grad():
            pi, q = self._pi(self.actor(x)), self.critic(c)
            adv = q.gather(-1, a.unsqueeze(-1)).squeeze(-1) - (pi * q).sum(-1)
            adv = adv / (adv.std() + 1e-8) if N > 1 else adv
            old = pi.gather(-1, a.unsqueeze(-1)).squeeze(-1).log()
        for _ in range(max(1, self.n_epochs)):
            for b in (torch.randperm(N).split(self.minibatch) if self.n_epochs > 1 else [torch.arange(N)]):
                p = self._pi(self.actor(x[b]))
                logp = p.gather(-1, a[b].unsqueeze(-1)).squeeze(-1).log()
                if self.n_epochs > 1:
                    ratio = (logp - old[b]).exp()
                    pg = -torch.min(ratio * adv[b], ratio.clamp(1 - self.clip, 1 + self.clip) * adv[b]).mean()
                else:
                    pg = -(logp * adv[b]).mean()
                ent = -(p * p.clamp_min(1e-8).log()).sum(-1).mean()
                self._step(self.opt, self.actor, pg - self.ent_coef * ent)
        self.updates_done += 1
        if self.updates_done % self.target_updates == 0:
            self._sync()
        return {"critic_loss": float(np.mean(lc)), "pg_loss": float(pg.item()), "epsilon": self.eps}
