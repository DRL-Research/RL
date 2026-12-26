"""
HAMMER (Gupta, Srinivasaraghavan, Mohalik, Kumar, Taylor, "HAMMER: Multi-Level Coordination of
Reinforcement Learning Agents via Learned Messaging", arXiv 2102.00824), on the PPO trainer of ppo.py.

What the paper specifies (Algorithm 1, Sec. 3-6)
  * One central agent sees the union of all local observations and the local agents' actions at every step and
    outputs an individual message vector u_i for each agent i, also at execution.
  * Local agents share one actor-critic; input = own observation ++ u_i; trained with PPO (clip 0.2) on the
    environment reward (team or individual). The central agent learns from the same reward.
  * Three ways to train the central agent: v1 = its own actor-critic trained by PPO over messages; v2 = an MLP
    trained by the gradients the local network sends back through u_i; v3 = v2 plus a regularisation unit,
    RU(m) = Logistic(N(m, sigma)), sigma = 0.2. v1 was only slightly better than no messages. v3 was best overall;
    v2 was better than v3 when agents could not see each other (the situation of our cars).
  * 2 fully connected layers, tanh everywhere except the local output; central output scaled to [-1, 1];
    message length 1; gamma 0.95; lr 3e-3 and PPO batch 800 after a search over 7 learning rates.
  * No released code was found, so what the text leaves open is decided here (marked "open" below).

What is followed
  central   C([s_t, a_{t-1}]) -> m = tanh(.) in [-1, 1]^{N x msg_dim}, one row per car, every step.
            --hammer-variant v3 (default): u = Logistic(m + sigma * eps), eps ~ N(0, 1) (--hammer-sigma 0.2);
            v2: u = m.
  local     shared actor pi(a_i | o_i, u_i) and shared critic V(o_i, u_i); u_i is the only thing in them that
            depends on another car. Clipped PPO, GAE, team reward, one trajectory per car.
  gradient  no loss of its own: the actor, entropy and critic losses reach C through u_i. Each update recomputes
            u_i from the current C and the noise eps that was drawn when acting, so the PPO ratio is exact.

Deviations from the paper, and why
  1. v1 is not implemented: it was the weakest variant in the paper.
  2. s_t is the global state that the MAPS Master reads (rows [x, y, vx, vy, type] of all cars), not the
     concatenated local observations: with --own-obs egof a car's own observation is relative to its own approach,
     so their union would not say where the cars are. This gives HAMMER more, not less.
  3. The actions are those of the previous step (+1 go, -1 yield, 0 at the first step or for a car that has left):
     a_t does not exist yet when u_t is sent (open).
  4. Two actions, so the policy is one Bernoulli logit (equal to a 2-way softmax), as in IPPO / MAPPO here.
  5. PPO trainer, gamma 0.99, 3 episodes per update (--batch-episodes; the paper: 800 steps), reward scale, own-state
     input and network sizes are those of our IPPO / MAPPO, so that HAMMER gets the same treatment. Learning rate and
     message size (--msg-dim) are tuned; the paper's 3e-3 is in the search space.
  6. Execution uses the noise-free unit, u = Logistic(m) (open; DIAL would send a hard 0/1 bit, but the paper calls
     its messages real-valued).
  7. The critic's gradient also reaches C (open: "gradients from the local agent's network"). Gradients are clipped
     separately for actor, critic and C (--max-grad-norm), as in ppo.py.

Cars that have crossed: their row of s_t is all zero, their previous action is 0, and they add no samples, as for
IPPO / MAPPO.

Optional, off by default and not part of HAMMER
  --master-canon      rotate s_t as for the MAPS Master (input frame only).
  --master-arch attn  the MAPS attention Master as C, with a_{t-1} as a sixth feature of each row.
  --hammer-relu       ReLU in the hidden layers, as in our IPPO, instead of the paper's tanh.
  --master-lr         separate learning rate of C (default --lr).
  --z-train-latency K --z-train-loss P   messages arrive late or not at all, as for MAPS (src/baseline/realworld.py)
  --master-aux w --aux-target order|sched|both   MAPS's label losses, read from u_i by linear heads.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.baseline.common import (N_CTRL, N_SLOTS, STATE_DIM, batch_local_obs, canon_gs, canon_k,
                                 local_obs, local_obs_dim, mlp, n_params)
from src.baseline.ppo import PPOLearner, _hidden, gae
from src.baseline.realworld import Channel

ROW_DIM = STATE_DIM + 2                 # [x, y, vx, vy, type, previous action]
CENTRAL_DIM = N_SLOTS * ROW_DIM


def central_input(gs, prev_act) -> np.ndarray:
    """(T, GLOBAL_DIM) states and (T, N_CTRL) previous actions in {-1, 0, 1} -> (T, CENTRAL_DIM)."""
    gs = np.asarray(gs, np.float32).reshape(-1, N_SLOTS, STATE_DIM + 1)
    a = np.zeros((len(gs), N_SLOTS, 1), np.float32)
    a[:, :N_CTRL, 0] = prev_act
    return np.concatenate([gs, a], -1).reshape(len(gs), CENTRAL_DIM)


def _signed(act, active) -> np.ndarray:
    """0/1 actions -> -1/+1, and 0 for cars that are no longer active."""
    return (2.0 * np.asarray(act, np.float32) - 1.0) * np.asarray(active, bool)


class HammerLearner(PPOLearner):
    eval_z_latency, eval_z_lost = 0, None       # evaluation: delay and lost steps, fixed beforehand (realworld.py)

    def __init__(self, method: str, a: dict):
        super().__init__("ippo", a)     # PPO hyper-parameters and self.kind; the networks are replaced below
        self.method = method
        self.variant = str(a.get("hammer_variant") or "v3")
        if self.variant not in ("v2", "v3"):
            raise ValueError(f"--hammer-variant {self.variant}")
        sigma = a.get("hammer_sigma")
        self.sigma = (0.2 if sigma is None else float(sigma)) if self.variant == "v3" else 0.0
        self.msg_dim = int(a.get("msg_dim") or 4)
        self.master_canon = bool(a.get("master_canon", False))
        hid = _hidden(a)
        d = local_obs_dim(self.kind, self.agent_id) + self.msg_dim
        act = nn.ReLU if a.get("hammer_relu") else nn.Tanh
        self.actor = mlp(d, hid, 1, act)
        self.critic = mlp(d, hid, 1, act)
        out = N_CTRL * self.msg_dim
        if str(a.get("master_arch") or "mlp") == "attn":
            from src.baseline.qmix import AttnMaster
            self.central = AttnMaster(CENTRAL_DIM, out, n_plans=N_CTRL)       # ends in tanh
        else:
            self.central = nn.Sequential(mlp(CENTRAL_DIM, hid, out, act), nn.Tanh())
        # Optional label loss on the messages (off = plain HAMMER)
        self.aux = float(a.get("master_aux") or 0.0)
        target = str(a.get("aux_target") or "order")
        self.order_head = nn.Linear(self.msg_dim, 2) if self.aux > 0 and target in ("order", "both") else None
        self.sched_head = nn.Linear(self.msg_dim, 1) if self.aux > 0 and target in ("sched", "both") else None
        self._fcfs = None
        if self.sched_head is not None:
            from src.baseline.rb_sched import make_scheduler
            self._fcfs = make_scheduler(margin=float(a.get("aux_fcfs_margin") or 0.25),
                                        box=float(a.get("aux_fcfs_box") or 11.0))
        self.channel = Channel(a)
        if self.aux > 0 and self.channel.on:
            raise ValueError("hammer: --master-aux has no version for late or lost messages")
        lr = float(a.get("lr", 3e-4))
        mlr = a.get("master_lr")
        self._c_params = [p for m in (self.central, self.order_head, self.sched_head) if m is not None
                          for p in m.parameters()]
        self.opt_pi = torch.optim.Adam(self.actor.parameters(), lr=lr, eps=1e-5)
        self.opt_v = torch.optim.Adam(self.critic.parameters(), lr=lr, eps=1e-5)
        self.opt_c = torch.optim.Adam(self._c_params, lr=lr if mlr is None else float(mlr), eps=1e-5)
        self.episode_reset()

    # ── messages ──
    def messages(self, c_in, eps=None):
        """(B, CENTRAL_DIM) -> (B, N_CTRL, msg_dim); eps: channel noise of the same shape, None = none (execution)."""
        m = self.central(c_in).view(-1, N_CTRL, self.msg_dim)
        if self.variant == "v2":
            return m
        return torch.sigmoid(m if eps is None else m + self.sigma * eps)

    # ── acting ──
    def episode_reset(self):
        self._prev = None               # (actions, first-step frame) of the running episode
        self._eps, self._sched, self._prevs, self._sent = [], [], [], []
        self.channel.reset()
        if self._fcfs is not None:
            self._fcfs.episode_reset()

    def _act_logits(self, gs, ctrl, active, eps):
        if self._prev is None:
            self._prev = (np.zeros(N_CTRL, np.float32), canon_k(gs) if self.master_canon else 0)
        prev, k = self._prev
        self._prevs.append(prev * np.asarray(active, bool))
        u = self.messages(torch.as_tensor(central_input(canon_gs(gs, k), self._prevs[-1])), eps)[0]
        test = eps is None and self.eval_z_lost is not None
        if test or (eps is not None and self.channel.on):
            self._sent.append(u)
            u = self._sent[self.channel.step((self.eval_z_latency, self.eval_z_lost) if test else None)]
        self.last_msg = u.numpy().copy()
        o = torch.as_tensor(local_obs(gs, ctrl, self.kind, self.agent_id))
        return self.actor(torch.cat([o, u], -1)).squeeze(-1)

    def _remember(self, acts, active):
        self._prev = (_signed(acts, active), self._prev[1])
        return acts

    @torch.no_grad()
    def act(self, gs, ctrl, active):
        if self._fcfs is not None:      # training-time label only, never an input
            go = self._fcfs.decide(gs, active)
            present = np.any(np.asarray(gs, np.float32).reshape(N_SLOTS, -1)[:N_CTRL, :STATE_DIM] != 0, axis=1)
            self._sched.append((np.asarray(go, np.float32), np.asarray(active, bool) & present))
        eps = torch.randn(1, N_CTRL, self.msg_dim)
        self._eps.append(eps[0].numpy())
        p = torch.sigmoid(self._act_logits(gs, ctrl, active, eps))
        return self._remember(torch.bernoulli(p).long().tolist(), active)

    @torch.no_grad()
    def greedy_act(self, gs, ctrl, active):
        return self._remember((self._act_logits(gs, ctrl, active, None) > 0).long().tolist(), active)

    def eval_mode(self):
        super().eval_mode()
        self.central.eval()

    def state_dict(self):
        return {**super().state_dict(), "central": self.central.state_dict()}

    def load_state_dict(self, sd):
        super().load_state_dict(sd)
        self.central.load_state_dict(sd["central"])

    def param_counts(self) -> dict:
        return {"actor": n_params(self.actor), "critic": n_params(self.critic), "central": n_params(self.central),
                "execution": n_params(self.actor, self.central)}

    # ── learning ──
    def observe(self, traj: dict) -> dict | None:
        T = len(traj["team_r"])
        eps, sched, src = self._eps, self._sched, self.channel.sources(T)
        # what the central agent was told about the last actions; it can differ from traj["act"] when nobody controls a car
        prevs = {"prev": np.stack(self._prevs).astype(np.float32)} if T and len(self._prevs) == T else {}
        if len(eps) != T:               # the caller did not act through learner.act: fresh noise
            eps = list(torch.randn(T, N_CTRL, self.msg_dim).numpy())
        if len(sched) != T:             # same case: no scheduler label
            sched = [(np.zeros(N_CTRL, np.float32), np.zeros(N_CTRL, bool))] * T
        self.episode_reset()
        return super().observe({**traj, **prevs, "src": src, "eps": np.stack(eps), "go": np.stack([g for g, _ in sched]),
                                "go_ok": np.stack([v for _, v in sched])})

    def _episode_inputs(self, tr):
        """Central inputs of the T states and of the state after the last step, as they were when acting."""
        k = canon_k(tr["gs"][0]) if self.master_canon else 0
        sa = _signed(tr["act"], tr["active"])
        prev = tr["prev"] if "prev" in tr else np.concatenate([np.zeros((1, N_CTRL), np.float32), sa[:-1]]) * tr["active"]
        return (central_input(canon_gs(tr["gs"], k), prev),
                central_input(canon_gs(tr["next_gs"][-1:], k), sa[-1:] * tr["next_active"][-1:]))

    @torch.no_grad()
    def _samples(self, trajs):
        S = {k: [] for k in ("x", "c", "i", "eps", "a", "adv", "ret", "gs", "go", "go_ok")}
        for tr in trajs:
            c, c_last = self._episode_inputs(tr)
            eps, last = tr["eps"], len(c)
            if self.channel.on:         # the messages that the cars held, not the ones sent at the same step
                last = tr["src"][-1]
                c, eps, held = c[tr["src"][:-1]], eps[tr["src"][:-1]], (c[last:last + 1], eps[last:last + 1])
            u = self.messages(torch.as_tensor(c), torch.as_tensor(eps)).numpy()
            u_last = (self.messages(torch.as_tensor(c_last)) if last == len(c)
                      else self.messages(torch.as_tensor(held[0]), torch.as_tensor(held[1]))).numpy()[0]
            obs = batch_local_obs(tr["gs"], tr["ctrl"], self.kind, self.agent_id)
            o_last = local_obs(tr["next_gs"][-1], tr["next_ctrl"][-1], self.kind, self.agent_id)
            for i in range(N_CTRL):
                idx = np.flatnonzero(tr["active"][:, i])
                if len(idx) == 0:
                    continue
                r = (tr["per_vehicle"][idx, i] if self.own_reward else tr["team_r"][idx]) * self.reward_scale
                # A car is active until it arrives, so a non-terminal trajectory ends at the last step.
                terminal = tr["done"] or not tr["next_active"][idx[-1], i]
                v = self._v(np.concatenate([obs[idx, i], u[idx, i]], 1))
                v_last = self._v(np.concatenate([o_last[i], u_last[i]])[None])[0]
                adv, ret = gae(r, v, v_last, terminal, self.gamma, self.lam)
                for key, val in (("x", obs[idx, i]), ("c", c[idx]), ("i", np.full(len(idx), i)), ("adv", adv),
                                 ("ret", ret), ("eps", eps[idx]), ("a", tr["act"][idx, i]), ("gs", tr["gs"][idx]),
                                 ("go", tr["go"][idx, i]), ("go_ok", tr["go_ok"][idx, i])):
                    S[key].append(val)
        D = {k: torch.as_tensor(np.concatenate(v)) for k, v in S.items()}
        return {k: v.float() if v.is_floating_point() else v for k, v in D.items()}

    def _local_input(self, D, b):
        """[o_i, u_i] of samples b, with gradient to the central agent through u_i."""
        u = self.messages(D["c"][b], D["eps"][b])[torch.arange(len(b)), D["i"][b]]
        return torch.cat([D["x"][b], u], -1), u

    def _label_loss(self, D, b, u):
        loss = u.new_zeros(())
        if self.order_head is not None:
            from src.baseline.qmix import QMixLearner
            tgt, ok = QMixLearner._aux_targets(None, D["gs"][b])              # uses the state only
            n = torch.arange(len(b))
            err = ((self.order_head(u) - tgt[n, D["i"][b]]) ** 2).sum(-1) * ok[n, D["i"][b]].float()
            loss = loss + err.sum() / ok[n, D["i"][b]].float().sum().clamp_min(1.0)
        if self.sched_head is not None:
            ok = D["go_ok"][b].float()
            bce = F.binary_cross_entropy_with_logits(self.sched_head(u).squeeze(-1), D["go"][b], reduction="none") * ok
            loss = loss + bce.sum() / ok.sum().clamp_min(1.0)
        return loss

    def _update(self, trajs) -> dict:
        D = self._samples(trajs)
        N = len(D["adv"])
        with torch.no_grad():
            old_logp, _ = self._logp_ent(self._local_input(D, torch.arange(N))[0], D["a"], None)
        adv = D["adv"]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8) if N > 1 else adv * 0
        stats = []
        for _ in range(self.n_epochs):
            perm = torch.randperm(N)
            for s in range(0, N, self.minibatch):
                b = perm[s:s + self.minibatch]
                xu, u = self._local_input(D, b)
                logp, ent = self._logp_ent(xu, D["a"][b], None)
                ratio = torch.exp(logp - old_logp[b])
                pg = -torch.min(ratio * adv[b], ratio.clamp(1 - self.clip, 1 + self.clip) * adv[b]).mean()
                loss_v = 0.5 * F.mse_loss(self.critic(xu).squeeze(-1), D["ret"][b])
                loss = pg - self.ent_coef * ent.mean() + loss_v
                if self.aux > 0:
                    loss = loss + self.aux * self._label_loss(D, b, u)
                for opt in (self.opt_pi, self.opt_v, self.opt_c):
                    opt.zero_grad()
                loss.backward()
                for params, opt in ((self.actor.parameters(), self.opt_pi), (self.critic.parameters(), self.opt_v),
                                    (self._c_params, self.opt_c)):
                    nn.utils.clip_grad_norm_(params, self.max_grad_norm)
                    opt.step()
                stats.append((pg.item(), loss_v.item(), ent.mean().item()))
        self.n_updates += 1
        m = np.mean(stats, 0)
        return {"pg_loss": float(m[0]), "v_loss": float(m[1]), "entropy": float(m[2]), "samples": N}
