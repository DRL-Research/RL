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

Variants (same learner, same hyper-parameters):
  qmix_full / vdn_full  agent input = own state ++ 25-D global state s (local_obs kind 'full'):
              the information the MAPS-Q Master has, without a bottleneck.
  maps_q      value-decomposition MAPS: a Master M(s) -> z = tanh(MLP(s)) ∈ R^d (d = --embedding-size,
              MLP 128-128 ReLU on the 25-D MAPS Master input s) is broadcast to the shared agent
              Q-net, Q(o_i, z, ·). Mixer = --mixer (vdn | qmix). The Master is trained end-to-end by
              the TD loss (z computed with gradient in the online Q, DIAL-style); the target uses the
              target Master + target agent net (+ target mixer), synced on the target schedule.
              --z-override zero (z ≡ 0: architecture-matched no-channel control) / random
              (z ~ U(-1,1) iid per step) ; --z-noise σ adds N(0, σ²) to z when acting and in the
              online TD forward.
  central_q   one central network (CentralQ) sees every vehicle and outputs the Q-values of every vehicle's action;
              no message and no per-vehicle worker. Everything else (replay, double Q, target nets, --mixer,
              --agent-aux labels with --aux-target) is the code the methods above use. Needs --master-arch attn;
              --master-canon rotates its input exactly as the Master's.
  maps_q --imitate sched
              the same networks (Master, message, shared Worker), trained only to copy the hand-built scheduler;
              the reward is never used. DAgger (Ross et al. 2011) rather than cloning of the scheduler's own drives,
              because a copy that never saw the states its mistakes lead to is a weak baseline:
              loss     cross-entropy between softmax(Q(o_i, z_i, .)) and the scheduler's action for car i in the
                       visited state, mean over active cars, in place of the TD loss. Its gradient reaches the Master
                       through z_i, as the TD gradient does. The mixer and target networks get no gradient.
              acting   each step the scheduler drives all cars with probability beta, else the learner's argmax does,
                       with --eps-final random actions per car. beta falls linearly from 1 to 0 over
                       --eps-decay-episodes (the schedule of MAPS's exploration); after that the learner drives.
              labels   the scheduler decides in every visited state, whoever drives. With --aux-corrupt P it is the
                       weak scheduler, both as label maker and as driver.
              rest     episodes, buffer, batch, updates per episode, optimiser and learning rates as given for MAPS.
                       The label losses (--master-aux) stay as given: with MAPS's flags the arms differ in TD loss
                       against imitation loss (and who drives in training); --master-aux 0 leaves the copying alone.
              channel  with --z-train-latency / --z-train-loss the learner sees the message that the cars held, and
                       copies what the scheduler does in the step in which it acts (--label-at-use).
              eval     greedy argmax, as for every value method.
  maps_q --guide-weight W [--guide-final F --guide-episodes N --guide-margin M]
              guided MAPS: MAPS's TD loss plus a copying loss on the vehicles' own actions that fades.
              loss     TD + w * mean over active cars of [max_a (Q(o_i, z_i, a) + M * 1[a != g_i]) - Q(o_i, z_i, g_i)],
                       g_i = the scheduler's action (large-margin loss of DQfD, Hester et al. 2018). It is zero once the
                       scheduler's action leads by M, so it does not inflate the Q-values as a cross-entropy would.
                       w falls linearly from W to F over the first N training episodes and stays at F.
              acting, labels, channel   exactly as for --imitate sched (the scheduler drives first; beta falls to 0 over
                       --eps-decay-episodes). The rewards of those episodes are used by the TD loss.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.baseline.common import (GLOBAL_DIM, N_CTRL, N_SLOTS, NBR_FEAT, STATE_DIM, batch_local_obs, local_obs, local_obs_dim, mlp,
                                 canon_gs, canon_k, n_params, sense_kind, with_own_obs)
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


class Master(nn.Module):
    """MLP Master over the flat global state. With ``discrete`` = K > 0 the head emits K logits per
    plan (one plan, or one per agent with ``n_plans`` = N_CTRL) and z = one-hot(code) @ E, E a learned
    K x d codebook (straight-through Gumbel-softmax while ``stochastic``; argmax otherwise)."""

    def __init__(self, state_dim: int, d: int, hidden=(128, 128), discrete: int = 0, n_plans: int = 1):
        super().__init__()
        self.d, self.K, self.n_plans = d // n_plans, int(discrete), n_plans
        self.stochastic = False
        self.net = self._trunk(state_dim, hidden, n_plans * self.K if self.K else d)
        if self.K:
            self.codebook = nn.Parameter(torch.randn(self.K, self.d) * 0.5)
        self.last_codes = None

    def _trunk(self, state_dim, hidden, out):
        return mlp(state_dim, list(hidden), out)

    def _head(self, out):
        if not self.K:
            return torch.tanh(out)
        logits = out.view(-1, self.n_plans, self.K)
        if self.stochastic:
            onehot = F.gumbel_softmax(logits, tau=1.0, hard=True)
        else:
            onehot = F.one_hot(logits.argmax(-1), self.K).float()
        self.last_codes = onehot.argmax(-1).detach()
        return (onehot @ self.codebook).view(out.shape[0], -1)

    def forward(self, s):
        return self._head(self.net(s))


class AttnMaster(Master):
    """--master-arch attn: a transformer over the N_SLOTS Master slots ([x, y, vx, vy, type] each),
    with learned slot-position embeddings (slot i = controlled car i, then background). Broadcast z:
    mean-pooled readout; --per-agent-z: z_i read out at controlled slot i (an addressed plan)."""

    def __init__(self, state_dim: int, d: int, hidden=(128, 128), discrete: int = 0, n_plans: int = 1,
                 width: int = 32, layers: int = 2, heads: int = 4, model_slots: int | None = None):
        self.width, self.layers, self.heads = width, layers, heads
        # Rows of the Master (learned position embeddings). Default = N_SLOTS (the env's slots).
        # MAPS_MODEL_SLOTS = M > N_SLOTS pads the env's N_SLOTS rows with M - N_SLOTS all-zero rows,
        # i.e. rows that look exactly like cars that have already crossed and left. Used for
        # car-count transfer (a model trained with M rows evaluated on fewer cars) and for the
        # padded-row q_both variant (trained on few cars with spare rows, evaluated on more).
        self.model_slots = int(model_slots or os.environ.get("MAPS_MODEL_SLOTS") or N_SLOTS)
        if self.model_slots < N_SLOTS:
            raise ValueError(f"MAPS_MODEL_SLOTS={self.model_slots} < N_SLOTS={N_SLOTS}")
        super().__init__(state_dim, d, hidden, discrete, n_plans)

    def _trunk(self, state_dim, hidden, out):
        self.slot_dim = state_dim // N_SLOTS
        self.embed = nn.Linear(self.slot_dim, self.width)
        self.pos = nn.Parameter(torch.randn(self.model_slots, self.width) * 0.1)
        layer = nn.TransformerEncoderLayer(self.width, self.heads, 2 * self.width, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, self.layers, enable_nested_tensor=False)
        per_plan = out // self.n_plans
        return nn.Linear(self.width, per_plan)

    def forward(self, s):
        x = s.view(-1, N_SLOTS, self.slot_dim)
        if self.model_slots > N_SLOTS:   # pad with empty rows (a departed car's row is all zeros)
            x = F.pad(x, (0, 0, 0, self.model_slots - N_SLOTS))
        h = self.enc(self.embed(x) + self.pos)   # (B, model_slots, w)
        if self.n_plans == 1:
            out = self.net(h.mean(1))
        else:
            out = self.net(h[:, : self.n_plans]).reshape(s.shape[0], -1)
        return self._head(out)


class ResidualAgentQ(nn.Module):
    """--z-residual: Q(o, z) = base(o) + delta(o, z); delta's output layer is zero-initialised,
    so at initialisation the agent is exactly the own-state VDN/QMIX agent and z can only add."""

    def __init__(self, d_o: int, d_z: int, hidden):
        super().__init__()
        self.d_o = d_o
        self.base = mlp(d_o, hidden, 2)
        self.delta = mlp(d_o + d_z, hidden, 2)
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, x):                 # x = [o, z] (B, d_o + d_z)
        return self.base(x[:, : self.d_o]) + self.delta(x)


class AttnWorkerQ(nn.Module):
    """--worker-arch attn (own-state / --sense-radius obs): a permutation-invariant per-car Q-net.
    Tokens = own state + each sensed neighbour [dx, dy, dvx, dvy, present]; empty neighbour slots are
    masked. A small transformer runs over [own; neighbours] and the own token's readout, concatenated
    with the remaining inputs (agent id / z), goes through the MLP head. Without neighbour blocks it
    reduces to an MLP on the own token."""

    def __init__(self, d_in: int, hidden, n_nbr: int, nbr_feat: int, own_dim: int,
                 width: int = 64, layers: int = 2, heads: int = 4):
        super().__init__()
        self.own_dim, self.n_nbr, self.nbr_feat = own_dim, n_nbr, nbr_feat
        self.d_rest = d_in - own_dim - n_nbr * nbr_feat
        self.own_emb = nn.Linear(own_dim, width)
        self.nbr_emb = nn.Linear(nbr_feat, width)
        layer = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = mlp(width + own_dim + self.d_rest, list(hidden), 2)

    def forward(self, x):
        own = x[:, : self.own_dim]
        if self.n_nbr == 0:   # own-state obs: no neighbour tokens, the encoder sees the own token only
            h = self.enc(self.own_emb(own).unsqueeze(1))[:, 0]
            return self.head(torch.cat([h, own, x[:, self.own_dim:]], -1))
        nb = x[:, self.own_dim: self.own_dim + self.n_nbr * self.nbr_feat].view(-1, self.n_nbr, self.nbr_feat)
        rest = x[:, self.own_dim + self.n_nbr * self.nbr_feat:]
        tok = torch.cat([self.own_emb(own).unsqueeze(1), self.nbr_emb(nb)], 1)
        pad = torch.cat([torch.zeros(x.shape[0], 1, dtype=torch.bool), nb[:, :, -1] < 0.5], 1)
        h = self.enc(tok, src_key_padding_mask=pad)[:, 0]
        return self.head(torch.cat([h, own, rest], -1))


class CentralQ(nn.Module):
    """central_q: Q-values of all N_CTRL vehicles from the global state. The encoder is AttnMaster's (one token per
    slot, learned slot embeddings, transformer over all slots, MAPS_MODEL_SLOTS padding) with its own width / depth;
    each controlled slot's token, with that slot's own row next to it, is read out by one MLP (``hidden``).
    ``ego`` (--own-obs ego / egof, as maps_q's cars get): that row is [r, v_radial, v_tangential, speed] instead of
    [x, y, vx, vy]. Same information, only the coordinates differ."""

    def __init__(self, state_dim: int, hidden, width: int = 64, layers: int = 2, heads: int = 4,
                 model_slots: int | None = None, ego: bool = False):
        super().__init__()
        self.ego = ego
        self.model_slots = int(model_slots or os.environ.get("MAPS_MODEL_SLOTS") or N_SLOTS)
        if self.model_slots < N_SLOTS:
            raise ValueError(f"MAPS_MODEL_SLOTS={self.model_slots} < N_SLOTS={N_SLOTS}")
        self.slot_dim = state_dim // N_SLOTS
        self.embed = nn.Linear(self.slot_dim, width)
        self.pos = nn.Parameter(torch.randn(self.model_slots, width) * 0.1)
        layer = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = mlp(width + self.slot_dim, list(hidden), 2)

    def features(self, s):
        """(B, GLOBAL_DIM) -> last hidden layer of the readout, (B, N_CTRL, hidden[-1])."""
        x = s.view(-1, N_SLOTS, self.slot_dim)
        if self.model_slots > N_SLOTS:
            x = F.pad(x, (0, 0, 0, self.model_slots - N_SLOTS))
        h = self.enc(self.embed(x) + self.pos)[:, :N_CTRL]
        x = x[:, :N_CTRL]
        if self.ego:                                # torch version of common.ego_features
            p, v = x[:, :, :2], x[:, :, 2:4]
            r = p.norm(dim=-1, keepdim=True)
            tang = p[:, :, :1] * v[:, :, 1:] - p[:, :, 1:] * v[:, :, :1]
            rv = torch.cat([(p * v).sum(-1, keepdim=True), tang], -1) / r.clamp_min(1e-6) * (r >= 1e-6)
            x = torch.cat([r, rv, v.norm(dim=-1, keepdim=True), x[:, :, 4:]], -1)
        return self.head[:-1](torch.cat([h, x], -1))

    def forward(self, s):
        return self.head[-1](self.features(s))      # (B, N_CTRL, 2)


VALUE_VARIANTS = {   # method -> (mixer, obs kind, has Master)
    "qmix": ("qmix", "local", False), "vdn": ("vdn", "local", False),
    "qmix_full": ("qmix", "full", False), "vdn_full": ("vdn", "full", False),
    "maps_q": (None, "local", True), "central_q": (None, "local", False),
}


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

    def add_plan(self, sp, nsp):
        """MAPS-Q --z-period: the global state the held z was computed from (s_plan) for the
        transitions just added by add() (call right after add with the same length)."""
        if not hasattr(self, "sp"):
            self.sp = np.zeros_like(self.s)
            self.nsp = np.zeros_like(self.ns)
        T = len(sp)
        for k in range(T):
            j = (self.i - T + k) % self.cap
            self.sp[j], self.nsp[j] = sp[k], nsp[k]

    def sample_plan(self):
        return torch.as_tensor(self.sp[self._idx]), torch.as_tensor(self.nsp[self._idx])

    def add_sched(self, go, valid):
        """--aux-target sched/both: the FCFS scheduler's per-car decision (1 = go, 0 = yield) at
        the plan state sp, and its validity mask (car active and present), for the transitions just
        added by add() (call right after add with the same length)."""
        if not hasattr(self, "fgo"):
            self.fgo = np.zeros((self.cap, N_CTRL), np.float32)
            self.fvalid = np.zeros((self.cap, N_CTRL), bool)
        T = len(go)
        for k in range(T):
            j = (self.i - T + k) % self.cap
            self.fgo[j], self.fvalid[j] = go[k], valid[k]

    def sample_sched(self):
        return torch.as_tensor(self.fgo[self._idx]), torch.as_tensor(self.fvalid[self._idx])

    def sample(self, b: int):
        idx = np.random.randint(0, self.n, size=b)
        self._idx = idx
        t = lambda x: torch.as_tensor(x[idx])
        return (t(self.o), t(self.s), t(self.a), t(self.m), t(self.r), t(self.no), t(self.ns), t(self.nm),
                t(self.d))


class QMixLearner:
    z_train_channel = False      # for learners pickled before the option existed
    teacher = False
    label_gs, label_at_use = None, False      # src/baseline/realworld.py: the true state for the labels; see --label-at-use
    eval_z_lost = None      # evaluation: the steps whose message is lost, fixed beforehand (src/baseline/realworld.py)
    central = False              # central_q (same reason)
    aux_corrupt = 0.0
    imitate = "none"
    guide = guide_final = guide_margin = 0.0
    guide_episodes = 1
    eval_z_out_from, eval_z_out_zero = None, False   # eval only (src/baseline/disturb.py): no message from this step on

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
        mixer_kind, self.obs_kind, self.has_master = VALUE_VARIANTS[method]
        self.obs_kind = with_own_obs(sense_kind(self.obs_kind, a.get("sense_radius")), a.get("own_obs"))   # --sense-radius: local sensing
        if mixer_kind is None:
            mixer_kind = str(a.get("mixer") or "vdn")
            if mixer_kind not in ("vdn", "qmix"):
                raise ValueError(f"--mixer {mixer_kind}")
        self.mixer_kind = mixer_kind
        self.z_dim = int(a.get("embedding_size") or 4) if self.has_master else 0
        self.z_override = str(a.get("z_override") or "none") if self.has_master else "none"
        if self.z_override not in ("none", "zero", "random"):
            raise ValueError(f"--z-override {self.z_override}")
        self.z_noise = float(a.get("z_noise") or 0.0) if self.has_master else 0.0
        self.central = method == "central_q"
        if self.central:
            if str(a.get("master_arch") or "mlp") != "attn":
                raise ValueError("central_q needs --master-arch attn")
            if float(a.get("master_aux") or 0.0) > 0:
                raise ValueError("central_q: the label loss weight is --agent-aux (targets: --aux-target)")
        # ── MAPS-Q v3 options (all off by default = MAPS-Q of b38b405) ──
        hm = self.has_master
        self.z_residual = bool(a.get("z_residual", False)) and hm          # A1
        self.z_dropout = float(a.get("z_dropout") or 0.0) if hm else 0.0   # A2
        self.z_warmup_eps = int(float(a.get("z_warmup_frac") or 0.0) * int(a.get("episodes") or 0)) if hm else 0  # A3
        self.per_agent_z = bool(a.get("per_agent_z", False)) and hm        # B4
        self.mixer_z = bool(a.get("mixer_z", False)) and hm                # B5
        if self.mixer_z and mixer_kind != "qmix":
            raise ValueError("--mixer-z needs --mixer qmix")
        self.z_period = max(1, int(a.get("z_period") or 1)) if hm else 1   # C6
        self.z_ib = float(a.get("z_ib") or 0.0) if hm else 0.0             # C7
        # Scenario search: --master-aux lambda. Self-supervised auxiliary loss on the per-agent plan
        # z_i: a linear head must read car i's arrival order (rank of time-to-centre among the cars
        # present) and the time gap to the car arriving just before it, both computed from the
        # current global state (no expert, no future). Needs --per-agent-z.
        self.master_aux = float(a.get("master_aux") or 0.0) if hm else 0.0
        # --shared-aux (one proto-plan broadcast to every car): the same targets for ALL cars are read
        # from the single z, by linear heads with one output block per car.
        self.shared_aux = bool(a.get("shared_aux", False)) and hm
        if self.shared_aux and self.per_agent_z:
            raise ValueError("--shared-aux is for the broadcast z (no --per-agent-z)")
        if self.master_aux > 0 and not (self.per_agent_z or self.shared_aux):
            raise ValueError("--master-aux needs --per-agent-z or --shared-aux")
        # --aux-target: what the aux head on z_i reads. order (default) = the arrival-order targets
        # above; sched = BCE on the go(1)/yield(0) decision an AIM-style FCFS reservation scheduler
        # (src/baseline/fcfs.py) takes for car i on the same global state, computed while ACTING
        # and stored in replay (training-time target only: never used for actions, eval or the
        # Worker's input); both = sum of the two losses, separate heads.
        self.aux_target = str(a.get("aux_target") or "order") if hm else "order"
        if self.aux_target not in ("order", "sched", "both"):
            raise ValueError(f"--aux-target {self.aux_target}")
        self.aux_order = self.master_aux > 0 and self.aux_target in ("order", "both")
        self.aux_sched = self.master_aux > 0 and self.aux_target in ("sched", "both")
        # --aux-pretrain-episodes N: while episodes < N the TD loss does not reach the Master (z is
        # detached on the TD path); the Master and aux head(s) learn from the aux loss only.
        # --aux-warmup-episodes M: aux weight ramps linearly 0 -> --master-aux over episodes [0, M].
        self.aux_pretrain = int(a.get("aux_pretrain_episodes") or 0) if hm else 0
        self.aux_warmup = int(a.get("aux_warmup_episodes") or 0) if hm else 0
        if (self.aux_pretrain > 0 or self.aux_warmup > 0) and self.master_aux <= 0:
            raise ValueError("--aux-pretrain-episodes / --aux-warmup-episodes need --master-aux > 0")
        # --agent-aux (qmix / vdn, no Master): the same targets, chosen by the same --aux-target, for the car's own Q-net
        self.agent_aux = 0.0 if hm else float(a.get("agent_aux") or 0.0)
        agent_target = str(a.get("aux_target") or "order") if self.agent_aux > 0 else None
        if agent_target in ("sched", "both"):
            self.aux_sched = True
        self.imitate = str(a.get("imitate") or "none")
        if self.imitate not in ("none", "sched"):
            raise ValueError(f"--imitate {self.imitate}")
        self.guide, self.guide_final = float(a.get("guide_weight") or 0.0), float(a.get("guide_final") or 0.0)
        self.guide_episodes, self.guide_margin = int(a.get("guide_episodes") or 1), float(a.get("guide_margin") or 0.0)
        if min(self.guide, self.guide_final, self.guide_margin) < 0 or (self.guide_final > 0 and self.guide <= 0):
            raise ValueError("--guide-weight / --guide-final / --guide-margin: no negative values, and --guide-final needs --guide-weight")
        if self.guide > 0 and self.imitate != "none":
            raise ValueError("--guide-weight keeps the reward, --imitate drops it: use one of them")
        self.teacher = self.imitate != "none" or self.guide > 0      # the scheduler's actions are recorded, and it drives first
        channel = a.get("z_train_latency") or a.get("z_train_loss")
        if self.guide > 0 and not hm:
            raise ValueError("--guide-weight needs maps_q")
        if self.teacher and (not (hm or self.central) or self.z_period != 1 or (channel and not a.get("label_at_use"))):
            raise ValueError("--imitate / --guide-weight need maps_q (--imitate also central_q) with --z-period 1, and --label-at-use with a training channel")
        self._fcfs, self._sched_buf, self._aux_log = None, [], []
        if self.aux_sched or self.teacher:
            from src.baseline.rb_sched import make_scheduler   # intersection: fcfs.FCFSReservationPolicy
            self._fcfs = make_scheduler(margin=float(a.get("aux_fcfs_margin") or 0.25),
                                        box=float(a.get("aux_fcfs_box") or 11.0))
        # --aux-corrupt P: the labels come from a scheduler that makes mistakes (src/baseline/weak_sched.py)
        self.aux_corrupt = float(a.get("aux_corrupt") or 0.0)
        if self.aux_corrupt > 0:
            if self._fcfs is None:
                raise ValueError("--aux-corrupt needs the scheduler's labels (--aux-target sched / both, or --imitate)")
            from src.baseline.weak_sched import WeakScheduler
            self._fcfs = WeakScheduler(self._fcfs, self.aux_corrupt, seed=int(a.get("seed") or 0),
                                       hold=int(a.get("aux_corrupt_hold") or 4),
                                       mode=str(a.get("aux_corrupt_mode") or "random"))
        # ── P0 (z-coordination plan) ──
        self.master_arch = str(a.get("master_arch") or "mlp") if hm else "mlp"      # M3
        self.z_discrete = int(a.get("z_discrete") or 0) if hm else 0                # M4
        self.master_canon = bool(a.get("master_canon", False)) if hm or self.central else False   # rotation-canonical Master input
        self._canon_k = 0
        self.z_control = str(a.get("z_control") or "none") if hm else "none"        # randproj / shuffled
        if self.z_control not in ("none", "randproj", "shuffled"):
            raise ValueError(f"--z-control {self.z_control}")
        self._bank, self._bank_pending = [], []    # shuffled: global states of earlier episodes
        d = local_obs_dim(self.obs_kind, self.agent_id)
        hid = _hidden(a)
        if self.central:
            mk_c = lambda: CentralQ(GLOBAL_DIM, hid, int(a.get("central_width") or 64), int(a.get("central_layers") or 2),
                                    ego=(a.get("own_obs") or "abs") != "abs")
            self.q, self.q_t = mk_c(), mk_c()
        elif self.z_residual:
            self.q = ResidualAgentQ(d, self.z_dim, hid)
            self.q_t = ResidualAgentQ(d, self.z_dim, hid)
        elif str(a.get("worker_arch") or "mlp") == "attn":
            n_nbr = (N_SLOTS - 1) if "nbr:" in self.obs_kind else 0
            mk_w = lambda: AttnWorkerQ(d + self.z_dim, hid, n_nbr, NBR_FEAT, STATE_DIM)
            self.q, self.q_t = mk_w(), mk_w()
        else:
            self.q = mlp(d + self.z_dim, hid, 2)
            self.q_t = mlp(d + self.z_dim, hid, 2)
        mix_in = (self.z_dim * (N_CTRL if self.per_agent_z else 1)) if self.mixer_z else GLOBAL_DIM
        self.mixer = QMixer(N_CTRL, mix_in, int(a.get("mixer_embed", 32))) if mixer_kind == "qmix" else VDNMixer()
        self.mixer_t = QMixer(N_CTRL, mix_in, int(a.get("mixer_embed", 32))) if mixer_kind == "qmix" else VDNMixer()
        self.master = self.master_t = None
        if self.has_master:
            m_out = self.z_dim * (N_CTRL if self.per_agent_z else 1)
            cls = AttnMaster if self.master_arch == "attn" else Master
            mk = lambda: cls(GLOBAL_DIM, m_out, discrete=self.z_discrete,
                             n_plans=N_CTRL if self.per_agent_z else 1)
            self.master, self.master_t = mk(), mk()
            self.master.stochastic = self.z_discrete > 0      # Gumbel sampling while training
            if self.z_control == "randproj":   # frozen random Master: z = a fixed random function of s
                for p_ in self.master.parameters():
                    p_.requires_grad_(False)
        k_aux = N_CTRL if self.shared_aux else 1
        self.aux_head = nn.Linear(self.z_dim, 2 * k_aux) if self.aux_order else None
        self.sched_head = nn.Linear(self.z_dim, k_aux) if self.aux_sched and hm else None
        self._plan_step, self._plan_z = 0, None
        # Eval-time z-channel interventions (scripts/eval_job.py --z-latency / --z-loss-p; 0 = off,
        # never set during training): Workers act on the z computed k steps ago (the oldest one
        # while fewer than k exist), and each step's z is lost with prob p (Workers keep the last
        # delivered z; the first z of an episode is always delivered).
        self.eval_z_latency, self.eval_z_loss_p = 0, 0.0
        self._z_hist, self._z_rx, self.z_packets_lost = [], None, 0
        # --z-train-latency K / --z-train-loss P: the same channel while TRAINING. Every episode draws a delay from
        # 0..K steps and a loss rate from [0, P]. Replay stores, for every step, the state whose message the Workers
        # held, so the TD and auxiliary losses see the message as it was received. Off by default.
        self.z_train_latency, self.z_train_loss = int(a.get("z_train_latency") or 0), float(a.get("z_train_loss") or 0.0)
        # central_q: the same channel carries its commands. A command is a function of the state it was computed from, so a late
        # command is the network's answer to an old state, and training learns the best answer for the step that uses it.
        self.z_train_channel = (self.has_master or self.central) and (self.z_train_latency > 0 or self.z_train_loss > 0)
        if self.z_train_channel and (self.z_period != 1 or self.z_control != "none"):
            raise ValueError("--z-train-latency / --z-train-loss need --z-period 1 and --z-control none")
        self._ep_latency, self._ep_loss, self._z_src = 0, 0.0, []
        # --label-at-use: the scheduler label of a step is its decision for that step, although the message was sent earlier
        self.label_at_use = bool(a.get("label_at_use", False))
        self._training = True
        self._sync()
        lr = float(a.get("lr", 5e-4))
        params = list(self.q.parameters()) + list(self.mixer.parameters())
        if self.has_master:
            mlr = a.get("master_lr")
            m_params = [p_ for p_ in self.master.parameters() if p_.requires_grad]
            if self.aux_head is not None:
                m_params += list(self.aux_head.parameters())
            if self.sched_head is not None:
                m_params += list(self.sched_head.parameters())
            groups = [{"params": params}]
            if m_params:
                groups.append({"params": m_params, "lr": float(mlr) if mlr is not None else lr})
            self.opt = torch.optim.Adam(groups, lr=lr)
            params = params + m_params
        else:
            self.opt = torch.optim.Adam(params, lr=lr)
        # --agent-aux: linear heads on the last hidden layer of the car's own Q-net. Training only; a car still sees
        # nothing but its own state.
        if self.agent_aux > 0:
            if not isinstance(self.q, (nn.Sequential, CentralQ)):
                raise ValueError("--agent-aux needs --worker-arch mlp")
            self.aux_head = nn.Linear(hid[-1], 2) if agent_target in ("order", "both") else None
            self.sched_head = nn.Linear(hid[-1], 1) if self.aux_sched else None
            self._agent_heads = [p_ for h_ in (self.aux_head, self.sched_head) if h_ is not None for p_ in h_.parameters()]
            self.opt.add_param_group({"params": self._agent_heads, "lr": lr})
        self._params = params
        self.replay = Replay(int(a.get("buffer_transitions", 100_000)), d)
        self.last_z = None
        self.episodes = 0
        self.eps = 1.0

    def _sync(self):
        self.q_t.load_state_dict(self.q.state_dict())
        self.mixer_t.load_state_dict(self.mixer.state_dict())
        if self.has_master:
            self.master_t.load_state_dict(self.master.state_dict())

    # ── MAPS-Q channel ──
    def _z(self, master, s, noise: float = 0.0):
        """z for a batch of global states s (B, 25) -> (B, d) [broadcast] or (B, N_CTRL*d)
        [--per-agent-z], with the override / warm-up applied."""
        m_out = self.z_dim * (N_CTRL if self.per_agent_z else 1)
        if self.z_override == "zero" or (self._training and self.episodes < self.z_warmup_eps):
            return torch.zeros(s.shape[0], m_out)
        if self.z_override == "random":
            return torch.rand(s.shape[0], m_out) * 2.0 - 1.0
        z = master(s)
        if noise > 0:
            z = z + noise * torch.randn_like(z)
        return z

    def _with_z(self, o, z):
        """o (B, N, d_o), z (B, d) or (B, N*d) -> (B*N, d_o + d)."""
        B = o.shape[0]
        if self.per_agent_z:
            zz = z.view(B, N_CTRL, self.z_dim)
        else:
            zz = z.unsqueeze(1).expand(B, N_CTRL, z.shape[-1])
        return torch.cat([o, zz], -1).reshape(B * N_CTRL, -1)

    def _drop(self, z):
        """--z-dropout: zero the whole z of a sample with prob p (training forward / acting only)."""
        if self.z_dropout <= 0:
            return z
        keep = (torch.rand(z.shape[0], 1) >= self.z_dropout).float()
        return z * keep

    def episode_reset(self):
        """Called by run_episode at reset: restart the --z-period plan clock (and, for
        --z-control shuffled, move the finished episode's states into the bank)."""
        self._plan_step, self._plan_z = 0, None
        self._z_hist, self._z_rx = [], None
        if self.z_train_channel:
            self._ep_latency, self._ep_loss = random.randint(0, self.z_train_latency), random.uniform(0.0, self.z_train_loss)
            self._z_src = []
        if self._fcfs is not None:
            self._fcfs.episode_reset()
            self._sched_buf = []
        if self._bank_pending:
            self._bank.extend(self._bank_pending)
            self._bank = self._bank[-5000:]
            self._bank_pending = []

    def _master_input(self, gs):
        """The global state the Master reads when acting. --z-control shuffled: a uniformly drawn
        state from an EARLIER episode (zeros before the first episode ends), so z has the right
        marginal distribution but carries no information about the current episode."""
        s = np.asarray(gs, dtype=np.float32)
        if self.master_canon:
            s = canon_gs(s, self._canon_k)
        if self.z_control != "shuffled":
            return s
        self._bank_pending.append(s.copy())
        return self._bank[random.randrange(len(self._bank))] if self._bank else np.zeros_like(s)

    @torch.no_grad()
    def _qvals(self, gs, ctrl, noise: float = 0.0, train: bool = False):
        if self.central:
            if self._plan_step == 0 and self.master_canon:
                self._canon_k = canon_k(gs)
            self._plan_step += 1
            s = torch.as_tensor(self._master_input(gs)).view(1, -1)
            if train and self.z_train_channel:
                s = self._train_channel(s)
            elif not train and self.eval_z_lost is not None:
                s = self._z_channel(s)
            return self.q(s)[0]
        o = torch.as_tensor(local_obs(gs, ctrl, self.obs_kind, self.agent_id))
        if not self.has_master:
            return self.q(o)
        if self._plan_step == 0 and self.master_canon:
            self._canon_k = canon_k(gs)          # first step of the episode fixes the frame
        if self._plan_z is None or self._plan_step % self.z_period == 0:
            z = self._z(self.master, torch.as_tensor(self._master_input(gs)).view(1, -1), noise)
            if train:
                z = self._drop(z)
            self._plan_z = z
        self._plan_step += 1
        z = self._plan_z
        if not train and (self.eval_z_latency > 0 or self.eval_z_loss_p > 0 or self.eval_z_out_from is not None
                          or self.eval_z_lost is not None):
            z = self._z_channel(z)
        elif train and self.z_train_channel:
            z = self._train_channel(z)
        self.last_z = z[0].numpy().copy()
        return self.q(self._with_z(o.unsqueeze(0), z))

    def _train_channel(self, z):
        """The message (central_q: the state behind the command) that the cars hold at this training step."""
        self._z_hist.append(z)
        t = len(self._z_hist) - 1
        lost = bool(self._z_src) and random.random() < self._ep_loss
        self._z_src.append(self._z_src[-1] if lost else max(0, t - self._ep_latency))
        return self._z_hist[self._z_src[-1]]

    def _z_channel(self, z):
        """Eval-only latency / loss on the per-step z (see eval_z_latency in __init__)."""
        self._z_hist.append(z)
        if self.eval_z_out_from is not None and len(self._z_hist) > self.eval_z_out_from:   # roadside failure
            self.z_packets_lost += 1
            return torch.zeros_like(z) if self.eval_z_out_zero else self._z_rx
        k = int(self.eval_z_latency)
        sent = self._z_hist[max(0, len(self._z_hist) - 1 - k)]
        if self.eval_z_lost is not None:
            lost = self._z_rx is not None and bool(self.eval_z_lost[len(self._z_hist) - 1])
        else:
            lost = self._z_rx is not None and self.eval_z_loss_p > 0 and random.random() < self.eval_z_loss_p
        if lost:
            self.z_packets_lost += 1
            return self._z_rx
        self._z_rx = sent
        return sent

    @torch.no_grad()
    def act(self, gs, ctrl, active):
        if self._fcfs is not None and self._training:     # training-time aux target only
            go = self._fcfs.decide(gs if self.label_gs is None else self.label_gs, active)
            pres = np.any(np.asarray(gs, np.float32).reshape(N_SLOTS, -1)[:N_CTRL, :4] != 0, axis=1)
            self._sched_buf.append((np.asarray(go, np.float32), np.asarray(active, bool) & pres))
        greedy = self._qvals(gs, ctrl, self.z_noise, train=True).argmax(-1).tolist()
        if self.teacher:
            if random.random() < (self.eps - self.eps_final) / max(1.0 - self.eps_final, 1e-9):     # beta
                return [int(x) for x in self._sched_buf[-1][0]]
            return [random.randint(0, 1) if random.random() < self.eps_final else g for g in greedy]
        return [random.randint(0, 1) if random.random() < self.eps else g for g in greedy]

    @torch.no_grad()
    def greedy_act(self, gs, ctrl, active):
        return self._qvals(gs, ctrl).argmax(-1).tolist()

    def eval_mode(self):
        self._training = False      # warm-up z≡0 is a training-only schedule
        self.q.eval(); self.mixer.eval()
        if self.has_master:
            self.master.eval()
            self.master.stochastic = False      # discrete z: argmax code at eval

    def state_dict(self):
        sd = {"q": self.q.state_dict(), "mixer": self.mixer.state_dict()}
        if self.has_master:
            sd["master"] = self.master.state_dict()
        return sd

    def load_state_dict(self, sd):
        self.q.load_state_dict(sd["q"]); self.mixer.load_state_dict(sd["mixer"])
        if self.has_master:
            self.master.load_state_dict(sd["master"])

    def param_counts(self) -> dict:
        pc = {"agent_q": n_params(self.q), "mixer": n_params(self.mixer), "execution": n_params(self.q)}
        if self.has_master:
            pc["master"] = n_params(self.master)
            pc["execution"] = n_params(self.q, self.master)
        return pc

    def observe(self, traj: dict) -> dict | None:
        T = len(traj["team_r"])
        o = batch_local_obs(traj["gs"], traj["ctrl"], self.obs_kind, self.agent_id)
        no = batch_local_obs(traj["next_gs"], traj["next_ctrl"], self.obs_kind, self.agent_id)
        d = np.zeros(T, np.float32)
        d[-1] = float(traj["done"])          # truncation is NOT terminal → bootstrapped
        self.replay.add(o, traj["gs"], traj["act"], traj["active"], traj["team_r"] * self.reward_scale,
                        no, traj["next_gs"], traj["next_active"], d)
        if self.has_master or self.central:
            gs, ngs, k = traj["gs"], traj["next_gs"], self.z_period
            if self.master_canon and len(gs):
                ck = canon_k(gs[0])
                gs, ngs = canon_gs(gs, ck), canon_gs(ngs, ck)
            p = lambda t: (t // k) * k
            if self.z_train_channel:
                src = self._z_src if len(self._z_src) == T else list(range(T))
                if T:      # message held at the bootstrap state of the last step: delayed as usual, not lost
                    last = max(0, T - self._ep_latency)
                    sp = gs[np.array(src)]
                    nsp = np.concatenate([sp[1:], (ngs[-1:] if last == T else gs[last:last + 1])])
                else:
                    sp, nsp = gs, ngs
            else:
                sp = np.stack([gs[p(t)] for t in range(T)]) if T else gs
                nsp = np.stack([(gs[p(t + 1)] if t + 1 < T else (ngs[t] if (t + 1) % k == 0 else gs[p(t)]))
                                for t in range(T)]) if T else ngs
            self.replay.add_plan(sp, nsp)
        if self.aux_sched or self.teacher:
            k = self.z_period
            p = (lambda t: self._z_src[t]) if self.z_train_channel and len(self._z_src) == T else (lambda t: (t // k) * k)
            if self.label_at_use:
                p = lambda t: t
            buf = self._sched_buf
            if len(buf) == T:     # target at the plan step p(t) (aligned with sp)
                go = np.stack([buf[p(t)][0] for t in range(T)])
                valid = np.stack([buf[p(t)][1] for t in range(T)])
            else:                 # caller acted without learner.act / episode_reset: no target
                go, valid = np.zeros((T, N_CTRL), np.float32), np.zeros((T, N_CTRL), bool)
            self.replay.add_sched(go, valid)
            self._sched_buf = []
            if self._fcfs is not None:
                self._fcfs.episode_reset()
        self._plan_step, self._plan_z = 0, None   # also reset if the caller has no episode_reset hook
        self._z_hist, self._z_rx, self._z_src = [], None, []
        self.episodes += 1
        self.eps = max(self.eps_final, 1.0 - (1.0 - self.eps_final) * self.episodes / self.eps_decay)
        if self.episodes % self.target_every == 0:
            self._sync()
        if self.episodes < self.learning_starts:
            return None
        self._aux_log = []
        losses = [self._train_step() for _ in range(self.updates_per_episode)]
        out = {"td_loss" if self.imitate == "none" else "loss": float(np.mean(losses)), "epsilon": self.eps}
        if self._aux_log:
            for k in self._aux_log[0]:
                out[k] = float(np.mean([d[k] for d in self._aux_log]))
        return out

    def finish(self):
        pass

    def _train_step(self) -> float:
        if self.has_master:
            return self._train_step_maps_q()
        central = self.central
        o, s, a, m, r, no, ns, nm, d = self.replay.sample(self.batch)
        B = o.shape[0]
        agent_aux = getattr(self, "agent_aux", 0.0)     # getattr: checkpoints written before the option existed
        if central:
            sp, nsp = self.replay.sample_plan()         # s, ns in the canonical frame (--master-canon)
            h = self.q.features(sp)
            q = self.q.head[-1](h)
        elif agent_aux > 0:
            h = self.q[:-1](o.view(B * N_CTRL, -1))
            q = self.q[-1](h).view(B, N_CTRL, 2)
        else:
            q = self.q(o.view(B * N_CTRL, -1)).view(B, N_CTRL, 2)
        clip = list(self.q.parameters()) + list(self.mixer.parameters())
        if self.imitate != "none":                      # central_q only: no reward, no mixer, as maps_q's _imitation_step
            loss, log = self._copy_loss(q)
            self._aux_log.append(log)
            return self._agent_losses_and_step(loss, h, sp, agent_aux, clip)
        q_a = q.gather(-1, a.unsqueeze(-1)).squeeze(-1) * m.float()
        q_tot = self.mixer(q_a, s)
        with torch.no_grad():
            q_in = nsp if central else no.view(B * N_CTRL, -1)
            q_next_t = self.q_t(q_in).view(B, N_CTRL, 2)
            if self.double_q:
                a_star = self.q(q_in).view(B, N_CTRL, 2).argmax(-1, keepdim=True)
            else:
                a_star = q_next_t.argmax(-1, keepdim=True)
            q_next = q_next_t.gather(-1, a_star).squeeze(-1) * nm.float()
            y = r + self.gamma * (1.0 - d) * self.mixer_t(q_next, ns)
        return self._agent_losses_and_step(F.mse_loss(q_tot, y), h if central or agent_aux > 0 else None, sp if central else s, agent_aux, clip)

    def _agent_losses_and_step(self, loss, h, s, agent_aux, clip) -> float:
        """Adds the --agent-aux losses on the last hidden layer ``h`` to ``loss`` and takes one optimiser step."""
        B = s.shape[0]
        if agent_aux > 0:
            if self.aux_head is not None:
                tgt, mask = self._aux_targets(s)
                err = ((self.aux_head(h).view(B, N_CTRL, 2) - tgt) ** 2).sum(-1) * mask.float()
                loss = loss + agent_aux * err.sum() / mask.float().sum().clamp_min(1.0)
            if self.sched_head is not None:      # same loss as _sched_loss
                go, valid = self.replay.sample_sched()
                bce = F.binary_cross_entropy_with_logits(self.sched_head(h).view(B, N_CTRL), go, reduction="none") * valid.float()
                loss = loss + agent_aux * bce.sum() / valid.float().sum().clamp_min(1.0)
            clip += self._agent_heads
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(clip, self.grad_clip)
        self.opt.step()
        return float(loss.item())

    def _aux_targets(self, sp):
        """(B, N_CTRL, 2) targets and (B, N_CTRL) mask from global states sp (B, GLOBAL_DIM):
        [arrival rank / (n_present - 1), clip(gap to the previous arrival, 0, 5 s) / 5], where
        arrival time = distance to the centre / speed over every present car (controlled and
        background); cars already past the centre (moving away) arrive at 0."""
        from src.baseline.common import POS_SCALE_M
        vel_scale = float(os.environ.get("MAPS_VEL_RANGE", "20"))
        sl = sp.view(sp.shape[0], N_SLOTS, -1)[:, :, :4]
        present = sl.abs().sum(-1) > 0
        pos, vel = sl[:, :, :2] * POS_SCALE_M, sl[:, :, 2:4] * vel_scale
        dist = pos.norm(dim=-1)
        closing = -(pos * vel).sum(-1) / dist.clamp_min(1e-3)          # speed towards the centre
        t = torch.where(closing > 0.5, dist / closing.clamp_min(0.5), torch.zeros_like(dist))
        t = torch.where(present, t, torch.full_like(t, 1e6))
        tc = t[:, :N_CTRL]
        earlier = (t.unsqueeze(1) < tc.unsqueeze(2)) & present.unsqueeze(1)      # (B, N_CTRL, N_SLOTS)
        n_pres = present.sum(-1, keepdim=True).clamp_min(2).float()
        rank = earlier.sum(-1).float() / (n_pres - 1)
        prev = torch.where(earlier, t.unsqueeze(1), torch.full_like(t.unsqueeze(1), -1e6)).max(-1).values
        gap = torch.where(prev > -1e5, (tc - prev).clamp(0, 5.0), torch.full_like(tc, 5.0)) / 5.0
        return torch.stack([rank, gap], -1), present[:, :N_CTRL]

    def _per_car(self, head, z, k):
        """(B, N_CTRL, k) aux predictions: from each car's own z_i, or all cars from the shared z."""
        if self.shared_aux:
            return head(z).view(z.shape[0], N_CTRL, k)
        return head(z.view(z.shape[0], N_CTRL, self.z_dim))

    def _aux_loss(self, z, sp):
        tgt, mask = self._aux_targets(sp)
        pred = self._per_car(self.aux_head, z, 2)
        err = ((pred - tgt) ** 2).sum(-1) * mask.float()
        return err.sum() / mask.float().sum().clamp_min(1.0)

    def _sched_loss(self, z):
        """BCE(logit_i, FCFS go_i) over valid cars (active and present) of the sampled batch."""
        go, valid = self.replay.sample_sched()
        logit = self._per_car(self.sched_head, z, 1).squeeze(-1)
        bce = F.binary_cross_entropy_with_logits(logit, go, reduction="none") * valid.float()
        return bce.sum() / valid.float().sum().clamp_min(1.0)

    def _train_step_maps_q(self) -> float:
        o, s, a, m, r, no, ns, nm, d = self.replay.sample(self.batch)
        B = o.shape[0]
        sp, nsp = self.replay.sample_plan()                         # == s, ns when --z-period 1
        if self.z_control == "shuffled":   # z from other (random) transitions: no info about this one
            sp = sp[torch.randperm(B)]
            nsp = nsp[torch.randperm(B)]
        z_clean = self._z(self.master, sp, self.z_noise)            # with gradient -> Master learns from TD
        z_td = z_clean.detach() if self.episodes < self.aux_pretrain else z_clean   # --aux-pretrain-episodes
        q = self.q(self._with_z(o, self._drop(z_td))).view(B, N_CTRL, 2)
        if self.imitate != "none":
            return self._imitation_step(q, z_clean, sp)
        q_a = q.gather(-1, a.unsqueeze(-1)).squeeze(-1) * m.float()
        q_tot = self.mixer(q_a, z_td if self.mixer_z else s)
        with torch.no_grad():
            z_t = self._z(self.master_t, nsp)
            q_next_t = self.q_t(self._with_z(no, z_t)).view(B, N_CTRL, 2)
            if self.double_q:
                a_star = self.q(self._with_z(no, self._z(self.master, nsp))).view(B, N_CTRL, 2).argmax(-1, keepdim=True)
            else:
                a_star = q_next_t.argmax(-1, keepdim=True)
            q_next = q_next_t.gather(-1, a_star).squeeze(-1) * nm.float()
            y = r + self.gamma * (1.0 - d) * self.mixer_t(q_next, z_t if self.mixer_z else ns)
        td = F.mse_loss(q_tot, y)
        if self.guide > 0:
            guide, log = self._guide_loss(q)
            return self._master_losses_and_step(td + self.guide_now() * guide, z_clean, sp, {"td": float(td.item()), **log})
        return self._master_losses_and_step(td, z_clean, sp)

    def guide_now(self) -> float:
        """The weight of the copying loss at this episode."""
        f = min(1.0, self.episodes / max(1, self.guide_episodes))
        return self.guide + (self.guide_final - self.guide) * f

    def _guide_loss(self, q):
        """--guide-weight: large-margin loss on the scheduler's action, over active, present cars."""
        go, valid = self.replay.sample_sched()
        g = go.long().unsqueeze(-1)
        q_g = q.gather(-1, g).squeeze(-1)
        other = q.gather(-1, 1 - g).squeeze(-1)
        n = valid.float().sum().clamp_min(1.0)
        loss = (F.relu(other + self.guide_margin - q_g) * valid.float()).sum() / n
        with torch.no_grad():
            agree = ((q_g > other) & valid).float().sum() / n
            gap = ((q_g - other).abs() * valid.float()).sum() / n
        return loss, {"guide": float(loss.item()), "guide_w": self.guide_now(), "agree": float(agree), "q_gap": float(gap)}

    def _imitation_step(self, q, z_clean, sp) -> float:
        """--imitate sched: cross-entropy of softmax(Q_i) on the scheduler's action, over active, present cars."""
        loss, log = self._copy_loss(q)
        return self._master_losses_and_step(loss, z_clean, sp, log)

    def _copy_loss(self, q):
        go, valid = self.replay.sample_sched()
        ce = F.cross_entropy(q.reshape(-1, 2), go.long().reshape(-1), reduction="none").view(go.shape)
        n = valid.float().sum().clamp_min(1.0)
        loss = (ce * valid.float()).sum() / n
        agree = ((q.detach().argmax(-1) == go.long()) & valid).float().sum() / n
        return loss, {"imitation": float(loss.item()), "agree": float(agree)}

    def _master_losses_and_step(self, loss, z_clean, sp, log0=None) -> float:
        """Adds the losses on the message (labels, bottleneck) to ``loss`` and takes one optimiser step."""
        if log0:
            self._aux_log.append(log0)
        if self.master_aux > 0 and z_clean.requires_grad:
            w = self.master_aux
            if self.aux_warmup > 0:
                w = w * min(1.0, self.episodes / self.aux_warmup)
            aux, log = 0.0, {}
            if self.aux_order:
                l_o = self._aux_loss(z_clean, sp)
                aux, log["aux_order"] = aux + l_o, float(l_o.item())
            if self.aux_sched:
                l_s = self._sched_loss(z_clean)
                aux, log["aux_sched"] = aux + l_s, float(l_s.item())
            if self.aux_warmup > 0 or self.aux_pretrain > 0 or self.aux_sched:
                log["aux_w"] = w
                if log0:
                    log0.update(log)
                else:
                    self._aux_log.append(log)
            loss = loss + w * aux
        if self.z_ib > 0 and z_clean.requires_grad:
            loss = loss + self.z_ib * z_clean.pow(2).mean()
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self._params, self.grad_clip)
        self.opt.step()
        return float(loss.item())
