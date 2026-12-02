"""Read-only equivalence check: vdn vs maps_q(z_override=zero) learner, same weights on the real
input columns, same replay contents, same np RNG -> are TD updates identical?"""
import sys, numpy as np, torch, random
sys.path.insert(0, "/Users/gil/PycharmProjects/RL-mq")
from src.baseline.qmix import QMixLearner
from src.baseline import common as C

base = dict(lr=0.001, eps_decay_episodes=450, own_obs="egof", hidden="128,128", q_batch=128,
            updates_per_episode=2, learning_starts=20, target_update_episodes=50, q_grad_clip=10.0,
            gamma=0.99, reward_scale=0.01, buffer_transitions=100000, episodes=3600)
mq = dict(base, mixer="vdn", z_noise=0.1, master_lr=1e-4, z_override="zero", master_canon=True, embedding_size=4)

torch.manual_seed(0); V = QMixLearner("vdn", base)
torch.manual_seed(0); Z = QMixLearner("maps_q", mq)
print("first layer", V.q[0].weight.shape, Z.q[0].weight.shape)
print("init std real cols vdn %.4f  zz %.4f  (ratio %.3f; 1/sqrt2=0.707)" % (
    V.q[0].weight.std(), Z.q[0].weight[:, :4].std(), Z.q[0].weight[:, :4].std() / V.q[0].weight.std()))
print("bias absmax vdn %.3f zz %.3f" % (V.q[0].bias.abs().max(), Z.q[0].bias.abs().max()))
print("opt groups vdn", [(len(g['params']), g['lr'], g['weight_decay']) for g in V.opt.param_groups],
      "zz", [(len(g['params']), g['lr'], g['weight_decay']) for g in Z.opt.param_groups])

# copy vdn weights into the real columns of the maps_q net; extra columns keep their random values
with torch.no_grad():
    for lv, lz in zip(V.q, Z.q):
        if isinstance(lv, torch.nn.Linear):
            if lz.weight.shape[1] != lv.weight.shape[1]:
                lz.weight[:, :lv.weight.shape[1]].copy_(lv.weight)
            else:
                lz.weight.copy_(lv.weight)
            lz.bias.copy_(lv.bias)
V._sync(); Z._sync()
extra0 = Z.q[0].weight[:, 4:].clone()

# identical synthetic replay
rng = np.random.default_rng(1)
n = 5000
for L in (V, Z):
    r = np.random.default_rng(1)
    o = r.normal(size=(n, C.N_CTRL, 4)).astype(np.float32); s = r.normal(size=(n, C.GLOBAL_DIM)).astype(np.float32)
    a = r.integers(0, 2, size=(n, C.N_CTRL)); m = r.random((n, C.N_CTRL)) > .1
    rew = r.normal(size=n).astype(np.float32); no = r.normal(size=(n, C.N_CTRL, 4)).astype(np.float32)
    ns = r.normal(size=(n, C.GLOBAL_DIM)).astype(np.float32); nm = r.random((n, C.N_CTRL)) > .1
    d = (r.random(n) > .95).astype(np.float32)
    L.replay.add(o, s, a, m, rew, no, ns, nm, d)
Z.replay.add_plan(Z.replay.s[:n].copy(), Z.replay.ns[:n].copy())

lv, lz = [], []
for step in range(300):
    np.random.seed(step); torch.manual_seed(step); lv.append(V._train_step())
    np.random.seed(step); torch.manual_seed(step); lz.append(Z._train_step())
    if step % 100 == 99:
        V._sync(); Z._sync()
diffs = []
for a_, b_ in zip(V.q, Z.q):
    if isinstance(a_, torch.nn.Linear):
        bw = b_.weight[:, :a_.weight.shape[1]]
        diffs.append(float((a_.weight - bw).abs().max())); diffs.append(float((a_.bias - b_.bias).abs().max()))
print("max |loss diff| over 300 steps", max(abs(x - y) for x, y in zip(lv, lz)))
print("max param diff on real cols", max(diffs))
print("extra cols changed?", float((Z.q[0].weight[:, 4:] - extra0).abs().max()))
print("master grads None?", all(p.grad is None for p in Z.master.parameters()))
print("master params moved?", any(float((p - q).abs().max()) > 0 for p, q in
                                    zip(Z.master.parameters(), Z.master_t.parameters())))
