# Audit: why does maps_q `--z-override zero` (C_zero_z, 0.696) trail vdn (0.748) on P9 SCH-egof?

Repo: /Users/gil/PycharmProjects/RL-mq (branch maps-q, HEAD 77fc4cd). Read-only audit; no repo file modified.
Supporting script (scratchpad only): `/private/tmp/claude-501/-Users-gil-PycharmProjects-RL/2027350d-6d00-4478-bd1f-86c5f7b645af/scratchpad/equiv_check.py`.

## TL;DR

* **After initialisation the two training paths are mathematically and numerically identical.** I verified this
  directly: I built both learners from the P9 args, copied the vdn weights into the real-input columns of the maps_q
  net, filled both replays with the same data, and ran 300 TD steps (with 3 target syncs) under the same np RNG.
  Result: **max |loss diff| = 0.0, max param diff on the real columns = 0.0, z-columns never change, Master grads
  stay `None`, Master params never move.** Acting (`act` / `greedy_act`) and eval are also identical given the same
  weights (see table).
* **The only real difference is the agent-Q initialisation**: first layer is `Linear(8,128)` instead of
  `Linear(4,128)` (4 zero z-columns). That (a) gives different random draws for every layer (the torch RNG stream
  is consumed in a different shape), and (b) shrinks layer-1 weight *and* bias init by 1/sqrt(2)
  (measured std 0.208 vs 0.292; bias bound 0.354 vs 0.5).
* **Statistically, the gap is not established.** Welch t = 1.86, p = 0.081; permutation p = 0.092; Mann-Whitney
  p = 0.086. It lives entirely in seeds 5-9: seeds 0-4 vdn 0.707 vs zero-z **0.715**; seeds 5-9 vdn 0.789 vs
  zero-z 0.678. Training curves are indistinguishable (last-500-episode train arrival 78.1 % vs 78.3 %, collision
  0.270 vs 0.272; 600-episode blocks: 66.7/75.2/76.8/77.5/78.3/78.0 vs 67.0/74.9/75.4/76.5/77.5/78.5).
* Per-seed eval is only 54 deterministic episodes (18 val configs x 3 hidden values), so the binomial SE of one
  seed's SR is ~0.059, i.e. the whole observed seed SD (0.052 vdn, 0.072 zero-z) is about eval noise + the
  final-checkpoint lottery. Detecting a true 0.05 gap at 80 % power would need ~20-25 seeds per arm.

Most likely explanation: noise (init draw + scenario-stream divergence + 54-episode eval of a single final
checkpoint). Second, weaker candidate: the 0.71x layer-1 init scale. Nothing in the optimiser, loss, replay,
exploration or eval path differs.

## Resolved configs (seed_0)

`results/P9/L/SCH/vdn/seed_0/config.json` vs `results/P9/S/SCH/C_zero_z/seed_0/config.json` (args diff, all keys):

| arg | vdn | C_zero_z | M2_plain |
|---|---|---|---|
| method | vdn | maps_q | maps_q |
| master_canon | False | True | True |
| master_lr | None | 0.0001 | 0.0001 |
| z_noise | 0.0 | 0.1 | 0.1 |
| z_override | none | zero | none |

Everything else identical (lr 0.001, hidden 128,128, eps_decay 450, eps_final 0.05, q_batch 128, updates 2,
learning_starts 20, target 50, buffer 100k, grad clip 10, double-Q on, reward_scale 0.01, gamma 0.99, mixer vdn,
embedding_size 4, own_obs egof, episodes 3600, same train manifest `tune_train.csv`).
param_counts: vdn agent_q 17410; zero-z agent_q 17922 (+512 = 128 x 4 z-columns), master 20356 (never trained).
git: seeds 0-4 vdn @549f8b6-dirty, zero-z @aeb9bba-dirty; seeds 5-9 both @55d0304. `git diff 549f8b6 aeb9bba` and
`aeb9bba..HEAD` touch no file under src/ or highwayenv/ (only docs and scripts/nightly), so no code-version confound.
Eval: same manifest (eval_val.csv, 54 episodes, env_seed 88800740..), eval sha = train sha, proto_plan na/zero.

Per-seed eval_val SR:
- vdn      [0.704 0.648 0.704 0.741 0.741 | 0.759 0.796 0.796 0.778 0.815]  mean 0.748
- C_zero_z [0.815 0.796 0.704 0.630 0.630 | 0.685 0.630 0.630 0.759 0.685]  mean 0.696
- M2_plain [0.796 0.722 0.778 0.852 0.759 | 0.741 0.741 0.741 0.778 0.759]  mean 0.767

## 1-2. Difference table (vdn path vs maps_q + z_override=zero)

All refs are `src/baseline/qmix.py` unless noted.

| # | Item | vdn | maps_q zero-z | Differs? | Could cost ~5 pts? |
|---|---|---|---|---|---|
| 1 | Q-net input dim | `mlp(d+0, hid, 2)`, d=4 (:209, :240-241) | `mlp(4+4, hid, 2)`: 4 zero columns appended by `_with_z` (:297-304) | **Yes** | Not by itself in forward/backward: zero inputs contribute exactly 0 (verified bitwise). Matters only through init (row 3). |
| 2 | Width/arch | 128-128 ReLU, `common.py:379-385` | same + unused Master 128-128 (:245-252) | Master exists but never runs | No. `_z` returns before calling master (:288-289). |
| 3 | Q-net init | `nn.Linear(4,128)` default kaiming-uniform: W,b ~ U(+-1/sqrt(4)=0.5) | `nn.Linear(8,128)`: W,b ~ U(+-1/sqrt(8)=0.354) on the real columns; all later layers drawn from a shifted torch RNG stream | **Yes** | **Only plausible mechanistic candidate.** Layer-1 pre-activations ~0.71x at init; under Adam (scale-free step) that is ~1.4x larger relative step in layer 1 early on, and fewer/fewer-strong ReLU breakpoints from the bias. Effect expected small; training curves show none. Plus a different init draw per seed = a different "seed". |
| 4 | torch RNG consumption at build | q, q_t | q, q_t, master, master_t (:251) | Yes | No: after build, torch RNG is used only by z-noise (:294), z-dropout (:310), randperm (:444), Gumbel (:87); none reached under zero-z. |
| 5 | Optimiser / param groups | `Adam(q+mixer, lr)` (:270) | `Adam([{q+mixer, lr}, {master, lr=1e-4}])` (:259-267) | Structure only | No. Q group lr = 0.001 in both (verified `param_groups`); no weight decay in either; master grads stay `None` (`zero_grad` sets to None) so Adam skips the master group. z-column weights get exactly-zero grads -> Adam m=v=0 -> update 0 (verified: unchanged after 300 steps). |
| 6 | Grad clipping | `clip_grad_norm_(q+mixer, 10)` (:435) | `clip_grad_norm_(self._params = q+mixer+master, 10)` (:464, :268-271) | Param list only | No. Master grads are `None` (ignored), z-col grads are 0 -> identical total norm. |
| 7 | Double-Q target | online argmax on `no`, eval with `q_t` (:425-431) | same, with zeros appended (:451-458) | No | No (bitwise identical). |
| 8 | Target sync | `_sync` every 50 episodes (:277-281, :406-407) | also copies master_t (never used: `_z` returns zeros) | No | No. |
| 9 | Updates/episode, learning_starts | 2, 20 (:194-196, :408-410) | same | No | No. |
| 10 | Replay sampling | `sample` draws `np.random.randint` (:180-185) | same; `add_plan`/`sample_plan` (:166-178, :393-402, :442) reuse `self._idx`, consume no RNG; master_canon transform (:395-397) is deterministic | No | No. Plan states are only fed to `_z`, which ignores them. |
| 11 | eps schedule | linear 1.0 -> 0.05 over 450 (:405) | same | No | No. |
| 12 | Exploration noise | none | `act` passes `z_noise=0.1` (:353) but `_z` returns zeros **before** the noise line (:288-289 vs :293-294); same in the TD forward (:446) | No | No. z is exactly 0 when acting and training. |
| 13 | z-dropout / warmup / z_ib | n/a | z_dropout 0 -> `_drop` returns z (:308-309); `z_ib` 0 (:460) | No | No. |
| 14 | Mixer | VDNMixer (:60-62, :243) | `--mixer vdn` -> VDNMixer (:204-208) | No | No. |
| 15 | Reward scaling / termination | 0.01, terminal on done only (:389-392) | same | No | No. |
| 16 | Extra losses | none | z_ib=0 | No | No. |
| 17 | master_canon | n/a | `canon_k`/`canon_gs` called (:339-340, :327-328, :395-397); `common.py:279-293` pure numpy, no RNG | Compute only | No (only feeds the ignored Master input). |
| 18 | Python `random` / `np.random` | `act` uses `random.random`/`randint` (:354); env scenario + hidden value use global `random` (`highwayenv/intersection_class.py:296, :433`) | identical call pattern | No (same code) | Indirectly: because env scenario/hidden draws share the `random` stream with eps-exploration and episode length depends on the policy, any one differing action (from the different init) desynchronises the whole training curriculum. Same seed number across arms therefore gives unrelated runs; per-seed pairing across arms is meaningless. |
| 19 | Seeding order | `seed_everything` then `build_learner` (`train_baseline.py:154-157`) | same | No | No. |
| 20 | Eval | `load_policy` -> `eval_mode` -> `greedy_act` (`common.py:422-430`, qmix :357-365); `eval_job.py:255` `torch.manual_seed(0)`, per-episode seeding :279-282 | same, z_override=zero kept (`eval_job.py:244-249`) | No | No. `greedy_act` -> `_qvals(noise=0, train=False)`; z zeros. |
| 21 | METHOD_DEFAULTS | `{"lr":5e-4,"hidden":"128,128"}` (`train_baseline.py:40`) | identical entry (`:43`); lr overridden to 0.001 by CLI in both | No | No. `master_lr` back-fill at `:158-159` only writes config. |
| 22 | Float numerics | 4-term dot products | 8-term with 4 exact zeros | No (bitwise equal in test) | No. |

## Verification run (read-only, scratchpad)

`equiv_check.py` output:
```
first layer torch.Size([128, 4]) torch.Size([128, 8])
init std real cols vdn 0.2921  zz 0.2079  (ratio 0.712; 1/sqrt2=0.707)
bias absmax vdn 0.499 zz 0.352
opt groups vdn [(6, 0.001, 0)] zz [(6, 0.001, 0), (6, 0.0001, 0)]
max |loss diff| over 300 steps 0.0
max param diff on real cols 0.0
extra cols changed? 0.0
master grads None? True
master params moved? False
```

## 3. Ablations (one night, ~5 seeds/arm)

All new flags default to current behaviour (bit-identical for P10). None needs to change any existing code path when off.

### New flags

1. **`--q-init-unpadded`** (maps_q only; default off). Hook: `QMixLearner.__init__`, qmix.py:236-241. When on:
   `st = torch.get_rng_state()` before `self.q = mlp(d + z_dim, ...)`; after building q/q_t,
   `torch.set_rng_state(st); ref = mlp(d, hid, 2)`; copy `ref` into `self.q` (layer 0: `weight[:, :d] = ref[0].weight`,
   `weight[:, d:] = 0`, bias = ref bias; later layers copied 1:1). `_sync()` at :258 then copies into q_t.
   Effect: zero-z maps_q starts from exactly the vdn init of the same seed. Because torch RNG is unused after build under
   zero-z, and python/np RNG are untouched, the run should be **seed-for-seed identical to vdn** (modulo env
   determinism). (With z non-zero it is a "zero-init z-columns" variant, a meaningful option for M2 later.)
2. **`--q-in-pad K`** (non-master methods; default 0 = no change). Hook: qmix.py:240-241: if K>0, wrap
   `mlp(d+K, hid, 2)` in a tiny `ZeroPadQ` module whose `forward(x)` = `net(cat([x, zeros(B, K)], -1))`
   (state_dict keys change only when K>0). Effect: "vdn with 4 zero columns appended" - same init as zero-z
   (torch RNG order q -> q_t is the same; master is built after q). Expected **seed-for-seed identical to C_zero_z**.
3. **`--q-l1-init-scale s`** (all Q methods; default 1.0 = skip). Hook: just before `self._sync()` at qmix.py:258,
   `if s != 1.0: with no_grad: q[0].weight *= s; q[0].bias *= s` (for ResidualAgentQ apply to `base[0]`/`delta[0]`).
   Effect: isolates the init *scale* from the init *draw*.

### Night plan (seeds 5-9 is where the gap sits)

| arm | flags | seeds | expectation if "only init" |
|---|---|---|---|
| E1 zero-z, vdn init | C_zero_z flags + `--q-init-unpadded` | 5-9 | per-seed SR == vdn seeds 5-9 (0.759/0.796/0.796/0.778/0.815) |
| E2 vdn, padded | vdn flags + `--q-in-pad 4` | 5-9 | per-seed SR == C_zero_z seeds 5-9 (0.685/0.630/0.630/0.759/0.685) |
| E3 vdn, scale only | vdn flags + `--q-l1-init-scale 0.7071` | 10-14 | tests scale; compare with E4 |
| E4 vdn fresh | vdn flags | 10-14 | fresh-seed replication |
| E5 zero-z fresh | C_zero_z flags | 10-14 | fresh-seed replication |

Cheap pre-check (minutes): run E1 for seed 5 with `--episodes 200` next to vdn seed 5 `--episodes 200` and diff
`episode_metrics.csv`; identical rows prove the whole pipeline (env determinism included) is equivalent, after which
E1/E2 at full length are pure confirmation and could be dropped in favour of more fresh seeds.

Interpretation:
- E1 == vdn and E2 == C_zero_z per seed -> the 0.05 gap is entirely the init draw for those seeds; code paths equivalent.
- E3/E4/E5 (5 seeds each) can only rule out a large (>~0.1) scale effect; seed SD ~0.06 with 54-episode eval means a
  0.05 effect needs ~20-25 seeds/arm. If the question matters, extend E3-E5 or pool with existing seeds 0-9 (vdn vs
  zero-z then has 15 seeds/arm). Note: per memory, default is 5 seeds/arm, more only if significance needs it; here it does.
- No training needed for one more noise reduction: the val set is small (18 configs). Train-time arrival (last 500
  episodes, ~1500 agent-episodes per seed) is a far lower-noise proxy and already shows no gap.
