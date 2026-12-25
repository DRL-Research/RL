# Observation / reward / capacity spec for MAPS and the baselines

Everything below is the S layout: 1 intersection, 3 controlled + 2 constant-speed
background vehicles, 72 configs (`src/experiment/scenario_registry.py`), 50 steps at
1 Hz, one binary action per controlled vehicle (`highwayenv/custom_action.py`:
`0 = SLOWER` (yield), `1 = FASTER` (go), sent as a tuple through
`CustomMultiAgentAction`). Training budget = 1800 env episodes for every method;
seeds, scenario pool / `--train-manifest`, and eval manifests are shared.

## Building blocks

| name | dim | content | frame |
|---|---|---|---|
| own state `o_i` | 4 | `[x, y, vx, vy]` of controlled vehicle i, scaled like highway-env Kinematics (`x,y ∈ [-100,100] m → [-1,1]`, `vx,vy ∈ [-20,20] m/s → [-1,1]`, clipped); zeros once arrived (`_vehicle_kinematics`) | absolute, world (intersection centre = origin) |
| global state `s` | 25 | 5 slots × `[x, y, vx, vy, id=0]`: slots 0-2 = controlled vehicles in fixed index order, slots 3-4 = background vehicles by distance to the origin (zeros if hidden / absent); `_single_master_views` (the MAPS Master input) | absolute, world |
| `onehot(i)` | 3 | vehicle index | – |

All baseline observations are built from the simulator with the MAPS helpers
(`src/baseline/common.py::BaselineEnv.views` → `episode_utils._single_master_views`);
the episode loop mirrors `_run_episode_single` (same reset, step call, crash and
arrival bookkeeping, `TeamReward`).

## Per method

| method | actor / executed policy input (dim) | background visible to the acting policy | critic / mixer input at train time | global state needed at execution | learning signal | params (execution / total) |
|---|---|---|---|---|---|---|
| **MAPS** (`train_single_master.py`) | Worker: `[o_i, z_t]` (8); Master: `s` (25) → `z_t ∈ R^4` | only through z (Master sees `s`) | Worker critic `[o_i, z_t]`; Master critic `s` | yes, via the Master's 4-D broadcast | team reward, `--master-reward return_min --worker-reward team` (MAPS*) | Worker 68,610 actor / 136,963; Master 423,177 stored |
| **idm** (`src/baseline/idm.py`) | `s` (25) | yes | – (rule, no training) | yes (full `s`) | – | 0 |
| **central_ppo** | `s` (25) → 3 Bernoulli logits | yes | `V(s)` | yes (centralised controller) | team reward `return_min` | 73,219 / 145,924 |
| **mappo** | `o_i` (4), shared over vehicles | **no** | `V(s, onehot(i))` (28) | no | team reward `return_min` per vehicle-transition | 67,329 / 140,802 |
| **ippo** | `o_i` (4), shared | **no** | `V(o_i)` (4) | no | team reward `return_min` per vehicle-transition | 67,329 / 134,658 |
| **uncompressed** | `[o_i, s]` (29), shared | yes | `V(o_i, s)` (29) | yes (full 25-D, instead of MAPS' 4-D z) | team reward `return_min` per vehicle-transition | 73,729 / 147,458 |
| **qmix** | `o_i` (4), shared Q-net → `Q_i(o_i, ·)` | **no** | monotonic hyper-network mixer on `s` (25) | no | team reward `return_min`, TD on `Q_tot` | 17,410 / 30,755 |
| **vdn** | `o_i` (4), shared Q-net | **no** | `Q_tot = Σ_i Q_i` (no state) | no | team reward `return_min`, TD on `Q_tot` | 17,410 / 17,410 |
| **qmix_full / vdn_full** | `[o_i, s]` (29), shared Q-net | yes | as qmix / vdn | yes (full 25-D) | as qmix / vdn | 20,610 / 20,610 (vdn_full), 33,955 (qmix_full) |
| **maps_q** | Q-net `[o_i, z_t]` (4+d); Master `M(s) = tanh(MLP_128,128(s))` → `z_t ∈ R^d` (d = `--embedding-size` 4) | only through z | `--mixer vdn` (default) or `qmix` on `s` | yes, via the Master's d-D broadcast | team reward `return_min`, TD on `Q_tot`; Master trained end-to-end by the TD loss (differentiable z); `--z-override zero/random` = no-channel / random-channel controls | 38,278 (Q 17,922 + Master 20,356) / +13,345 with qmix mixer |
| **hammer** (`src/baseline/hammer.py`) | shared actor `[o_i, u_i]` (4+d, d = `--msg-dim`); central agent `C(s, a_{t-1})` → one `u_i ∈ R^d` per car | only through u | `V(o_i, u_i)` | yes, via the central agent's messages | team reward `return_min` per vehicle-transition; the PPO losses reach the central agent through `u_i` | see `param_counts` in the run's config.json |
| **central_q** | none per car: one attention network on `s` (rotated with `--master-canon`) → `Q_i(s, ·)` of every car | yes | `--mixer vdn` (default) or `qmix` on `s` | no (nothing is sent; the centre picks every action) | as maps_q; optional labels with `--agent-aux` / `--aux-target` | 93,698 with 10 cars, `--central-width 64 --hidden 128,128` / +mixer |
| **copa** | `[o_i, previous action, z_i]`, GRU over the T steps of a window; coach = attention on `s` → Gaussian `z_i` every T steps | only through z | attention QMIX on the coach's hidden layer | yes, `z_i` every T steps | as maps_q + variational term; no labels; see src/baseline/copa.py | 384,018 with `--copa-hidden 128 --embedding-size 8` / +mixer, posterior |

Options that change a row: `--agent-id` appends `onehot(i)` to actor inputs (+3);
`--hide-background` zeroes slots 3-4 of `s` (= MAPS `--master-hides-background`);
`--agent-reward own` gives agent-level PPO the vehicle's own env reward instead of
the team signal; `--team-reward {step_min,mean,return_min,softmin,cvar}` picks the
aggregation (`src/training/team_reward.py`).

## Reward and episode semantics (all learned methods)

* Per-vehicle env reward per step: `+50` arrived, `-300` crashed, `+5` if speed > 12 m/s else `-5`
  (`--collision-reward/--arrived-reward/--high-speed-reward/--starvation-reward`, same defaults as MAPS).
* Team reward = `TeamReward("return_min")`: `r_t = m_t − m_{t−1}`, `m_t = min_i G_i(t)`, so
  `Σ_t r_t = min_i G_i` (MAPS* objective). Multiplied by `--reward-scale` (default 0.01, a
  positive constant: same optimal policies, better-conditioned value targets).
* Termination (crash of any controlled vehicle, or all arrived) is not bootstrapped; the
  50-step time limit is bootstrapped.
* Agent-level PPO (mappo / ippo / uncompressed) uses the MAPS Worker transition
  semantics: vehicle i contributes transitions only while active; its trajectory ends
  (terminal) when it arrives. central_ppo: one trajectory per episode, the joint
  log-prob/entropy sums the heads of still-active vehicles. QMIX/VDN: arrived vehicles'
  Q is masked to 0 in the mixer.

## Hyper-parameters (defaults; tuning grids in `configs/tuning/<method>.yaml`)

| | PPO family | QMIX / VDN |
|---|---|---|
| lr | 3e-4 (Adam, separate actor / critic optimisers) | 5e-4 (Adam) |
| γ / λ | 0.99 / 0.95 | 0.99 / – |
| batch | 3 episodes per update (MAPS `--episodes-per-update 3`), 5 epochs, minibatch 128, clip 0.2, grad-norm 0.5 | 2 TD steps per episode, 128 transitions, learning starts after 20 episodes |
| exploration | entropy 0.05 (MAPS*), sampled actions | ε-greedy 1.0 → 0.05 linear over 900 episodes |
| nets | MLP 256-256 ReLU (MAPS Worker `wide`) | agent MLP 128-128; mixer embed 32, hyper 64; target net hard update every 50 episodes; double-Q |

Evaluation (`scripts/eval_job.py`) is greedy for every method (argmax / logit > 0 /
argmax Q), on the same frozen manifests with paired env seeds, and writes the same
`episodes.csv` / `eval.csv` / `DONE`.

## Not ported

COMA, VN-MADDPG and MA-GA-DDPG from the AAAI submission branch were not re-implemented
under the common protocol (time); they are not part of the resubmission baseline table.

## Running

```
python scripts/run_job.py --out results/BL/<method>/seed_<s> --seed <s> --episodes 1800 --eval all,id -- --method <method>
```

Scheduler queue entry (`scripts/nightly/scheduler.py`):

```yaml
  - id: mappo
    exp: BL
    priority: 20
    seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    args: "--method mappo"          # idm | central_ppo | mappo | ippo | uncompressed | qmix | vdn
```
