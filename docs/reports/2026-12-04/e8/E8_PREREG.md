# E8 pre-registration: robustness of P10 checkpoints to z latency, z loss and observation noise (SCH-egof)

Written 2026-12-04 ~02:30, **before any E8 job of the sweep** (only the smoke tests in §6 had run). Responds to reviewer R-17 (R1, R3): latency, packet loss, sensing noise, stale z. Eval-only: nothing is trained. Branch `maps-q`.

**Scenario label.** SCH was selected post hoc after P9. Every E8 result inherits that label.

## 1. Material

P10 final checkpoints (`results/P10/<arm>/seed_<s>/model.pt`), evaluated exactly like P10's `eval_id_trained` / `eval_all_trained` (same manifests `eval_manifests/SCH/eval_{id,all}.csv`, same episodes: 54 / 216 per seed = cells × 3 hidden-h values, same env seeds, greedy policy). Env: `OMP_NUM_THREADS=1`, `P7_VARIANT=egof`, `layout_env_vars('SCH')` (`MAPS_N_CTRL=3`, `MAPS_N_SLOTS=5`).

| arm | seeds | role | perturbations that apply |
|---|---|---|---|
| M2_plain (MAPS-Q, learned Master z) | 100–119 | subject | z latency, z loss, obs noise (all / Workers only / Master only) |
| C_zero_z (same architecture, z ≡ 0) | 100–119 | "no z" reference (Q1) | obs noise only (no z to delay or lose) |
| vdn (no channel) | 100–109 | reference | obs noise only |
| tarmac (learned inter-agent messages) | 100–109 | reference | obs noise only. **Message latency / loss is not supported**: `eval_job.py` rejects `--z-latency` / `--z-loss-p` for all baseline-harness methods and there is no message-delay hook in `src/baseline/comm.py`; E8 may not edit `src/`. TarMAC is therefore a noise-only reference. |

## 2. Perturbations (one at a time; everything else clean)

Runner: `scripts/analysis/e8_eval_job.py` = `scripts/eval_job.py` (baseline harness) plus in-process patches of the loaded learner (no `src/` edits). Reason: `eval_job.py` implements z latency / loss only for the old MAPS (Driver) path; for `maps_q` runs it exits. The patches replicate the Driver-path rules of `src/training/episode_utils.py`.

- **z latency K ∈ {0, 1, 2, 4} steps** (M2_plain). Workers act on z from K steps ago; for t < K they receive z_0 (oldest available), as in `z_history[max(0, t−K)]`.
- **z loss p ∈ {0, 0.1, 0.3, 0.5}** (M2_plain). iid per step; **a lost z becomes the last received z (stale z, held), not zero**; step 0 is never lost (Driver-path rule). Loss draws come from a private RNG seeded by the episode's env_seed, so the env's random stream is unchanged and all seeds see the same loss pattern per episode.
- **Observation noise**, Gaussian, in physical units of the existing `--obs-noise-pos` (m) / `--obs-noise-vel` (m/s) flags, converted to normalised units with the obs ranges x, y ∈ [−100, 100] m, vx, vy ∈ [−20, 20] m/s, then clipped to [−1, 1]; arrived / padded rows stay zero. Levels (position σ, speed σ): **L0 = (0, 0), L1 = (1 m, 0.5 m/s), L2 = (3 m, 1.5 m/s)**. Context: one car length is 5 m; approach speeds are a few m/s up to ~10 m/s. Targets:
  - `all` = the existing flag as is: independent noise on the Master's slot input and on the Workers' inputs. All four arms. For vdn / tarmac / C_zero_z this *is* Worker-observation noise (no Master input that matters).
  - `workers` = the same draws, but the Master reads the clean global state (pure Worker-observation noise). M2_plain only.
  - `master` = Master-input noise only; Workers see clean observations. No existing flag exists for this; implemented in the runner. M2_plain only.
- **Clean (level 0)** is re-run through the E8 runner for every arm and seed and must reproduce P10's `episodes.csv` (all columns except timing / eval git sha). Smoke test: M2_plain seed 100 eval_id reproduces P10 exactly (54/54 rows identical).

## 3. Job count and time budget

Per split: M2_plain 20 seeds × (1 clean + 3 latency + 3 loss + 2 × 3 noise targets) = 260; C_zero_z 20 × 3 (clean, L1, L2) = 60; vdn 10 × 3 = 30; tarmac 10 × 3 = 30. **380 jobs per split, 760 total.** Measured (smoke, 2 concurrent, machine shared with E4): eval_id job 12 s, eval_all ≈ 4× → ≈ 50 s. Estimate with 2 processes: eval_id ≈ 40 min, eval_all ≈ 2.7 h; total ≈ 3.3 h, finishing ≈ 06:15, before the 08:30 limit. **No cut of eval_all is needed.**

Order: (1) clean + Q1 conditions (M2_plain loss 0.3 and latency 2; C_zero_z clean) on both splits; (2) the rest of eval_id; (3) the rest of eval_all. Stop rule: no new job is launched after 07:45; anything not finished is reported as missing (Q1 is run first so it cannot be the part that is cut).

## 4. Questions and analysis

Unit = training seed. SR per seed = mean success over that seed's episodes in the split. B = 10 000 bootstrap draws, fixed RNG seed 0.

**Q1 (confirmatory). Graceful degradation: is a degraded z still no worse than no z?**
Two conditions per split: M2_plain at **z loss 0.3** and at **z latency 2**. Contrast Δ = SR(M2_plain, perturbed) − SR(C_zero_z, clean). Seed-level bootstrap: resample the 20 M2_plain seeds and the 20 C_zero_z seeds independently (different training runs), Δ* = mean − mean. **One-sided, direction Δ > 0** (H0: Δ ≤ 0): p = fraction of centred bootstrap Δ* ≥ observed Δ (the one-sided version of `compare.py`'s rule), floored at 1/B. Holm over the 2 conditions **within each split**. Splits: eval_id primary, eval_all reported with the same rule (its own Holm family). Report Δ, two-sided 95 % percentile CI, one-sided p, Holm p, confirmed = Holm p < 0.05.
Sensitivity (not in the family): the same contrast with `compare.py`'s hierarchical bootstrap (seeds per arm, scenarios shared), one-sided.
Context (descriptive): the paired drop SR(M2_plain clean) − SR(M2_plain perturbed) per seed, with bootstrap CI.

Note on power: P10's clean H1 (M2_plain − C_zero_z) was +0.029 [−0.039, +0.097] on eval_id and +0.061 [+0.020, +0.104] on eval_all. Even an undamaged z is unlikely to pass Q1 on eval_id; Q1 on eval_id can only be confirmed if the perturbations cost almost nothing and the clean gain is real.

**Q2 (descriptive). Slope of SR vs each perturbation, per arm.** For each arm × family (latency, loss, noise-all, noise-workers, noise-master), OLS slope of seed-level SR on the perturbation level (latency in steps; loss as p; noise as level index 0/1/2, also reported per level), with a seed-bootstrap 95 % CI; plus the SR curve with seed CIs. No tests, no claims beyond description. Also descriptive: collision rate per condition, mean fraction of steps with a lost z.

## 5. Interpretation sentences (fixed now)

Per split, Q1 for each condition (loss 0.3, latency 2):

1. **Confirmed (Δ > 0, Holm p < 0.05):** "Under 30 % z loss (resp. 2-step latency) the MAPS-Q Workers still do better than the same architecture trained without z: the channel degrades gracefully at this level."
2. **Not confirmed, 95 % CI contains 0:** "At this perturbation level a degraded z performs indistinguishably from no z. We cannot claim graceful degradation in the strong sense (better than no z); we also find no evidence that the degraded z is harmful." (Given P10's eval_id H1 CI, this is the expected eval_id outcome even with no degradation; the paired drop then says whether the perturbation itself cost anything.)
3. **CI entirely below 0 (Δ < 0):** "**A degraded z is worse than no z.** Because the Workers rely on the episode-specific z (E1: shuffled z costs 0.11–0.15 SR, zero z 0.19), a stale or late z misleads them more than having been trained without a channel. A deployment would need a fallback (e.g. drop to a no-z policy, or train with loss / latency) and the paper must state this limitation." This outcome is possible: E1 showed that a wrong-but-plausible z hurts.

Additional fixed readings:
- Since M2_plain's z is mostly an episode-level code (E1 S2: across-episode variance ≈ 4× within-episode), a **small** effect of latency and held-z loss would be read as "z changes slowly, so a stale z is close to the current one", not as evidence that z is unimportant (E1 already settled that it is used).
- Q2 noise: if M2_plain loses SR with `master` noise but not with `workers` noise, the channel (not the Workers' own sensing) is the noise-sensitive part; the reverse means the Master's input is robust and the Workers are the weak point. Comparisons of noise slopes between arms are descriptive only.

## 6. Smoke tests run before this document (M2_plain seed 100, eval_id)

Clean replay identical to P10 (54/54 rows, all columns except timing / eval sha). z loss 0.3 ran (2.5 lost steps per episode on 8.6 steps, i.e. ≈ 0.29), latency 2, noise `all` / `workers` / `master` at L2, tarmac L2 and C_zero_z L1 all ran. Their outputs are discarded (scratch dir) and are not part of E8 results.
