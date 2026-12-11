# Re-testing the hierarchy claims C1/C2 under the scenario-search setup (12-11)

Reviewer gap R-6 (second half) and R-1/R-2: the claims that the Master's message is *necessary* (C1) and *used causally* (C2) were last tested on SCH (P10, E1), a layout chosen post hoc, with the old broadcast-z MAPS. The current method (q_both: attention Master, per-agent z, QMIX mixer, order + scheduler aux) and layouts (SC8RW, SC10RW) have no matched-control evidence. The scenario-search rounds only compare MAPS with VDN, which differs from q_both in more than the channel.

## What a proper re-test needs

| claim | test | arms (all share q_both's flags) | data |
|---|---|---|---|
| C1: z is necessary | train-time ablations, same net and trainer | q_both; `--z-override zero` (Master + aux train, Workers get z ≡ 0); `--z-control randproj` (frozen random Master); `--z-control shuffled` (z from another episode) | confirmatory: 10 fresh seeds per layout, eval_id primary, Holm over the 3 controls |
| C2: z is used causally | eval-time interventions on trained q_both checkpoints | `eval_job --proto-plan zero` / `random`; z latency and loss (`--z-latency`, `--z-loss-p`, as in E8) | the same checkpoints as C1 (no extra training) |
| R-2: plan vs commands | direct per-car go/yield commands (E2) vs z | needs the E2 command head ported to the attention Master (not in the scenario-search code) | optional, engineering first |

All the C1/C2 flags already exist and were smoke-tested with q_both's flags on SC10RW on 12-11 (25 episodes, rc 0).

## Cost

- **Screen R11h (started 12-11):** SC10RW, seeds 0–2, 4 arms × 3 seeds = 12 jobs ≈ 2.5 h each, 3 shards of 4 jobs (one cloud session each, ~2.5 h wall). Comparator: R8 q_both, same seeds, split and budget.
- **Confirmatory, SC10RW:** 3 controls × 10 seeds = 30 jobs, 8 shards. q_both itself can be reused from C4 (seeds 50–59, same flags, train id, evals id/all/val) if the controls use the same seeds; checkpoints are needed only for C2, and C4's are on the Mac.
- **Confirmatory, SC8RW:** the same 30 jobs, reusing C5's q_both seeds 60–69.
- **C2 interventions:** a few minutes per checkpoint (eval only), run where the q_both checkpoints live. Cloud checkpoints are lost with the container, so run them in the same session that trains q_both (R11h shard 0 does this).

## Decision rule (pre-registered in SS_PLAN, R11h)

If q_both − best control ≥ +0.03 on SC10RW val, run the confirmatory rounds above. If not, the paper reports that on SC10RW the gain does not require an episode-specific message.
