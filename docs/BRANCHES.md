# Branch layout (updated 2026-12-12)

All resubmission work now lives on GitHub and is meant to be run from the
Claude Code cloud environment **"RL"**. Nothing important is kept only on a laptop.

## Active branches

| branch | role |
|---|---|
| `scenario-search` | **Main working branch for the resubmission.** Contains every earlier resubmission line (`resubmission`, `night-2026-11-27`, `stab-baselines`, `maps-q`, `e6-intention`, `ss-sched-aux`), including C4 through look 4. Start new work from here. |
| `main` | Default branch; README and the original codebase as of May 2026. Not used for resubmission work. |

New experiment lines: branch off `scenario-search` as `<topic>` (short, lowercase,
hyphens), merge back when the result is written up, then archive the branch.

## Archived branches

Archived branches are kept as annotated tags `archive/<old-branch-name>`. The remote
branches are kept too (do not delete them); the tags mark them as archived. Restore one with
`git switch -c <name> archive/<name>`.

| tag | what it was |
|---|---|
| `archive/resubmission` | Protocol-v1 eval pipeline, splits, reward modes, nightly runner (11-27) |
| `archive/night-2026-11-27` | Night 1 reports and result metadata |
| `archive/stab-baselines` | Night 2 P3 reports (MAPS-v2 on SC) |
| `archive/ss-sched-aux` | Scheduler aux target (R8), R9 and C4 looks 1–4 (12-11); remote branch kept |
| `archive/maps-q` | MAPS-Q line; its last 14 commits were knowledge-note updates (R6–R9, C4 plan) |
| `archive/e6-intention` | E6 gate read-out (SCI/SCIS fail) |
| `archive/aaai_submission` | Code as organised for the AAAI submission (07-31) |
| `archive/idm` | Code in the state of submission, IDM variant (07-31) |
| `archive/hdmaps`, `archive/hdmaps-reproducibility` | HD-maps reproducibility work (09–10) |
| `archive/paper_version` | Paper version (07) |
| `archive/scalability-suite`, `archive/sacle_base_barnch` | Scalability evaluation suite |
| `archive/scenario-comparison-suite` | Scenario comparison suite (Keren) |
| `archive/VN-MADDPG-imp`, `archive/VN-MADDPG-imp_gil_update` | VN-MADDPG implementation (Keren / Gil) |
| `archive/coma_baseline` | COMA baseline |
| `archive/antigravity-2.0`, `archive/playground` | Experiments / scratch |
| `archive/highway/experiments/stable_version`, `archive/highway/feature/exp6_3_agents_100_scenarios`, `archive/highway/feature/exp6_paper_comparation` | 2025 highway experiment branches |

## Results policy

`results/` is gitignored. Only conclusions are committed (with `git add -f`):
per-pipeline `analysis.json`, `tables*.md`, `decisions.json`, `SUMMARY.md`, round
`pipeline.log` / `ROUND_DONE`, and per-run `summary.json`, `config.json`, `job.json`,
`JOB_DONE`/`DONE` and `eval_<split>_trained/eval.csv`. The done markers let the nightly
runners skip finished jobs in a fresh clone. Logs, episode CSVs and checkpoints (`*.pt`, `*.pth`)
are not committed; re-create them by re-running the job (seeds and configs are in
`config.json` and the plan JSONs under `docs/reports/`).

## Cloud setup

`bash scripts/cloud_setup.sh` creates `.venv/` from `requirements-resub.lock.txt`
(CPU torch on Linux) and runs a quick test. `.claude/settings.json` runs it
automatically at the start of every cloud session (install only). Options:
`SMOKE=full` (whole test suite, ~5 min) and `SMOKE=job` (3-episode train + eval, ~1.5 min).

## Running a round in the cloud (example: C4 look 5)

```bash
source .venv/bin/activate   # set up by the session hook
python scripts/nightly/ss_confirm.py --plan docs/reports/2026-12-04/ss/C4_ext.json --ncores $(nproc)
python scripts/nightly/ss_confirm.py --plan docs/reports/2026-12-04/ss/C4.json --analyse-only
git add -f results/SS/C4/{analysis.json,tables.md} $(find results/SS/C4 -name summary.json -o -name config.json -o -name job.json -o -name JOB_DONE -o -name DONE -o -name eval.csv)
```

Only seed 59 is new (3 jobs, about 80 min each on one core); seeds 50–58 are skipped
via their committed `JOB_DONE`. Commit the conclusions and push before the session ends.
Note: re-running the analysis needs only the committed `eval.csv` files; this was
checked to reproduce the look-4 table exactly.
