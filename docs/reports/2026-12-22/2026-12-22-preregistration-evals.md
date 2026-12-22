# Analysis plan, 2026-12-22: evaluation-only round ER

Written and pushed before any job named here was submitted. No training: the final models of C9 (8 cars), C7 (10) and C8 (12),
MAPS and tuned QMIX, are evaluated on their held-out configurations. 350 evaluations in 115 tasks. All of it is descriptive, with
95% seed-bootstrap intervals and no significance claims.

- **Late and lost messages at 8 and 12 cars** (MAPS): proto-plans 1 or 2 steps old, 25% or 50% lost. The 10-car results exist
  (C7z). Asked by BMY2 and the AI reviewer.
- **Mixed vehicle dynamics** (MAPS and QMIX, all counts): each car's acceleration response is scaled by an independent
  U[0.5, 1.5]. Asked by BMY2.
- **Failure taxonomy** (MAPS and QMIX, all counts): unchanged conditions, plus which cars collide, their turns, how they meet and
  at what step. Asked by the AI reviewer.

Earlier clones are only read. Submit: `bash scripts/cluster/2026-12-22-submit-evals.sh`
