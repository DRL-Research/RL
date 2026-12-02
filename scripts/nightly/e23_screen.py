"""E2 / E3 screen (reviewer R3): proto-plan broadcast vs direct per-car commands vs a COPA-style coach,
all in the same MAPS-Q trainer, on SCH with own-frame Workers and canonical Master (P9 settings).
Selection data only (tune_train -> eval_val). Prereg: docs/reports/2026-12-02/e23/E23_PREREG.md.

  P7_VARIANT=egof python scripts/nightly/e23_screen.py --ncores 8 --deadline 2026-12-02T21:00

Arms (built from existing flags; no code change):
  E2_cmd      = M2_plain + --master-arch attn --per-agent-z --z-discrete 2   (1-bit learned command per car)
  E3_copa_k4  = M2_plain + --master-arch attn --per-agent-z --z-period 4     (per-agent strategy held 4 steps)
  M3_attn_pa  = M2_plain + --master-arch attn --per-agent-z                  (COPA with K = 1; seeds 5-9 added)
References re-used from results/P9 (same settings, seeds 0-9): M2_plain, C_zero_z, vdn, vdn_priv, tarmac.
"""
import argparse
import datetime as dt
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
assert os.environ.get("P7_VARIANT") == "egof"
import pipeline2 as P2  # noqa: E402
import pipeline7 as P7  # noqa: E402

OUT = os.path.join(P7.R, "results", "E23")
P7.OUT = OUT
P2.OUT, P2.LOG = OUT, os.path.join(OUT, "pipeline.log")
L = "SCH"
BASE = P7.SCREEN_ARMS["M2_plain"]                      # already carries --own-obs egof --master-canon
ARMS = {
    "E2_cmd": BASE + " --master-arch attn --per-agent-z --z-discrete 2",
    "E3_copa_k4": BASE + " --master-arch attn --per-agent-z --z-period 4",
    "M3_attn_pa": P7.SCREEN_ARMS["M3_attn_pa"],
}
SEEDS = {"E2_cmd": range(10), "E3_copa_k4": range(10), "M3_attn_pa": range(5, 10)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ncores", type=int, default=8)
    p.add_argument("--deadline", default="")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    os.makedirs(OUT, exist_ok=True)
    P7.NCORES = a.ncores
    P7.DEADLINE = dt.datetime.fromisoformat(a.deadline) if a.deadline else None
    jobs = [(os.path.join(OUT, arm, f"seed_{s}"), s, P7.EPISODES, "tune", "val", ARMS[arm], L)
            for s in range(10) for arm in ARMS if s in SEEDS[arm]]
    P2.log(f"E23 start: {len(jobs)} jobs")
    P7.pmap(P7.run_job, jobs, a.dry_run)
    pj = [(os.path.join(OUT, arm, f"seed_{s}"), P7.man(L, "eval_val.csv"),
           os.path.join(OUT, arm, f"seed_{s}", f"probe_val_{k}"), ["--proto-plan", k], L)
          for arm in ARMS for s in SEEDS[arm] for k in ("zero", "random")]
    P2.log(f"E23 probes: {len(pj)} evals")
    P7.pmap(P7.eval_probe, pj, a.dry_run)
    P2.log("E23 finished")


if __name__ == "__main__":
    main()
