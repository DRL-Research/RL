"""P9 seed extension (exploratory screen on SCH): seeds 5-9 for M2_plain, its z controls and VDN,
plus the z probes for M2_plain, so the M2_plain - control contrasts rest on 10 seeds.
Pre-declared in docs/reports/2026-12-02/p9/PIPELINE9_PREREG.md (addendum 2).

  P7_VARIANT=egof python scripts/nightly/p9_extend.py --ncores 8 --deadline 2026-12-02T08:15
"""
import argparse
import datetime as dt
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
assert os.environ.get("P7_VARIANT") == "egof"
import pipeline7 as P7  # noqa: E402

SEEDS = [5, 6, 7, 8, 9]
ARMS = ["M2_plain", "C_zero_z", "C_shuffled", "C_randproj"]
L = "SCH"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ncores", type=int, default=8)
    p.add_argument("--deadline", default="")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--refs", action="store_true", help="seeds 5-9 for vdn_priv, vdn_full, tarmac only")
    a = p.parse_args()
    P7.NCORES = a.ncores
    P7.DEADLINE = dt.datetime.fromisoformat(a.deadline) if a.deadline else None
    arms = P7.screen_arms()
    if a.refs:
        jobs = P7.jobs_for(os.path.join(P7.OUT, "L", L), L, {"vdn_priv": P7.GATE_ARMS["vdn_priv"]}, SEEDS)
        jobs += P7.jobs_for(os.path.join(P7.OUT, "S", L), L, {k: arms[k] for k in ("vdn_full", "tarmac")}, SEEDS)
        P7.log(f"X refs start: {len(jobs)} jobs (seeds 5-9) on {L}")
        P7.pmap(P7.run_job, jobs, a.dry_run)
        P7.log("X refs finished")
        return
    jobs = P7.jobs_for(os.path.join(P7.OUT, "S", L), L, {k: arms[k] for k in ARMS}, SEEDS)
    jobs += P7.jobs_for(os.path.join(P7.OUT, "L", L), L, {"vdn": P7.GATE_ARMS["vdn"]}, SEEDS)
    P7.log(f"X start: {len(jobs)} jobs (seeds 5-9) on {L}")
    P7.pmap(P7.run_job, jobs, a.dry_run)
    pj = []
    for arm in ("M2_plain", "C_randproj"):
        for s in SEEDS:
            run = os.path.join(P7.OUT, "S", L, arm, f"seed_{s}")
            for kind in ("zero", "random"):
                pj.append((run, P7.man(L, "eval_val.csv"), os.path.join(run, f"probe_val_{kind}"),
                           ["--proto-plan", kind], L))
    P7.log(f"X probes: {len(pj)} evals")
    P7.pmap(P7.eval_probe, pj, a.dry_run)
    P7.log("X finished")


if __name__ == "__main__":
    main()
