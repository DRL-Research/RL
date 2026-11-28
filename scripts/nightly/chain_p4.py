"""Chain pipeline4 after pipeline3 (night 2026-11-28 -> 29).

- 04:45: soft-skip pipeline3's not-yet-started lobo jobs (lowest priority) by writing JOB_DONE +
  SKIPPED_BY_P4 into their (empty) run dirs; pipeline2.run_job returns immediately for them.
- 05:15: if pipeline3 has still not finished, also soft-skip its not-yet-started d-sweep and loto jobs.
- pipeline4 itself starts immediately and gates each job on free cores (it only runs when fewer
  than 8 training/eval processes are alive), so it fills cores as pipeline3 drains.
Never kills a running process.
"""
import datetime as dt, glob, os, subprocess, sys, time

SB = "/Users/gil/PycharmProjects/RL-sb"
P3 = os.path.join(SB, "results/P3")
MQ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LOG = os.path.join(MQ, "results/P4/chain.log")


def log(m):
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    open(LOG, "a").write(f"[{dt.datetime.now():%m-%d %H:%M:%S}] {m}\n")


def skip(pattern_folds, seeds=range(5)):
    sys.path.insert(0, os.path.join(SB, "scripts/nightly"))
    n = 0
    for fold, methods in pattern_folds:
        for m in methods:
            for s in seeds:
                d = os.path.join(P3, "G", fold, m, f"seed_{s}")
                if os.path.exists(os.path.join(d, "job.json")) or os.path.exists(os.path.join(d, "JOB_DONE")):
                    continue  # started or finished: leave alone
                os.makedirs(d, exist_ok=True)
                open(os.path.join(d, "SKIPPED_BY_P4"), "w").write(dt.datetime.now().isoformat() + "\n")
                open(os.path.join(d, "JOB_DONE"), "w").write("skipped\n")
                n += 1
    return n


def until(hhmm):
    t = dt.datetime.fromisoformat(hhmm)
    while dt.datetime.now() < t and not os.path.exists(os.path.join(P3, "PIPELINE_DONE")):
        time.sleep(60)


M3 = ["maps_v2", "qmix", "mappo"]
until("2026-11-29T04:45")
if not os.path.exists(os.path.join(P3, "PIPELINE_DONE")):
    log(f"04:45 soft-skip lobo: {skip([('lobo_f0', M3), ('lobo_f1', M3)])} jobs")
until("2026-11-29T05:15")
if not os.path.exists(os.path.join(P3, "PIPELINE_DONE")):
    n = skip([(f"loto_f{i}", M3) for i in range(4)] + [("dsweep", ["d1", "d2", "d8"])])
    log(f"05:15 soft-skip remaining loto/dsweep: {n} jobs")
log("chain done")
