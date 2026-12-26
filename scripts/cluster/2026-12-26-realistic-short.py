"""Round RS12: the finished models of RW12 and RZ12 (12 cars) with delays of 0 to 0.4 s, all other realistic conditions unchanged.

  python scripts/cluster/2026-12-26-realistic-short.py --test --workers W    (skips finished evaluations)
  python scripts/cluster/2026-12-26-realistic-short.py --missing
  python scripts/cluster/2026-12-26-realistic-short.py --read                (refuses while evaluations are missing)

Plan: docs/reports/2026-12-26/2026-12-26-preregistration-realistic-short.md. MAPS_RW12 and MAPS_RZ12: the clones that hold those rounds
(default: this one). Late or lost messages can't touch QMIX and MAPS without a message, so their scores are the ones of RW12 and RZ12.
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
spec = importlib.util.spec_from_file_location("realistic", os.path.join(R, "scripts/cluster/2026-12-26-realistic.py"))
rw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rw)
RW12, RZ12 = (os.path.expanduser(os.environ.get(k, R)) for k in ("MAPS_RW12", "MAPS_RZ12"))
# condition -> (manifest folder, manifest, --world, draws)
COND = {"short": ("SC12RW", "eval_id", "short", 5), "short_wait": ("SC12RW", "eval_id", "short_wait", 5),
        "no_delay": ("SC12RW", "eval_id", "no_delay", 5),
        **{f"new_patterns_{w}": ("SC12NRW", "eval_all", w, 1) for w in ("short", "short_wait")}}


def evaluations():
    """(method, seed, run folder, condition, draw). The scheduler's cars wait for their commands in both short conditions, so it runs once."""
    who = [("scheduler", 0, None)] + [("maps_real", s, os.path.join(RW12, "results/SS/RW12/maps_real", f"seed_{s}")) for s in rw.SEEDS]
    return [(m, s, run, c, d) for c in COND for d in range(COND[c][3]) for m, s, run in who if m != "scheduler" or "wait" not in c]


def folder(m, s, c, d):
    if m in ("qmix_real", "zero_real"):
        base = os.path.join(RW12, "results/SS/RW12T") if m == "qmix_real" else os.path.join(RZ12, "results/SS/RZ12T")
        return os.path.join(base, m, f"seed_{s}", ("new_patterns_mix" if "new" in c else "mix") + f"_{d}")
    return os.path.join(R, "results/SS/RS12", m, f"seed_{s}", (c.replace("_wait", "") if m == "scheduler" else c) + f"_{d}")


def missing():
    return [t for t in evaluations() if not os.path.exists(os.path.join(folder(t[0], t[1], t[3], t[4]), "DONE"))]


def evaluate(t):
    sys.path[:0] = [p for p in (R,) if p not in sys.path]
    from src.experiment.scenario_registry import layout_env_vars
    m, s, run, c, d = t
    pool, split, world, _ = COND[c]
    man, out = os.path.join(R, "eval_manifests", pool, split + ".csv"), folder(m, s, c, d)
    env = {**os.environ, **layout_env_vars(pool), "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    if m == "scheduler":
        cmd = [sys.executable, os.path.join(R, "scripts/cluster/2026-12-26-realistic-more.py"), "--one-scheduler", "0.25", world, str(d), man, out]
    else:
        cmd = [sys.executable, os.path.join(R, "scripts/eval_job.py"), "--run", run, "--manifest", man, "--out", out, "--world", world,
               "--world-draw", str(d)]
    return subprocess.call(cmd, env=env, cwd=R, stdout=subprocess.DEVNULL)


def read():
    if missing():
        sys.exit(f"{len(missing())} evaluations are missing; nothing is read")
    seeds = {"scheduler": [0], "maps_real": rw.SEEDS, "qmix_real": rw.SEEDS, "zero_real": list(range(4900, 4920))}
    csv = lambda m, s, c, d: pd.read_csv(os.path.join(folder(m, s, c, d), "episodes.csv"))  # noqa: E731
    rw.scores = lambda m, c: np.array([np.concatenate([csv(m, s, c, d).success.to_numpy() for d in range(COND[c][3])]) for s in seeds[m]], float)
    rw.templates = lambda c: np.tile(pd.factorize(csv("scheduler", 0, c, 0).scenario_id.astype(str).str.split(":").str[1])[0], COND[c][3])
    rng, against = np.random.default_rng(0), ("scheduler", "qmix_real", "zero_real")
    res, lines = {}, ["# RS12: realistic conditions with delays of 0 to 0.4 s, 12 cars, models trained with delays of 0 to 2 s", ""]
    for name, conds in (("primary", ("short", "short_wait")), ("secondary", ("new_patterns_short", "new_patterns_short_wait"))):
        rows = [rw.compare(c, "maps_real", "scheduler", rng) for c in conds]
        for r, hb, ht in zip(rows, rw.holm([r["p_boot"] for r in rows]), rw.holm([r["p_t"] for r in rows])):
            r.update(h_boot=hb, h_t=ht, significant=bool(hb < rw.ALPHA and ht < rw.ALPHA))
        res[name] = rows
        lines += [f"## {name} family (one-sided, alpha {rw.ALPHA}, Holm over {len(rows)})", "", *rw.table(rows, True), ""]
    res["described"] = [rw.compare("no_delay", "maps_real", "scheduler", rng)] + [rw.compare(c, "maps_real", b, rng) for c in COND for b in against[1:]]
    lines += ["## Everything else (described, no tests)", "", *rw.table(res["described"], False)]
    root = os.path.join(R, "results/SS/RS12")
    json.dump(res, open(os.path.join(root, "RS12.json"), "w"), indent=1)
    open(os.path.join(root, "RS12.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for x in ("test", "missing", "read"):
        ap.add_argument("--" + x, action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.test:
        absent = [t[2] for t in evaluations() if t[2] and not os.path.exists(os.path.join(t[2], "model.pt"))]
        if absent:
            sys.exit(f"{len(absent)} models are missing, e.g. {absent[0]}")
        with ThreadPoolExecutor(a.workers) as ex:
            sys.exit(max(ex.map(evaluate, missing()), default=0))
    elif a.missing:
        print(len(missing()), "of", len(evaluations()), "missing")
    elif a.read:
        read()
