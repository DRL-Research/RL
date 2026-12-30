"""Rounds GZD10, GZ10, GW12: guided MAPS with the one setting chosen by the gate (guided_3), new seeds, against copying, the scheduler and MAPS.

  python scripts/cluster/2026-12-30-guided-new-seeds.py --plan
  python scripts/cluster/2026-12-30-guided-new-seeds.py --test GZD10 --workers W    (GZD10 and GZ10, after IZD10's and IZ10's own tests; GW12 has none)
  python scripts/cluster/2026-12-30-guided-new-seeds.py --read GZD10                (refuses while something is missing)

Preregistration: docs/reports/2026-12-30/2026-12-30-preregistration-guided-new-seeds.md. Copying and the scheduler are read from IZD10's and IZ10's
test folders (--missing counts them too), MAPS and copying with the wrong teacher from results/SS/WT12.
"""
import argparse
import importlib.util
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), os.path.join(R, f"scripts/cluster/{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


iz, ga = load("2026-12-30-copying"), load("2026-12-30-guided-maps")
more, rw = iz.more, iz.rw
SETTING, MARGIN = "guided_3", 0.02
FROM = {"GZD10": "IZD10", "GZ10": "IZ10"}
for g, z in FROM.items():
    c = iz.MINE[z]
    more.ROUNDS[g] = more.GAPS[g] = {**c, "arms": ("guided",), "from_": {"imitate_real": (z, "imitate_real", c["seeds"], "MAPS_IZ")}}
_folder = more.folder
more.folder = lambda rnd, m, *a: _folder(rnd if m == "guided" else FROM.get(rnd, rnd), m, *a)
WEAK = range(4800, 4820)


def plan():
    day = "2026-12-30"
    for rnd in (*FROM, "GW12"):
        if rnd == "GW12":
            src = json.load(open(os.path.join(R, "docs/reports/2026-12-25/2026-12-25-WT12.json")))
            maps = src["arms"]["maps_weak"]
        else:
            src = json.load(open(os.path.join(R, f"docs/reports/{day}/{day}-{FROM[rnd]}.json")))
            maps = src["arms"]["imitate_real"].replace(" --imitate sched", "")
        assert "--imitate" not in maps
        seeds = src["seeds"]
        p = {**{k: src[k] for k in ("layout", "episodes", "train_split", "evals", "snapshot_at", "snapshot_evals", "alpha_one_sided")}, "round": rnd,
             "arms": {"guided": f"{maps} {ga.GUIDED[SETTING]}"}, "seeds": seeds, "arm_seeds": {"guided": seeds}, "families": [], "sources": {},
             "analyse": "scripts/cluster/2026-12-30-guided-new-seeds.py", "cpu_pin": "Gil's Mac only; never pooled with cluster runs",
             "shards": [[["guided", s] for s in seeds[k:k + 2]] for k in range(0, len(seeds), 2)]}
        json.dump(p, open(os.path.join(R, f"docs/reports/{day}/{day}-{rnd}.json"), "w"), indent=1)
        print(rnd, len(seeds), "runs", len(p["shards"]), "shards")


def test_rows(rows):
    for r, hb, ht in zip(rows, rw.holm([r["p_boot"] for r in rows]), rw.holm([r["p_t"] for r in rows])):
        r.update(h_boot=hb, h_t=ht, significant=bool(hb < rw.ALPHA and ht < rw.ALPHA))
    return rows


def finish(rnd, res, lines):
    root = os.path.join(R, "results/SS", rnd + "T")
    os.makedirs(root, exist_ok=True)
    json.dump(res, open(os.path.join(root, f"{rnd}T.json"), "w"), indent=1)
    open(os.path.join(root, f"{rnd}T.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def read(rnd):
    if more.missing(rnd):
        sys.exit(f"{len(more.missing(rnd))} evaluations are missing; nothing is read")
    cond, ms = more.conditions(more.ROUNDS[rnd]["layout"], more.ROUNDS[rnd]["new"]), more.models(rnd)
    csv = lambda m, s, c, d: pd.read_csv(os.path.join(more.folder(rnd, m, s, c, d), "episodes.csv"))  # noqa: E731
    raw = lambda m, c: np.array([np.concatenate([csv(m, s, c, d).success.to_numpy() for d in range(cond[c][3])]) for mm, s, _, cs in ms if mm == m and c in cs], float)  # noqa: E731
    rw.scores = lambda m, c: raw("imitate_real", c) - MARGIN if m == "copying - 2 points" else raw(m, c)
    rw.templates = lambda c: np.tile(pd.factorize(csv("scheduler", 0, c, 0).scenario_id.astype(str).str.split(":").str[1])[0], cond[c][3])
    rng, res, lines = np.random.default_rng(0), {}, [f"# {rnd}: guided MAPS ({SETTING}) in realistic conditions, {more.ROUNDS[rnd]['layout']}", ""]
    for name, c in (("primary", "mix"), ("secondary", "new_patterns_mix")):
        if c in cond:
            res[name] = test_rows([rw.compare(c, "guided", b, rng) for b in ("scheduler", "copying - 2 points")])
            lines += [f"## {name} family (one-sided, alpha {rw.ALPHA}, Holm over 2)", "", *rw.table(res[name], True), ""]
    used = [c for c in ("mix", "ideal", "new_patterns_mix") if c in cond]
    res["described"] = [rw.compare(c, "guided", "imitate_real", rng) for c in used] + [rw.compare("ideal", "guided", "scheduler", rng)]
    lines += ["## Everything else (described, no tests)", "", *rw.table(res["described"], False)]
    finish(rnd, res, lines)


def paired(name, d):
    b = np.random.default_rng(0).choice(d, (100_000, len(d))).mean(1)
    return {"what": name, "diff": float(d.mean()), "ci": [float(np.quantile(b, .025)), float(np.quantile(b, .975))],
            "p_boot": float((b <= 0).mean()), "p_t": float(stats.ttest_1samp(d, 0, alternative="greater").pvalue)}


def read_weak():
    f = lambda rnd, a, s: os.path.join(R, "results/SS", rnd, a, f"seed_{s}", "sr.json")  # noqa: E731
    left = [s for s in WEAK if not os.path.exists(f("GW12", "guided", s))]
    if left:
        sys.exit(f"{len(left)} runs are missing; nothing is read")
    v = {a: np.array([json.load(open(f(r, a, s)))["id"] for s in WEAK]) for r, a in (("GW12", "guided"), ("WT12", "maps_weak"), ("WT12", "copy_weak"))}
    rows = test_rows([paired("guided - copying", v["guided"] - v["copy_weak"]), paired("guided - (MAPS - 2 points)", v["guided"] - v["maps_weak"] + MARGIN)])
    plain = paired("guided - MAPS (described)", v["guided"] - v["maps_weak"])
    lines = ["# GW12: guided MAPS with a teacher that is wrong in 20% of the cells, 12 cars, no disturbances", "",
             "Final success: " + ", ".join(f"{k} {100 * x.mean():.1f}" for k, x in v.items()), "",
             "| test (paired by teacher, Holm over 2) | difference [95% CI] | p Holm bootstrap | p Holm t | significant? |", "|---|---|---:|---:|---|"]
    ci = lambda r: f"{100 * r['diff']:+.1f} [{100 * r['ci'][0]:+.1f}, {100 * r['ci'][1]:+.1f}]"  # noqa: E731
    lines += [f"| {r['what']} | {ci(r)} | {r['h_boot']:.4f} | {r['h_t']:.4f} | {'yes' if r['significant'] else 'no'} |" for r in rows]
    finish("GW12", {"success": {k: x.tolist() for k, x in v.items()}, "primary": rows, "described": [plain]}, [*lines, f"| {plain['what']} | {ci(plain)} | | | |"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--test", choices=tuple(FROM))
    ap.add_argument("--missing", choices=tuple(FROM))
    ap.add_argument("--read", choices=(*FROM, "GW12"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.plan:
        plan()
    elif a.test:
        absent = [t[2] for t in more.models(a.test) if t[2] and not os.path.exists(os.path.join(t[2], "model.pt"))]
        if absent:
            sys.exit(f"{len(absent)} models are missing, e.g. {absent[0]}")
        with ThreadPoolExecutor(a.workers) as ex:
            sys.exit(max(ex.map(lambda t: more.evaluate(a.test, t), more.missing(a.test)), default=0))
    elif a.missing:
        print(len(more.missing(a.missing)), "of", len(more.evaluations(a.missing)), "missing")
    elif a.read == "GW12":
        read_weak()
    elif a.read:
        read(a.read)
