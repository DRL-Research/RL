"""Read-out of round DT. Refuses while evaluations are missing. Writes results/SS/DT/DT.{json,md}.

  python scripts/analysis/2026-12-25-disturbances-analyse.py

Plan: docs/reports/2026-12-25/2026-12-25-preregistration-disturbances.md. Everything is paired: all methods and seeds met the same
160 episodes, the same uncontrolled cars and the same failure steps (checked here). The scheduler has no training seeds, so a
difference is MAPS's seeds minus one fixed number per episode.
"""
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
spec = importlib.util.spec_from_file_location("dt", os.path.join(R, "scripts/cluster/2026-12-25-disturbances.py"))
dt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dt)
ALPHA, PRIMARY = 0.025, "k2"
KEY = ["scenario_id", "rep"]


def load(n, m):
    """condition -> episodes of all seeds, seeds in order and episodes in one fixed order."""
    seeds = sorted({t[2] for task in dt.tasks() for t in task if t[:2] == (n, m)})
    out = {}
    for c in dt.conditions(n, m):
        out[c] = [pd.read_csv(os.path.join(dt.folder(n, m, s, c), "episodes.csv")).sort_values(KEY).reset_index(drop=True) for s in seeds]
    return out


def check_pairing(E):
    """Same episodes everywhere; for one condition also the same uncontrolled cars and failure step."""
    for n in {n for n, _ in E}:
        ref = E[n, "scheduler"]
        for m in ("q_both", "qmix", "scheduler"):
            for c, frames in E[n, m].items():
                for e in frames:
                    assert e[KEY + ["env_seed"]].equals(ref["none"][0][KEY + ["env_seed"]]), (n, m, c)
                    base = c.replace("zero", "hold")
                    if base in ref:
                        assert e.uncontrolled_cars.equals(ref[base][0].uncontrolled_cars), (n, m, c)
                        assert e.outage_step.fillna(-1).equals(ref[base][0].outage_step.fillna(-1)), (n, m, c)


def matrix(frames, col="success"):
    return np.array([e[col].to_numpy(float) for e in frames])           # seeds x episodes


def compare(a, b, templates, rng, B=100000):
    """a: seeds x episodes; b: one row (the scheduler) or seeds x episodes. Paired over episodes, resampled over seeds."""
    fixed = len(b) == 1
    x, y = (a - b[0]).mean(1) if fixed else a.mean(1), np.zeros(1) if fixed else b.mean(1)
    d = rng.choice(x, (B, len(x))).mean(1) - (0 if fixed else rng.choice(y, (B, len(y))).mean(1))
    if fixed:
        p = float(stats.ttest_1samp(x, 0, alternative="greater").pvalue) if x.std() > 0 else float(x.mean() <= 0)
    else:
        p = float(stats.ttest_ind(x, y, equal_var=False, alternative="greater").pvalue)
    names, wide = np.unique(templates), []
    cols = {t: np.flatnonzero(templates == t) for t in names}
    for _ in range(4000):
        t = np.concatenate([cols[k] for k in rng.choice(names, len(names))])
        i, j = rng.integers(len(a), size=len(a)), rng.integers(len(b), size=len(b))
        wide.append(a[i][:, t].mean() - b[j][:, t].mean())
    q = lambda v: [float(np.quantile(v, .025)), float(np.quantile(v, .975))]
    return dict(a=float(a.mean()), b=float(b.mean()), na=len(a), nb=len(b), diff=float(a.mean() - b.mean()), ci_seeds=q(d),
                ci_seeds_templates=q(wide), p_boot=float((d <= 0).mean()), p_t=p)


def holm(ps):
    return dt.np_round.holm(ps)


def safety(frames):
    e = pd.concat(frames)
    ok = e[e.success == 1]
    pairs, seen = {}, {}
    for p, counts in zip(e.crash_pair, e.pair_counts):
        for k, v in json.loads(counts).items():
            seen[k] = seen.get(k, 0) + v
        if isinstance(p, str):
            pairs[p] = pairs.get(p, 0) + 1
    return {"min_ttc_median_s": float(e.ttc_box_min.fillna(np.inf).median()), "episodes_ttc_below": float(e.ttc_below_limit.mean()),
            "successes_ttc_below": float(ok.ttc_below_limit.mean()) if len(ok) else None,
            "time_ttc_below": float(e.ttc_frames_below.sum() / e.frames.sum()),
            "min_gap_median_m": float(e.gap_box_min.median()), "min_gap_median_successes_m": float(ok.gap_box_min.median()) if len(ok) else None,
            "hard_brake_car_steps": float(e.hard_brake_car_steps.sum() / e.car_steps.sum()),
            "hard_brake_car_steps_own": float(e.hard_brake_car_steps_own.sum() / e.car_steps.sum()),
            "simulator_stop_car_steps": float(e.sim_stop_car_steps.sum() / e.car_steps.sum()),
            "episodes_hard_brake": float(e.hard_brake.mean()), "collisions": int(e.collision.sum()),
            "collision_pairs": {k: {"share_of_collisions": round(v / sum(pairs.values()), 4), "per_1000_such_pairs": round(1000 * v / seen[k], 3) if k in seen else None}
                                for k, v in sorted(pairs.items(), key=lambda kv: -kv[1])}}


pc = lambda x: "-" if x is None or not np.isfinite(x) else f"{100 * x:.1f}"
ci = lambda v: f"[{100 * v[0]:+.1f}, {100 * v[1]:+.1f}]"


def main():
    miss = [dt.folder(n, m, s, c) for n, m, s, _, c in dt.evaluations() if not os.path.exists(os.path.join(dt.folder(n, m, s, c), "DONE"))]
    if miss:
        sys.exit(f"{len(miss)} evaluations missing, first: {miss[0]}")
    rng = np.random.default_rng(0)
    E = {(n, m): load(n, m) for n in dt.CARS for m in ("q_both", "qmix", "scheduler")}
    check_pairing(E)
    tpl = {n: E[n, "scheduler"]["none"][0].scenario_id.str.split(":").str[1].to_numpy() for n in dt.CARS}
    res = {"alpha_one_sided": ALPHA, "primary": {}, "conditions": {}, "safety": {}, "order": {}, "timing": {}}

    prim = [compare(matrix(E[n, "q_both"][PRIMARY]), matrix(E[n, "scheduler"][PRIMARY]), tpl[n], rng) for n in dt.CARS]
    lines = ["# DT: uncontrolled cars, roadside failure, safety, car order", "",
             f"## Primary: MAPS minus scheduler with 2 uncontrolled cars (one-sided, alpha {ALPHA}, Holm over 8 / 10 / 12 cars)", "",
             "| cars | MAPS (seeds) | scheduler | difference [95% CI, seeds] | [seeds and patterns] | p Holm bootstrap | p Holm t | significant? |",
             "|---|---:|---:|---|---|---:|---:|---|"]
    for n, r, pb, pt in zip(dt.CARS, prim, holm([r["p_boot"] for r in prim]), holm([r["p_t"] for r in prim])):
        r.update(p_boot_holm=pb, p_t_holm=pt, significant=bool(max(pb, pt) < ALPHA))
        res["primary"][n] = r
        lines.append(f"| {n} | {pc(r['a'])} ({r['na']}) | {pc(r['b'])} | {100 * r['diff']:+.1f} {ci(r['ci_seeds'])} | {ci(r['ci_seeds_templates'])} | "
                     f"{pb:.4f} | {pt:.4f} | {'yes' if r['significant'] else 'no'} |")

    lines += ["", "## All conditions (descriptive, no tests)", "",
              "Success % over all cars; 'obeying' = every car that is not uncontrolled arrived. Change = against the same method undisturbed, paired.", "",
              "| cars | condition | method (seeds) | success | obeying | an obeying car crashed | change [95% CI, seeds] |", "|---|---|---|---:|---:|---:|---|"]
    for n in dt.CARS:
        for m in ("q_both", "qmix", "scheduler"):
            for c, fr in E[n, m].items():
                a, base = matrix(fr), matrix(E[n, m]["none"])
                d = (a - base).mean(1)
                b = rng.choice(d, (20000, len(d))).mean(1)
                r = dict(success=float(a.mean()), success_per_seed=[round(float(x), 5) for x in a.mean(1)], obeying=float(matrix(fr, "success_obeying").mean()),
                         crash_obeying=float(matrix(fr, "crash_obeying").mean()), change=float(d.mean()),
                         change_ci=[float(np.quantile(b, .025)), float(np.quantile(b, .975))])
                res["conditions"][f"{n}/{m}/{c}"] = r
                lines.append(f"| {n} | {c} | {m} ({len(fr)}) | {pc(r['success'])} | {pc(r['obeying'])} | {pc(r['crash_obeying'])} | "
                             + (f"{100 * r['change']:+.1f} {ci(r['change_ci'])} |" if len(fr) > 1 else f"{100 * r['change']:+.1f} |"))

    lines += ["", "## MAPS against the others under the same condition (descriptive)", "",
              "| cars | MAPS under | against | MAPS | other | difference [95% CI, seeds] | [seeds and patterns] |", "|---|---|---|---:|---:|---|---|"]
    vs = [(k, o, k) for k in ("none", "k1", "k2", "k4") for o in ("scheduler", "qmix")] + [(k, "scheduler", f"{k}_informed") for k in ("k1", "k2", "k4")]
    vs += [(f"{t}_{z}", "scheduler", f"{t}_{f}") for t in ("out25", "out50", "outrand") for z in ("zero", "hold") for f in ("hold", "idm")]
    vs += [(f"{t}_{z}", "qmix", "none") for t in ("out25", "out50", "outrand") for z in ("zero", "hold")]
    res["versus"] = {}
    for n in dt.CARS:
        for c, o, co in vs:
            r = compare(matrix(E[n, "q_both"][c]), matrix(E[n, o][co]), tpl[n], rng)
            r = {k: v for k, v in r.items() if not k.startswith("p_")}
            res["versus"][f"{n}/{c} vs {o} {co}"] = r
            lines.append(f"| {n} | {c} | {o} {co} | {pc(r['a'])} | {pc(r['b'])} | {100 * r['diff']:+.1f} {ci(r['ci_seeds'])} | {ci(r['ci_seeds_templates'])} |")

    lines += ["", "## Safety (descriptive)", "", "TTC: constant speed and heading, car rectangles, every simulation frame (15 Hz), limit 1.5 s. Hard braking: a car loses at "
              "least 4.5 m/s within one 1 s decision step; 'own' leaves out steps in which the simulator's priority rule stopped the car.", "",
              "| cars | method | condition | median min TTC, s | episodes TTC < 1.5 s | same, successes only | time with TTC < 1.5 s | median min gap, m | "
              "hard braking, % of car-steps | own | simulator stop, % of car-steps |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n in dt.CARS:
        for m in ("q_both", "qmix", "scheduler"):
            for c in ("none", "k2"):
                s = res["safety"][f"{n}/{m}/{c}"] = safety(E[n, m][c])
                lines.append(f"| {n} | {m} | {c} | {s['min_ttc_median_s']:.2f} | {pc(s['episodes_ttc_below'])} | {pc(s['successes_ttc_below'])} | "
                             f"{pc(s['time_ttc_below'])} | {s['min_gap_median_m']:.2f} | {pc(s['hard_brake_car_steps'])} | {pc(s['hard_brake_car_steps_own'])} | "
                             f"{pc(s['simulator_stop_car_steps'])} |")
    lines += ["", "### Which manoeuvres collide (undisturbed)", "", "| cars | method | turns and approaches of the two cars | share of collisions, % | "
              "collisions per 1000 such pairs |", "|---|---|---|---:|---:|"]
    for n in dt.CARS:
        for m in ("q_both", "qmix", "scheduler"):
            for k, v in list(res["safety"][f"{n}/{m}/none"]["collision_pairs"].items())[:8]:
                rate = "-" if v["per_1000_such_pairs"] is None else f"{v['per_1000_such_pairs']:.2f}"
                lines.append(f"| {n} | {m} | {k} | {pc(v['share_of_collisions'])} | {rate} |")

    lines += ["", "## Car order (descriptive)", "", "Three random orders per episode. 'outcomes changed' = share of episodes whose success differs from the original order.", "",
              "| cars | method | reordered | success, original | reordered | change [95% CI, seeds] | outcomes changed |", "|---|---|---|---:|---:|---|---:|"]
    for n in dt.CARS:
        for m, kind, name in (("q_both", "order", "everything the Master reads"), ("q_both", "netorder", "network rows, frame of car 0 kept"),
                              ("scheduler", "order", "everything the scheduler reads")):
            base, perm = matrix(E[n, m]["none"]), np.array([matrix(E[n, m][f"{kind}{s}"]) for s in (1, 2, 3)])
            d = (perm - base).mean((0, 2))
            b = rng.choice(d, (20000, len(d))).mean(1)
            r = res["order"][f"{n}/{m}/{kind}"] = dict(original=float(base.mean()), reordered=float(perm.mean()), change=float(d.mean()),
                                                      ci=[float(np.quantile(b, .025)), float(np.quantile(b, .975))], changed=float((perm != base).mean()))
            lines.append(f"| {n} | {m} | {name} | {pc(r['original'])} | {pc(r['reordered'])} | {100 * r['change']:+.1f} "
                         + (ci(r["ci"]) if len(d) > 1 else "") + f" | {pc(r['changed'])} |")

    lines += ["", "## Computation time per decision step, one CPU thread", "", "| cars | part | mean, ms | 95th percentile, ms |", "|---|---|---:|---:|"]
    for n in dt.CARS:
        f = os.path.join(dt.OUT, f"timing_{n}.json")
        if os.path.exists(f):
            t = res["timing"][n] = json.load(open(f))
            lines += [f"| {n} | {k} | {t[k]['mean_ms']:.2f} | {t[k]['p95_ms']:.2f} |" for k in ("master", "maps_step", "scheduler_step")]
        else:
            lines.append(f"| {n} | not measured | - | - |")
    json.dump(res, open(os.path.join(dt.OUT, "DT.json"), "w"), indent=1)
    open(os.path.join(dt.OUT, "DT.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
