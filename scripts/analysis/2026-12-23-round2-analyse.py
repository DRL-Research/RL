"""Read-out for V10, V12, MO, HO0-HO2 and TO (docs/reports/2026-12-23/2026-12-23-preregistration-round2.md).

  python scripts/analysis/2026-12-23-round2-analyse.py --plan docs/reports/2026-12-23/2026-12-23-V10.json

MAPS here is always the version with arrival-order labels only. V10 / V12 wait until all OL rounds are read, HO until all three
folds are complete; until then nothing is computed. One-sided seed bootstrap, Holm within each family, alpha 0.025, fixed n.
Writes results/SS/<round>/<round>_look.{json,md}.
"""
import argparse
import glob
import importlib.util
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


zc = load("zc", "2026-12-22-zero-control-analyse.py")
strat_boot = load("ht", "2026-12-22-template-holdout-analyse.py").strat_boot
SS = os.path.join(zc.R, "results/SS")
QMIX = {10: ("C7", "qmix", range(70, 100)), 12: ("C8", "qmix", range(100, 120))}
ZERO = {10: ("CZ10", "qb_zero", range(300, 320)), 12: ("CZ12", "qb_zero", range(320, 330))}


def split(rnd, arm, sp, seeds):
    v = zc.per_seed(os.path.join(SS, rnd), arm, sp, list(seeds))
    if len(v) != len(seeds):
        raise SystemExit(f"{rnd}/{arm} {sp}: {len(v)} of {len(seeds)} seeds")
    return [v[f"seed_{s}"] for s in seeds]


def row(what, e, a, b, tested, boot=zc.boot):
    d, lo, hi, p = boot(a, b)
    return {"what": what, "endpoint": e, "a": float(np.mean(a)), "b": float(np.mean(b)), "n": [np.size(a), np.size(b)],
            "diff": d, "lo": lo, "hi": hi, "p": p, "tested": tested}


def variants(plan, path):
    """V10 / V12: the main version (OL round) minus each variant; each variant minus no message and QMIX is descriptive."""
    if not glob.glob(os.path.join(SS, "OL*/OL_look.json")):
        return None
    ref = json.load(open(os.path.join(os.path.dirname(path), f"2026-12-23-{plan['reference']}.json")))
    n, rows = int(plan["round"][1:]), []
    for tested in (True, False):
        for arm, seeds in plan["arm_seeds"].items():
            for e in ("auc_id", "id_12k"):
                v = zc.values(plan["round"], arm, seeds, e)
                if tested:
                    rows.append(row(f"MAPS − {arm}", e, zc.values(ref["round"], "maps_order", ref["seeds"], e), v, True))
                else:
                    for name, (r, a, s) in (("no message", ZERO[n]), ("QMIX", QMIX[n])):
                        rows.append(row(f"{arm} − {name}", e, v, zc.values(r, a, list(s), e), False))
    return rows


def mixed(plan, _):
    """MO: MAPS minus the MX round's QMIX trained on the same mix, final model."""
    sp = {8: "t8", 10: "t10", 12: "id"}
    return [row(f"trained on {dict(small='8+10', all='8+10+12')[m]}, tested on {n}: MAPS − QMIX", "id_12k",
                split("MO", f"maps_{m}", sp[n], plan["arm_seeds"][f"maps_{m}"]), split("MX", f"qmix_{m}", sp[n], range(510, 520)),
                i < 4)
            for i, (m, n) in enumerate((("small", 12), ("all", 8), ("all", 10), ("all", 12), ("small", 8), ("small", 10)))]


def holdout(plan, path):
    """HO0-HO2: success on templates never seen in training, minus the HT rounds' QMIX and no-message arms, by fold."""
    data = {}
    for k in range(3):
        p = json.load(open(os.path.join(os.path.dirname(path), f"2026-12-23-HO{k}.json")))
        s = p["arm_seeds"]["maps_order"]
        if any(not os.path.exists(os.path.join(SS, f"HO{k}", "maps_order", f"seed_{x}", "sr.json")) for x in s):
            return None
        for arm, r, seeds in (("maps", f"HO{k}", s), ("qmix", f"HT{k}", range(400 + 5 * k, 405 + 5 * k)),
                              ("qb_zero", f"HT{k}", range(400 + 5 * k, 405 + 5 * k))):
            held = np.array([split(r, "maps_order" if arm == "maps" else arm, f"loto_f{k}{c}", seeds)
                             for c in ("_s2000", "_s4000", "_s8000", "")])
            data.setdefault((arm, "auc_held"), []).append(held.mean(0))
            data.setdefault((arm, "held_12k"), []).append(held[-1])
    data = {k: np.array(v) for k, v in data.items()}
    return [row(f"MAPS − {name}", e, data["maps", e], data[b, e], True, strat_boot)
            for b, name in (("qmix", "QMIX"), ("qb_zero", "no message")) for e in ("auc_held", "held_12k")]


def transfer(plan, _):
    """TO: the 8-car model with 12 rows on 8, 10 and 12 cars, minus QMIX trained on the target count. Descriptive."""
    s = plan["arm_seeds"]["maps_order"]
    return [row(f"trained on 8, tested on {n}: MAPS − QMIX trained on {n}", "id_12k", split("TO", "maps_order", sp, s),
                zc.values(q[0], q[1], list(q[2]), "id_12k"), False)
            for n, sp, q in ((8, "id", ("C9", "qmix", range(120, 125))), (10, "t10", QMIX[10]), (12, "t12", QMIX[12]))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    path = ap.parse_args().plan
    plan = json.load(open(path))
    rows = {"V": variants, "M": mixed, "H": holdout, "T": transfer}[plan["round"][0]](plan, path)
    if rows is None:
        print("the runs this needs are not all finished, nothing read")
        return
    t = [r for r in rows if r["tested"]]
    for r, ph in zip(t, zc.holm([r["p"] for r in t])):
        r["p_holm"], r["significant"] = ph, ph < plan["alpha_one_sided"]
    L = [f"# {plan['round']} ({plan['layout']}): MAPS with arrival-order labels only, one-sided alpha {plan['alpha_one_sided']}, "
         f"Holm over {len(t)}", "", "| a − b | endpoint | a (n) | b (n) | difference [95% CI] | p Holm | significant? |",
         "|---|---|---:|---:|---|---:|---|"]
    for r in rows:
        L.append(f"| {r['what']} | {r['endpoint']} | {r['a']:.3f} ({r['n'][0]}) | {r['b']:.3f} ({r['n'][1]}) | {r['diff']:+.3f} "
                 f"[{r['lo']:+.3f}, {r['hi']:+.3f}] | "
                 + (f"{r['p_holm']:.4f} | {'yes' if r['significant'] else 'no'} |" if r["tested"] else "– | descriptive |"))
    base = os.path.join(SS, plan["round"], f"{plan['round']}_look")
    json.dump({"round": plan["round"], "rows": rows}, open(base + ".json", "w"), indent=1)
    open(base + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
