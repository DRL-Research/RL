"""Read-out for CZ10 / CZ12 / CZ8 (docs/reports/2026-12-22/2026-12-22-preregistration.md, run 1).

  python scripts/analysis/2026-12-22-zero-control-analyse.py --plan <plan> --look 10

Per layout: C7 / C8 / C9 q_both (all its seeds) - zero control, on two co-primary endpoints: auc_id (mean eval_id
success over the 2k / 4k / 8k / 12k models) and id_12k. One-sided seed bootstrap (ss_confirm.boot), Holm over the two.
Looks are replayed: an endpoint below alpha at a look is significant and keeps that p; the layout stops when both are.
Writes results/SS/<round>/<round>_look<L>.{json,md}; the json's next_shards is what the controller submits next.
"""
import argparse
import json
import os
import sys

import numpy as np

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
sys.path.insert(0, os.path.join(R, "scripts", "nightly"))
from ss_confirm import boot, holm, per_seed  # noqa: E402

CPS = {"auc_id": ["id_s2000", "id_s4000", "id_s8000", "id"], "id_12k": ["id"]}


def values(rnd, arm, seeds, ep):
    per = [per_seed(os.path.join(R, "results/SS", rnd), arm, sp, seeds) for sp in CPS[ep]]
    got = set.intersection(*[set(v) for v in per])
    missing = [s for s in seeds if f"seed_{s}" not in got]
    if missing:
        sys.exit(f"{rnd}/{arm}: seeds without complete results for {ep}: {missing}")
    return [float(np.mean([v[f"seed_{s}"] for v in per])) for s in seeds]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--look", type=int, required=True)
    a = ap.parse_args()
    plan = json.load(open(a.plan))
    assert a.look in plan["looks"], f"--look must be one of {plan['looks']}"
    rnd, cmp_, eps = plan["round"], plan["comparator"], plan["endpoints"]
    maps = {e: values(cmp_["round"], cmp_["arm"], cmp_["seeds"], e) for e in eps}
    st = {e: {"status": "running"} for e in eps}
    for L in [x for x in plan["looks"] if x <= a.look]:
        if all(s["status"] == "significant" for s in st.values()):
            sys.exit(f"{rnd} stopped before look {L}; later looks are not read")
        alpha = plan["alpha_one_sided"][str(L)]
        for e in eps:
            b = values(rnd, "qb_zero", plan["seeds"][:L], e)
            d, lo, hi, p = boot(maps[e], b)
            st[e]["latest"] = {"n": L, "mean": float(np.mean(b)), "diff": d, "lo": lo, "hi": hi, "p": p}
            if st[e]["status"] == "running":
                st[e]["test"] = dict(st[e]["latest"])
        for e, ph in zip(eps, holm([st[e]["test"]["p"] for e in eps])):
            if st[e]["status"] == "running":
                st[e]["test"]["p_holm"] = ph
                if ph < alpha:
                    st[e]["status"] = "significant"
                elif L == plan["looks"][-1]:
                    st[e]["status"] = "not significant"
    nxt = [x for x in plan["looks"] if x > a.look]
    go = bool(nxt) and any(s["status"] == "running" for s in st.values())
    i0, i1 = plan["batches"][str(nxt[0])] if go else (0, -1)
    q = plan["descriptive_qmix"]
    qseeds = [s for s in cmp_["seeds"] if per_seed(os.path.join(R, "results/SS", q["round"]), q["arm"], "id", [s])]
    res = {"round": rnd, "look": a.look, "alpha": plan["alpha_one_sided"][str(a.look)], "endpoints": st,
           "maps_mean": {e: float(np.mean(maps[e])) for e in eps}, "next_look": nxt[0] if go else None,
           "next_shards": list(range(i0, i1 + 1)), "qmix_descriptive": {}}
    lines = [f"# {rnd} ({plan['layout']}): MAPS vs the zero proto-plan control, look n = {a.look}, alpha {res['alpha']}", "",
             "| endpoint | MAPS (n) | control (n) | MAPS − control [95% CI] | p at test | p Holm | status |",
             "|---|---:|---:|---|---:|---:|---|"]
    for e in eps:
        t, v = st[e]["test"], st[e]["latest"]
        lines.append(f"| {e} | {res['maps_mean'][e]:.3f} ({len(maps[e])}) | {v['mean']:.3f} ({v['n']}) | "
                     f"{v['diff']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}] | {t['p']:.4f} (n = {t['n']}) | "
                     f"{t['p_holm']:.4f} | {st[e]['status']} |")
    lines += ["", "Control − tuned QMIX (descriptive, what the training settings add without a proto-plan):", ""]
    for e in eps:
        d, lo, hi, _ = boot(values(rnd, "qb_zero", plan["seeds"][:a.look], e), values(q["round"], q["arm"], qseeds, e))
        res["qmix_descriptive"][e] = {"diff": d, "lo": lo, "hi": hi, "n_qmix": len(qseeds)}
        lines.append(f"- {e}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}] (QMIX n = {len(qseeds)})")
    lines += ["", f"Next look: {res['next_look'] or 'none'}"]
    base = os.path.join(R, "results/SS", rnd, f"{rnd}_look{a.look}")
    json.dump(res, open(base + ".json", "w"), indent=1)
    open(base + ".md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
