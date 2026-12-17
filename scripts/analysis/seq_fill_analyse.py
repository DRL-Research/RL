"""Sequential read-out for the baseline-fill rounds C7f, C8f and C9 (pre-registered 2026-12-16, SS_PLAN).

  python scripts/analysis/seq_fill_analyse.py --plan docs/reports/2026-12-04/ss/C8f.json --look 3

Endpoint: auc_id = per-seed mean eval_id SR over checkpoints 2000/4000/8000/12000 (as C7/C8). Comparator: plan
["comparator"] (C7f/C8f: q_both of C7/C8 on all its seeds; C9: its own q_both, all 10 seeds, run up front).
Sequential rule, replayed from look 3 up to --look: at look L every active arm uses its first L plan seeds and
stopped arms keep the p from their stopping look; Holm over the whole family; an active arm stops as significant
when p_Holm < alpha_one_sided[L]. At the last look an active arm not below the bar is "not significant".
Prints the shard indices of the next batch for the arms still running (sbatch --array list).
Writes results/SS/<round>/<round>_look<L>.{json,md}.
"""
import argparse
import json
import os
import sys

import numpy as np

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
sys.path.insert(0, os.path.join(R, "scripts", "nightly"))
from ss_confirm import boot, holm, per_seed  # noqa: E402


def auc(out, arm, seeds, cps):
    per = {sp: per_seed(out, arm, sp, seeds) for sp in cps}
    common = sorted(set.intersection(*[set(v) for v in per.values()]))
    return {s: float(np.mean([per[sp][s] for sp in cps])) for s in common}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--look", type=int, required=True)
    a = ap.parse_args()
    plan = json.load(open(a.plan))
    looks = [L for L in plan["looks"] if L <= a.look]
    assert looks and looks[-1] == a.look, f"--look must be one of {plan['looks']}"
    out = os.path.join(R, "results/SS", plan["round"])
    cmp_ = plan["comparator"]
    cout = os.path.join(R, "results/SS", cmp_["round"])
    cps = [f"id_s{e}" for e in plan["snapshot_at"]] + ["id"]
    P = auc(cout, cmp_["arm"], cmp_["seeds"], cps)
    if len(P) < len(cmp_["seeds"]):
        sys.exit(f"comparator {cmp_['round']}/{cmp_['arm']}: {len(P)} of {len(cmp_['seeds'])} seeds complete")
    fam = plan["family"]
    state = {b: {"status": "running"} for b in fam}
    for L in looks:
        seeds = plan["seeds"][:L]
        for b in fam:
            if state[b]["status"] != "running":
                continue
            B = auc(out, b, seeds, cps)
            if len(B) < L:
                sys.exit(f"look {L}: {b} has {len(B)} of {L} seeds complete; wait for the batch")
            d, lo, hi, p = boot(list(P.values()), list(B.values()))
            state[b].update(n=L, mean=float(np.mean(list(B.values()))), diff=d, lo=lo, hi=hi, p=p)
        alpha = plan["alpha_one_sided"][str(L)]
        for b, ph in zip(fam, holm([state[b]["p"] for b in fam])):
            state[b]["p_holm"] = ph
            if state[b]["status"] == "running":
                if ph < alpha:
                    state[b].update(status="significant", stopped_at=L)
                elif L == plan["looks"][-1]:
                    state[b]["status"] = "not significant"
    nxt = [L for L in plan["looks"] if L > a.look]
    running = [b for b in fam if state[b]["status"] == "running"]
    next_shards = []
    if nxt and running:
        i0, i1 = plan["batches"][str(nxt[0])]
        next_shards = [i for i in range(i0, i1 + 1) if plan["shards"][i][0][0] in running]
    seeds = plan["seeds"][:a.look]
    lines = [f"# {plan['round']} ({plan['layout']}) — look n={a.look}, alpha {plan['alpha_one_sided'][str(a.look)]}", "",
             f"Comparator: {cmp_['round']} {cmp_['arm']}, auc_id {np.mean(list(P.values())):.3f} (n = {len(P)}). "
             f"Holm over {len(fam)}.", "",
             "| arm | auc_id (n) | 12k eval_id | comparator − arm [95% CI] | p | p Holm | status |",
             "|---|---:|---:|---|---:|---:|---|"]
    for b in fam:
        s = state[b]
        b12 = per_seed(out, b, "id", plan["seeds"][:s["n"]])
        lines.append(f"| {b} | {s['mean']:.3f} ({s['n']}) | {np.mean(list(b12.values())):.3f} | "
                     f"{s['diff']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}] | {s['p']:.4f} | {s['p_holm']:.4f} | "
                     f"{s['status']}{' at n = ' + str(s['stopped_at']) if 'stopped_at' in s else ''} |")
    lines += ["", f"Next look: {nxt[0] if nxt else '—'}; arms still running: {', '.join(running) or 'none'}",
              f"next_shards: {','.join(map(str, next_shards)) or 'none'}"]
    res = {"look_n": a.look, "seeds": seeds, "comparator": {**cmp_, "auc_mean": float(np.mean(list(P.values())))},
           "arms": state, "running": running, "next_look": nxt[0] if nxt else None, "next_shards": next_shards}
    json.dump(res, open(os.path.join(out, f"{plan['round'].lower()}_look{a.look}.json"), "w"), indent=2)
    open(os.path.join(out, f"{plan['round'].lower()}_look{a.look}.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
