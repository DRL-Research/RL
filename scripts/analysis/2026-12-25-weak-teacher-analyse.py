"""Read-out of WT12 (docs/reports/2026-12-25/2026-12-25-preregistration-review-rounds.md).

  python scripts/evaluation/2026-12-25-weak-scheduler.py --layout SC12RW --p 0.2 --mode fixed --draw-list <seeds> --workers 4
  python scripts/analysis/2026-12-25-weak-teacher-analyse.py --plan docs/reports/2026-12-25/2026-12-25-WT12.json

Seed s of both arms learned from the teacher with mistake table s, so every comparison is paired by seed. One-sided bootstrap of the
paired differences and paired t-test, each with Holm over the two tests; significant only if both are below alpha.
"""
import argparse
import importlib.util
import json
import os

import numpy as np
from scipy.stats import ttest_1samp

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("r2", os.path.join(HERE, "2026-12-23-round2-analyse.py"))
r2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    plan = json.load(open(ap.parse_args().plan))
    seeds = plan["seeds"]
    t = json.load(open(os.path.join(r2.SS, "..", "weak_scheduler", plan["layout"], "eval_id", "summary.json")))["fixed_h4_p0.2"]["per_draw"]
    arm = {a: np.asarray(r2.zc.values(plan["round"], a, seeds, "id_12k")) for a in plan["arms"]}
    maps, copy, teacher = arm["maps_weak"], arm["copy_weak"], np.array([t[str(s)] for s in seeds])
    rows = []
    for name, d in (("MAPS − its own weak teacher", maps - teacher), ("MAPS − copying the weak teacher", maps - copy)):
        b = np.random.default_rng(0).choice(d, (100_000, len(d))).mean(1)
        rows.append({"what": name, "diff": float(d.mean()), "lo": float(np.quantile(b, .025)), "hi": float(np.quantile(b, .975)),
                     "p": float((1 + (b <= 0).sum()) / (1 + len(b))), "p_t": float(ttest_1samp(d, 0, alternative="greater").pvalue)})
    for r, h, w in zip(rows, r2.zc.holm([r["p"] for r in rows]), r2.zc.holm([r["p_t"] for r in rows])):
        r.update(p_holm=float(h), p_t_holm=float(w), significant=bool(max(h, w) < plan["alpha_one_sided"]))
    res = {"round": plan["round"], "success": {"maps_weak": maps.tolist(), "copy_weak": copy.tolist(), "teacher": teacher.tolist()}, "rows": rows}
    lines = [f"# {plan['round']}: final success {maps.mean():.3f} MAPS, {copy.mean():.3f} copy, {teacher.mean():.3f} teacher ({len(seeds)} seeds)", "",
             "| test | difference [95% CI] | p Holm, bootstrap | p Holm, paired t | significant? |", "|---|---|---:|---:|---|"]
    lines += [f"| {r['what']} | {r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] | {r['p_holm']:.4f} | {r['p_t_holm']:.4f} | "
              f"{'yes' if r['significant'] else 'no'} |" for r in rows]
    base = os.path.join(r2.SS, plan["round"], f"{plan['round']}_look")
    json.dump(res, open(base + ".json", "w"), indent=1)
    open(base + ".md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
