"""R13hp: draw the random hyperparameter configs and write the plan (pre-registered 2026-12-14).

Run once, before any R13hp job:  python scripts/analysis/r13hp_draw.py
Deterministic: the same draw seed always gives the same plan, so anyone can re-derive it.

Sampling rule: K configs; for each config every knob below is drawn independently and uniformly
from its listed values with numpy.random.default_rng(DRAW_SEED). Both methods get the SAME K draws
(paired by config). Method-specific flags are fixed (MAPS-only knobs stay at the C4/C7 values, so
MAPS gets no extra tuning freedom). Each (config, method) runs on SEEDS.
"""
import json
import os

import numpy as np

DRAW_SEED = 20261214
K = 12
SEEDS = [200, 201]
SPACE = {   # knob -> values; shared knobs that both maps_q and qmix accept (scripts/training/train_baseline.py)
    "--lr": [0.00025, 0.0005, 0.00075, 0.001],
    "--target-update-episodes": [20, 50, 100, 150, 200],
    "--hidden": ["128,128", "256,256"],
    "--eps-decay-episodes": [250, 450, 1000],
    "--gamma": [0.98, 0.99],
    "--q-batch": [128, 256],
    "--updates-per-episode": [1, 2, 4],
    "--mixer-embed": [32, 64],
}
FIXED = {
    "qb": "--method maps_q --own-obs egof --master-canon --master-arch attn --per-agent-z --embedding-size 8 "
          "--mixer qmix --master-aux 1.0 --aux-target both",
    "qx": "--method qmix --own-obs egof",
}


def draw():
    rng = np.random.default_rng(DRAW_SEED)
    cfgs = []
    for _ in range(K):
        cfgs.append({k: v[int(rng.integers(len(v)))] for k, v in SPACE.items()})
    return cfgs


def main():
    cfgs = draw()
    arms, shards = {}, []
    for i, c in enumerate(cfgs):
        knobs = " ".join(f"{k} {v}" for k, v in c.items())
        for m in ("qb", "qx"):
            arms[f"hp{i:02d}_{m}"] = f"{FIXED[m]} {knobs}"
    for s in SEEDS:
        for i in range(K):
            shards.append([[f"hp{i:02d}_qb", s], [f"hp{i:02d}_qx", s]])
    plan = {
        "round": "R13hp",
        "layout": "SC10RW",
        "seeds": SEEDS,
        "episodes": 12000,
        "train_split": "id",
        "evals": "id,all,val",
        "arms": arms,
        "configs": cfgs,
        "sampling": {"draw_seed": DRAW_SEED, "K": K, "space": SPACE, "fixed": FIXED,
                     "rule": "each knob drawn independently and uniformly from its values, numpy default_rng(draw_seed); "
                             "same K draws for both methods; scripts/analysis/r13hp_draw.py"},
        "endpoint": {
            "primary": "per config c: d_c = mean eval_id SR over seeds 200-201 (q_both) - same (QMIX); "
                       "statistic mean_c d_c over the 12 configs; one-sided bootstrap over configs (10000 resamples), "
                       "p = P(resampled mean <= 0); fixed n, no interim look, alpha 0.025",
            "secondary_descriptive": "same contrast on eval_all and eval_val; per-run fraction with eval_id SR < 0.80; "
                                     "median and IQM of run-level eval_id SR; training arrival_rate_avg_pct; "
                                     "best config per method. No test, no claim.",
        },
        "machines": "BGU cluster, AMD EPYC 7702P cpu128 nodes only (--constraint=cpu128), no time limit, 4 CPUs per task",
        "note": "Pre-registered 2026-12-14 (SS_PLAN, R13hp) before any R13hp job. Question: expected SC10RW performance under "
                "random tuning from one shared space (robustness to hyperparameters), q_both vs QMIX. Motivated by the R12sym "
                "screen (exploratory: mean val 0.893 vs 0.785 over 13 configs each), which is disclosed; R12sym is not re-read. "
                "Fresh seeds 200-201; 24 shards of 2 jobs (one config, both methods, one seed).",
        "shards": shards,
    }
    path = os.path.join(os.path.dirname(__file__), "..", "..", "docs/reports/2026-12-04/ss/R13hp.json")
    json.dump(plan, open(path, "w"), indent=1)
    for i, c in enumerate(cfgs):
        print(f"hp{i:02d}", c)
    print(len(arms), "arms,", len(shards), "shards,", sum(len(s) for s in shards), "jobs")


if __name__ == "__main__":
    main()
