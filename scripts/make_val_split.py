"""Carve a validation split out of a layout's id_train (for hyperparameter selection).

  python scripts/make_val_split.py --layout SC --seed 20261128

Writes eval_manifests/<L>/tune_train.csv (train configs for tuning runs) and
eval_manifests/<L>/eval_val.csv (the held-out configs x reps, rows copied from eval_all.csv,
so env seeds are the frozen ones). Stratified by turn_combo: 1/3 of each combo's id_train
configs (at least 1) go to validation. The id test configs are never touched, so selection
on eval_val leaves eval_id clean for the final comparison.
"""
import argparse, hashlib, json, os
import numpy as np
import pandas as pd

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
if R not in sys.path:
    sys.path.insert(0, R)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layout", default="SC")
    p.add_argument("--seed", type=int, default=20261128)
    a = p.parse_args()
    d = os.path.join(R, "eval_manifests", a.layout)
    tr = pd.read_csv(os.path.join(d, "id_train.csv"))
    rng = np.random.default_rng(a.seed)
    val_ids = []
    from src.experiment.scenario_registry import n_rotations
    if n_rotations(a.layout) == 2:
        # double intersection (a turn combo per base, 2 variants): the per-combo rule would take
        # every config; take a third of id_train at random instead (16 of 48, as SC10 / SC12).
        ids = sorted(tr["scenario_id"])
        val_ids = list(rng.choice(ids, size=len(ids) // 3, replace=False))
    else:
        for combo, g in sorted(tr.groupby("turn_combo")):
            ids = sorted(g["scenario_id"])
            k = max(1, len(ids) // 3)
            val_ids += list(rng.choice(ids, size=k, replace=False))
    val_ids = set(val_ids)
    tune = tr[~tr["scenario_id"].isin(val_ids)]
    ev = pd.read_csv(os.path.join(d, "eval_all.csv"))
    val = ev[ev["scenario_id"].isin(val_ids)]
    tp, vp = os.path.join(d, "tune_train.csv"), os.path.join(d, "eval_val.csv")
    tune.to_csv(tp, index=False)
    val.to_csv(vp, index=False)
    idx_path = os.path.join(d, "INDEX.json")
    idx = json.load(open(idx_path))
    idx.setdefault("derived", {})["tune"] = {
        "from": "id_train", "seed": a.seed, "n_train_configs": len(tune),
        "n_val_configs": len(val_ids), "n_eval_episodes": len(val),
        "sha256_train": sha(tp), "sha256_eval": sha(vp)}
    json.dump(idx, open(idx_path, "w"), indent=2)
    print(f"tune_train {len(tune)} configs, eval_val {len(val_ids)} configs / {len(val)} episodes")


if __name__ == "__main__":
    main()
