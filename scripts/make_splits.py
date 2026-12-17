"""
Generate the frozen split manifests for protocol v1 (runbook §1.4).

Run once; the manifests are committed and never regenerated under the same
protocol version (re-running with the same --seed reproduces them bit-for-bit).

  python scripts/make_splits.py --seed 20261127 --out eval_manifests

Splits written per layout ("S", and "SC" = conflict pool; --layouts S,SC):
  id         80/20 config-level, stratified by turn combination. Rotations of one
             base may sit on both sides → this is the IN-DISTRIBUTION split.
  lobo_f{k}  leave-bases-out: 6 folds of 3 base templates each; all 4 rotations
             of a base stay together, so test templates are never seen in training.
  loto_f{k}  leave-turn-combination-out, 4 folds of whole turn classes
             (S: hand-chosen LOTO_FOLDS_S; other layouts: greedy size-balanced).
  loro_r{r}  leave-one-rotation-out.
For every split: <split>_train.csv (configs to sample during training) and
eval_<split>.csv (test configs × reps with paired env seeds).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from collections import defaultdict

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import pandas as pd

from src.experiment.scenario_registry import list_configs, n_rotations

# Turn-class folds for S, chosen to balance size (configs): 32 / 16 / 12 / 12.
LOTO_FOLDS_S = [["SSS"], ["RRR"], ["LRS", "RSS"], ["LLL", "LLR", "LRR"]]
N_LOBO_FOLDS = 6
N_LOTO_FOLDS = 4


def _balanced_loto_folds(cfgs, n_folds: int = N_LOTO_FOLDS) -> list:
    """Whole turn classes into n_folds folds, greedily balanced by #configs
    (largest class first into the currently smallest fold; ties by name)."""
    sizes = defaultdict(int)
    for c in cfgs:
        sizes[c.turn_combo] += 1
    folds, load = [[] for _ in range(n_folds)], [0] * n_folds
    for combo in sorted(sizes, key=lambda k: (-sizes[k], k)):
        f = min(range(n_folds), key=lambda i: (load[i], i))
        folds[f].append(combo)
        load[f] += sizes[combo]
    return [sorted(f) for f in folds if f]


def _write(df: pd.DataFrame, path: str) -> str:
    df.to_csv(path, index=False)
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def _eval_rows(cfgs, reps: int) -> pd.DataFrame:
    rows = []
    for c in cfgs:
        for rep in range(reps):
            r = c.as_row()
            r.update(rep=rep, env_seed=c.env_seed(rep))
            rows.append(r)
    return pd.DataFrame(rows)


def make_layout(layout: str, seed: int, reps: int, out_dir: str) -> dict:
    rng = random.Random(seed)
    cfgs = list_configs(layout)
    os.makedirs(out_dir, exist_ok=True)
    splits: dict[str, tuple[list, list]] = {}

    # id: stratified 80/20 by turn combination.
    by_combo = defaultdict(list)
    for c in cfgs:
        by_combo[c.turn_combo].append(c)
    id_train, id_test = [], []
    if n_rotations(layout) == 2:
        # Double intersection: every base has its own turn combo and only 2 variants, so the
        # per-combo rule would hold out half the configs. Instead hold out one variant of a
        # quarter of the bases (16 of 64 configs, as the 4-rotation many-car layouts).
        bases_sorted = sorted({c.base_idx for c in cfgs})
        rng.shuffle(bases_sorted)
        test_bases = set(bases_sorted[: len(cfgs) // 4])
        for b in sorted({c.base_idx for c in cfgs}):
            group = sorted((c for c in cfgs if c.base_idx == b), key=lambda c: c.scenario_id)
            if b in test_bases:
                k = rng.randrange(len(group))
                id_test.append(group[k])
                id_train += [c for j, c in enumerate(group) if j != k]
            else:
                id_train += group
    else:
        for combo in sorted(by_combo):
            group = sorted(by_combo[combo], key=lambda c: c.scenario_id)
            rng.shuffle(group)
            n_test = max(1, round(0.2 * len(group)))
            id_test += group[:n_test]
            id_train += group[n_test:]
    splits["id"] = (id_train, id_test)

    # lobo: group folds over base templates, greedily balanced by turn combo.
    bases = sorted({c.base_idx for c in cfgs})
    base_combo = {c.base_idx: c.turn_combo for c in cfgs}
    ordered = sorted(bases, key=lambda b: (base_combo[b], rng.random()))
    folds = [[] for _ in range(N_LOBO_FOLDS)]
    for i, b in enumerate(ordered):
        folds[i % N_LOBO_FOLDS].append(b)
    for k, fold in enumerate(folds):
        test = [c for c in cfgs if c.base_idx in fold]
        train = [c for c in cfgs if c.base_idx not in fold]
        splits[f"lobo_f{k}"] = (train, test)

    if True:  # (was S-only; S keeps its hand-chosen folds, other layouts get balanced ones)
        loto = LOTO_FOLDS_S if layout == "S" else _balanced_loto_folds(cfgs)
        for k, classes in enumerate(loto):
            test = [c for c in cfgs if c.turn_combo in classes]
            train = [c for c in cfgs if c.turn_combo not in classes]
            splits[f"loto_f{k}"] = (train, test)
        for r in sorted({c.rotation for c in cfgs}):   # 4 rotations; 2 on the double intersection
            test = [c for c in cfgs if c.rotation == r]
            train = [c for c in cfgs if c.rotation != r]
            splits[f"loro_r{r}"] = (train, test)

    index = {"layout": layout, "seed": seed, "reps": reps, "n_configs": len(cfgs), "splits": {}}
    pd.DataFrame([c.as_row() for c in cfgs]).to_csv(os.path.join(out_dir, "configs.csv"), index=False)
    for name, (train, test) in splits.items():
        assert not ({c.scenario_id for c in train} & {c.scenario_id for c in test}), name
        h_train = _write(pd.DataFrame([c.as_row() for c in train]), os.path.join(out_dir, f"{name}_train.csv"))
        h_eval = _write(_eval_rows(test, reps), os.path.join(out_dir, f"eval_{name}.csv"))
        index["splits"][name] = {
            "n_train_configs": len(train), "n_test_configs": len(test),
            "n_eval_episodes": len(test) * reps,
            "test_turn_combos": sorted({c.turn_combo for c in test}),
            "sha256_train": h_train, "sha256_eval": h_eval,
        }
    # Full-pool eval (every config × reps) — the paper's Table 1 protocol.
    index["splits"]["all"] = {"n_eval_episodes": len(cfgs) * reps,
                              "sha256_eval": _write(_eval_rows(cfgs, reps), os.path.join(out_dir, "eval_all.csv"))}
    with open(os.path.join(out_dir, "INDEX.json"), "w") as f:
        json.dump(index, f, indent=2)
    return index


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=20261127)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--layouts", default="S")
    p.add_argument("--out", default=os.path.join(_REPO, "eval_manifests"))
    a = p.parse_args()
    for layout in a.layouts.split(","):
        idx = make_layout(layout, a.seed, a.reps, os.path.join(a.out, layout))
        for name, s in idx["splits"].items():
            print(f"{layout} {name:10s} {s}")


if __name__ == "__main__":
    main()
