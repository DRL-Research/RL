"""Derive the hidden-traffic layout manifests from their base layouts (SCH <- SC, SC4H <- SC4).

Same configs and the same train / eval split membership as the base layout, so results
on SCH are directly comparable with SC; only the layout name, scenario_id prefix and
the paired env seeds (scenario_registry.ScenarioConfig.env_seed of the new id) change.
The env seed fixes the per-episode hidden value h (IntersectionEnv._reset draws it from
the seeded `random` stream), so h is frozen per manifest row.

  python scripts/make_hidden_manifests.py            # writes eval_manifests/SCH and SC4H
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import sys
import zlib

import pandas as pd

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
BASES = {"SCH": "SC", "SC4H": "SC4"}


def env_seed(scenario_id: str, rep: int) -> int:   # == ScenarioConfig.env_seed
    return (zlib.crc32(scenario_id.encode()) % 10_000_000) * 10 + int(rep)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def build(new: str, base: str):
    src, dst = os.path.join(_REPO, "eval_manifests", base), os.path.join(_REPO, "eval_manifests", new)
    os.makedirs(dst, exist_ok=True)
    for p in sorted(glob.glob(os.path.join(src, "*.csv"))):
        df = pd.read_csv(p)
        df["layout"] = new
        df["scenario_id"] = df["scenario_id"].str.replace(f"^{base}:", f"{new}:", regex=True)
        if "env_seed" in df:
            df["env_seed"] = [env_seed(s, r) for s, r in zip(df["scenario_id"], df["rep"])]
        df.to_csv(os.path.join(dst, os.path.basename(p)), index=False)
    idx = json.load(open(os.path.join(src, "INDEX.json")))
    idx["layout"] = new
    idx["derived_from"] = base
    for name, sp in idx.get("splits", {}).items():
        tr, ev = os.path.join(dst, f"{name}_train.csv"), os.path.join(dst, f"eval_{name}.csv")
        if name == "id":
            tr = os.path.join(dst, "id_train.csv")
        if os.path.exists(tr) and "sha256_train" in sp:
            sp["sha256_train"] = sha(tr)
        if os.path.exists(ev) and "sha256_eval" in sp:
            sp["sha256_eval"] = sha(ev)
    json.dump(idx, open(os.path.join(dst, "INDEX.json"), "w"), indent=2)
    for extra in ("pool_build.json",):
        if os.path.exists(os.path.join(src, extra)):
            shutil.copy(os.path.join(src, extra), os.path.join(dst, extra))
    print("wrote", dst)


if __name__ == "__main__":
    for new in (sys.argv[1:] or BASES):
        build(new, BASES[new])
