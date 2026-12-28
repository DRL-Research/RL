"""Derive the hidden-traffic layout manifests from their base layouts (SCH <- SC, SC4H <- SC4)
and the stochastic-arrival ones (SCR / SCR_J10 / SCR_J20 <- SC, SC4R <- SC4).

Same configs and the same train / eval split membership as the base layout, so results
on SCH are directly comparable with SC; only the layout name, scenario_id prefix and
the paired env seeds (scenario_registry.ScenarioConfig.env_seed of the new id) change.
The env seed fixes the per-episode hidden value h (IntersectionEnv._reset draws it from
the seeded `random` stream), so h is frozen per manifest row.

For the stochastic-arrival layouts (scenario_registry.ARRIVAL_JITTER) every eval manifest is
expanded to JITTER_REPS (10) reps per config (eval_job.py sets jitter_seed = env_seed per row,
so rep r of a config is one frozen jittered episode); train manifests are copied unchanged.

  python scripts/make_hidden_manifests.py            # writes all derived layouts
  python scripts/make_hidden_manifests.py SCR SC4R   # just these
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
# stochastic-arrival layouts: eval manifests get JITTER_REPS reps per config
JITTER_BASES = {"SCR": "SC", "SC4R": "SC4", "SCR_J10": "SC", "SCR_J20": "SC",
                # hidden-intention layouts (E6): 10 route draws per config, like the jitter layouts
                "SCI": "SC", "SCIS": "SC", "SCHI": "SC", "SC6R": "SC6",
                # many-car jittered layouts (scenario search 2026-12-04)
                "SC8R": "SC8", "SC10R": "SC10", "SC12R": "SC12",
                # double-intersection jittered layouts (second geometry, 2026-12-17)
                "DI8R": "DI8", "DI10R": "DI10", "DI12R": "DI12", "GR12R": "GR12"}
# wide-clip copies (scenario_registry.WIDE_BASES): same rows as the base, renamed
WIDE = {b + "W": b for b in ["SC", "SCH", "SCR", "SC4", "SC4H", "SC4R", "SC6", "SC6R", "SC8R", "SC10R", "SC12R", "SC8", "SC10", "SC12",
                             "DI8R", "DI10R", "DI12R", "DI8", "DI10", "DI12", "GR12R", "GR12"]}
JITTER_REPS = 10


def env_seed(scenario_id: str, rep: int) -> int:   # == ScenarioConfig.env_seed
    return (zlib.crc32(scenario_id.encode()) % 10_000_000) * 10 + int(rep)


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


def expand_reps(df: pd.DataFrame, reps: int) -> pd.DataFrame:
    """Each config (in first-appearance order) with reps 0..reps-1 (at least its existing reps)."""
    n = max(reps, int(df["rep"].max()) + 1)
    if n > 10:
        raise ValueError("env_seed = crc*10 + rep only supports rep < 10")
    cfg = df.drop_duplicates("scenario_id", keep="first")
    out = cfg.loc[cfg.index.repeat(n)].reset_index(drop=True)
    out["rep"] = list(range(n)) * len(cfg)
    return out[list(df.columns)]   # env_seed is recomputed by the caller


def build(new: str, base: str, reps: int = 0):
    src, dst = os.path.join(_REPO, "eval_manifests", base), os.path.join(_REPO, "eval_manifests", new)
    os.makedirs(dst, exist_ok=True)
    for p in sorted(glob.glob(os.path.join(src, "*.csv"))):
        df = pd.read_csv(p)
        df["layout"] = new
        df["scenario_id"] = df["scenario_id"].str.replace(f"^{base}:", f"{new}:", regex=True)
        if reps and "rep" in df and "env_seed" in df:
            df = expand_reps(df, reps)
        if "env_seed" in df:
            df["env_seed"] = [env_seed(s, r) for s, r in zip(df["scenario_id"], df["rep"])]
        df.to_csv(os.path.join(dst, os.path.basename(p)), index=False)
    idx = json.load(open(os.path.join(src, "INDEX.json")))
    idx["layout"] = new
    idx["derived_from"] = base
    if reps:
        idx["reps"] = max(reps, int(idx.get("reps", 1)))
    for name, sp in idx.get("splits", {}).items():
        tr, ev = os.path.join(dst, f"{name}_train.csv"), os.path.join(dst, f"eval_{name}.csv")
        if name == "id":
            tr = os.path.join(dst, "id_train.csv")
        if os.path.exists(tr) and "sha256_train" in sp:
            sp["sha256_train"] = sha(tr)
        if os.path.exists(ev) and "sha256_eval" in sp:
            sp["sha256_eval"] = sha(ev)
        if reps and os.path.exists(ev) and "n_eval_episodes" in sp:
            sp["n_eval_episodes"] = int(len(pd.read_csv(ev)))
    json.dump(idx, open(os.path.join(dst, "INDEX.json"), "w"), indent=2)
    for extra in ("pool_build.json",):
        if os.path.exists(os.path.join(src, extra)):
            shutil.copy(os.path.join(src, extra), os.path.join(dst, extra))
    print("wrote", dst)


if __name__ == "__main__":
    for new in (sys.argv[1:] or [*BASES, *JITTER_BASES]):
        if new in WIDE:
            build(new, WIDE[new])
        elif new in JITTER_BASES:
            build(new, JITTER_BASES[new], reps=JITTER_REPS)
        else:
            build(new, BASES[new])
