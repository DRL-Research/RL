"""Many-car jittered wide layouts (scenario search 2026-12-04): SC8 / SC10 / SC12 families.

SC<N>   : N controlled, 0 background, conflict pool from scripts/build_conflict_pool_n.py
SC<N>R  : + every car's arrival jittered U[-40, +30] m (like SC6R)
SC<N>RW : SC<N>R with the +-200 m / +-30 m/s observation clip (the experiment layout)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pandas as pd
import pytest

from src.experiment import scenario_registry as reg

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
NS = (8, 10, 12)
MIN_BASES = 12


def _man(layout, name):
    return os.path.join(_REPO, "eval_manifests", layout, name)


@pytest.mark.parametrize("n", NS)
def test_registration(n):
    for suf in ("", "R", "RW"):
        lay = f"SC{n}{suf}"
        assert reg.scenario_set_for_layout(lay) == f"{n}_cars_conflict"
        assert reg.LAYOUT_CARS[lay] == (n, 0, n)
        assert reg.LAYOUTS[lay][1] is reg.LAYOUTS[f"SC{n}"][1]
    assert f"SC{n}" not in reg.ARRIVAL_JITTER
    assert reg.ARRIVAL_JITTER[f"SC{n}R"] == reg.ARRIVAL_JITTER[f"SC{n}RW"] == reg.ARRIVAL_JITTER["SC6R"]
    assert reg.base_layout(f"SC{n}RW") == f"SC{n}R"
    assert f"SC{n}RW" in reg.WIDE200 and f"SC{n}R" not in reg.WIDE200
    assert len(reg.LAYOUTS[f"SC{n}"][1]) >= MIN_BASES


@pytest.mark.parametrize("n", NS)
def test_env_vars(n):
    assert reg.layout_env_vars(f"SC{n}RW") == {"MAPS_N_CTRL": str(n), "MAPS_N_SLOTS": str(n),
                                               "MAPS_POS_RANGE": "200", "MAPS_VEL_RANGE": "30"}
    assert reg.layout_env_vars(f"SC{n}R") == {"MAPS_N_CTRL": str(n), "MAPS_N_SLOTS": str(n)}
    reg.check_env_n_ctrl(f"SC{n}RW", {"MAPS_N_CTRL": str(n), "MAPS_N_SLOTS": str(n)})
    with pytest.raises(RuntimeError):
        reg.check_env_n_ctrl(f"SC{n}RW", {"MAPS_N_CTRL": "6", "MAPS_N_SLOTS": "6"})


def test_existing_layouts_unchanged():
    """Adding the many-car family must not change any earlier layout."""
    assert reg.WIDE_BASES[:8] == ["SC", "SCH", "SCR", "SC4", "SC4H", "SC4R", "SC6", "SC6R"]
    assert reg.layout_env_vars("SC6RW") == {"MAPS_N_CTRL": "6", "MAPS_N_SLOTS": "6",
                                            "MAPS_POS_RANGE": "200", "MAPS_VEL_RANGE": "30"}
    assert reg.layout_env_vars("SC") == {"MAPS_N_CTRL": "3", "MAPS_N_SLOTS": "5"}
    assert reg.LAYOUT_CARS["SC6R"] == (6, 0, 6) and reg.LAYOUT_CARS["SC4W"] == (4, 2, 6)
    assert list(reg.LAYOUTS)[:5] == ["S", "SC", "SC4", "SC6", "SCH"]
    assert len(reg.list_configs("SC6")) == 80 and len(reg.list_configs("SC")) == 72


@pytest.mark.parametrize("n", NS)
@pytest.mark.parametrize("suf", ("", "R", "RW"))
def test_manifests(n, suf):
    lay = f"SC{n}{suf}"
    ids = reg.by_id(lay)
    jitter = lay in reg.ARRIVAL_JITTER
    for name in ("configs.csv", "id_train.csv", "tune_train.csv", "eval_val.csv", "eval_id.csv", "eval_all.csv"):
        df = pd.read_csv(_man(lay, name))
        assert set(df["layout"]) == {lay}, name
        for r in df.itertuples(index=False):
            c = ids[r.scenario_id]
            assert c.scenario_index == r.scenario_index and c.turns == r.turns
            if hasattr(r, "env_seed"):
                assert r.env_seed == c.env_seed(int(r.rep))
        if name.startswith("eval_"):
            reps = df.groupby("scenario_id")["rep"].nunique()
            assert set(reps) == {10 if jitter else 5}, name
    all_ids = set(pd.read_csv(_man(lay, "configs.csv"))["scenario_id"])
    assert all_ids == set(ids) and len(all_ids) == 4 * len(reg.LAYOUTS[lay][1])
    tune = set(pd.read_csv(_man(lay, "tune_train.csv"))["scenario_id"])
    val = set(pd.read_csv(_man(lay, "eval_val.csv"))["scenario_id"])
    idtr = set(pd.read_csv(_man(lay, "id_train.csv"))["scenario_id"])
    eid = set(pd.read_csv(_man(lay, "eval_id.csv"))["scenario_id"])
    assert not (tune & val) and not (idtr & eid) and not (val & eid)
    assert tune | val == idtr and idtr | eid == all_ids
    assert json.load(open(_man(lay, "INDEX.json")))["layout"] == lay


_ENV_CHECK = r"""
import json, random, sys
import numpy as np
from src.baseline.common import BaselineEnv, env_config_for_layout, run_episode
from src.experiment.scenario_registry import list_configs, scenario_set_for_layout
lay = sys.argv[1]
env = BaselineEnv(env_config_for_layout(lay))
inner = env.inner
inner.config["scenario_set"] = scenario_set_for_layout(lay)
out = []
for c in list_configs(lay)[::7]:
    inner.config["force_scenario_index"] = c.scenario_index
    inner.config["jitter_seed"] = c.env_seed(0)
    random.seed(0); np.random.seed(0)
    env.highway_env.reset()
    pos = np.array([v.position for v in inner.controlled_vehicles])
    d = min(np.linalg.norm(pos[i] - pos[j]) for i in range(len(pos)) for j in range(i))
    gs, ctrl, _ = env.views()
    _, _, steps, crashed, _, _, info = run_episode(env, lambda g, c, a: [1] * len(c))
    out.append({"n": len(pos), "min_gap": float(d), "max_r": float(np.abs(pos).max()),
                "max_abs_obs": float(np.abs(gs).max()), "gs_len": int(len(gs)), "ctrl": list(ctrl.shape),
                "idx": info["scenario_index"], "want": c.scenario_index, "steps": steps,
                "jitter": len(inner.last_jitter or [])})
print(json.dumps(out))
"""


@pytest.mark.parametrize("n", NS)
def test_env_places_all_cars(n):
    """N cars placed >= 10 m apart inside the +-200 m clip; episodes terminate; views have N slots."""
    lay = f"SC{n}RW"
    env = dict(os.environ, **reg.layout_env_vars(lay))
    r = subprocess.run([sys.executable, "-c", _ENV_CHECK, lay], cwd=_REPO, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    rows = json.loads(r.stdout.strip().splitlines()[-1])
    assert rows
    for row in rows:
        assert row["n"] == n and row["jitter"] == n and row["idx"] == row["want"]
        assert row["min_gap"] >= 10.0 - 1e-6
        assert row["max_r"] < 200.0 and row["max_abs_obs"] < 1.0
        assert row["gs_len"] == 5 * n and row["ctrl"] == [n, 4]
        assert 1 <= row["steps"] <= 60
