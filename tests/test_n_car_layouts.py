"""
Layouts SC4 (4 controlled + 2 background) and SC6 (6 controlled, no background).

  * harness constants: MAPS_N_CTRL / MAPS_N_SLOTS unset -> 3 / 5 / GLOBAL_DIM 25
    (today's SC behaviour); 4 -> 6 / 30; 6 -> 6 / 30;
  * SC env configs built through env_config_from_args are unchanged (exp5);
  * layout / env-var mismatches raise;
  * SC4 / SC6 registries: 4 rotations per template, right car counts, manifests
    match INDEX.json; one registered config per layout plays with N cars,
    always-go fails and the recorded best plan succeeds (subprocess with the env vars).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pandas as pd
import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)


def _py(code: str, **env_vars) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("MAPS_N_")}
    env.update(env_vars)
    return subprocess.check_output([sys.executable, "-c", code], cwd=_REPO, env=env, text=True,
                                   stderr=subprocess.STDOUT)


CONSTS = "import src.baseline.common as c; print(c.N_CTRL, c.N_SLOTS, c.GLOBAL_DIM)"


def test_defaults_are_sc():
    assert _py(CONSTS).strip().splitlines()[-1] == "3 5 25"


@pytest.mark.parametrize("n,slots,out", [("4", None, "4 6 30"), ("6", None, "6 6 30"), ("4", "6", "4 6 30"),
                                         ("3", "5", "3 5 25")])
def test_env_vars(n, slots, out):
    kw = {"MAPS_N_CTRL": n}
    if slots:
        kw["MAPS_N_SLOTS"] = slots
    assert _py(CONSTS, **kw).strip().splitlines()[-1] == out


def test_layout_env_vars():
    from src.experiment.scenario_registry import layout_env_vars
    assert layout_env_vars("SC") == {"MAPS_N_CTRL": "3", "MAPS_N_SLOTS": "5"}
    assert layout_env_vars("S") == {"MAPS_N_CTRL": "3", "MAPS_N_SLOTS": "5"}
    assert layout_env_vars("SC4") == {"MAPS_N_CTRL": "4", "MAPS_N_SLOTS": "6"}
    assert layout_env_vars("SC6") == {"MAPS_N_CTRL": "6", "MAPS_N_SLOTS": "6"}


def test_sc_env_config_unchanged():
    from src.baseline.common import env_config_from_args
    from src.experiment import scenarios_config as sc
    from src.experiment.scenario_registry import apply_train_manifest
    man = os.path.join(_REPO, "eval_manifests", "SC", "id_train.csv")
    want = apply_train_manifest(sc.make_env_config_exp5(), man)
    assert env_config_from_args({}, man) == want
    assert env_config_from_args({}) == sc.make_env_config_exp5()


def test_mismatch_raises():
    from src.baseline.common import env_config_from_args
    from src.experiment.scenario_registry import check_env_n_ctrl
    with pytest.raises(RuntimeError, match="MAPS_N_CTRL"):
        env_config_from_args({}, os.path.join(_REPO, "eval_manifests", "SC4", "id_train.csv"))
    with pytest.raises(RuntimeError):
        check_env_n_ctrl("SC6", {"MAPS_N_CTRL": "4", "MAPS_N_SLOTS": "6"})
    check_env_n_ctrl("SC6", {"MAPS_N_CTRL": "6"})
    check_env_n_ctrl("SC", {})


@pytest.mark.parametrize("layout,n_ctrl,n_bg", [("SC4", 4, 2), ("SC6", 6, 0)])
def test_registry_and_manifests(layout, n_ctrl, n_bg):
    from src.experiment.scenario_registry import list_configs, scenario_set_for_layout
    cfgs = list_configs(layout)
    assert len(cfgs) >= 4 * 12 and len(cfgs) % 4 == 0
    assert {c.n_controlled for c in cfgs} == {n_ctrl} and {c.n_background for c in cfgs} == {n_bg}
    assert all(c.scenario_id.startswith(layout + ":") for c in cfgs)
    assert scenario_set_for_layout(layout) == {"SC4": "4_cars_conflict", "SC6": "6_cars_conflict"}[layout]
    d = os.path.join(_REPO, "eval_manifests", layout)
    got = pd.DataFrame([c.as_row() for c in cfgs])
    pd.testing.assert_frame_equal(got, pd.read_csv(os.path.join(d, "configs.csv")), check_dtype=False)
    idx = json.load(open(os.path.join(d, "INDEX.json")))
    tr, ev = pd.read_csv(os.path.join(d, "id_train.csv")), pd.read_csv(os.path.join(d, "eval_id.csv"))
    assert idx["splits"]["id"]["n_train_configs"] == len(tr)
    assert idx["splits"]["id"]["n_eval_episodes"] == len(ev)
    assert not set(tr["scenario_id"]) & set(ev["scenario_id"])
    tune, val = pd.read_csv(os.path.join(d, "tune_train.csv")), pd.read_csv(os.path.join(d, "eval_val.csv"))
    assert set(tune["scenario_id"]) | set(val["scenario_id"]) == set(tr["scenario_id"])
    assert not set(tune["scenario_id"]) & set(val["scenario_id"])
    assert list(ev.columns) == list(pd.read_csv(os.path.join(_REPO, "eval_manifests", "SC", "eval_id.csv")).columns)


PLAY = r"""
import json, random, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
sys.path.insert(0, "scripts")
from src.baseline.common import BaselineEnv, env_config_for_layout, run_episode, N_CTRL
from src.experiment.scenario_registry import list_configs
L = sys.argv[1]
rec = {r["base_idx"]: r for r in json.load(open(f"eval_manifests/{L}/pool_build.json"))["templates"]}
env = BaselineEnv(env_config_for_layout(L))
inner = env.inner
out = []
for c in [list_configs(L)[0], list_configs(L)[-1]]:
    plan = rec[c.base_idx]["per_rotation"]["r%d" % (c.rotation % 2)]["best_plan"]
    res = []
    for pol in ("go", "plan"):
        inner.config["force_scenario_index"] = c.scenario_index
        random.seed(c.env_seed(0)); np.random.seed(c.env_seed(0))
        t = [0]
        def act(g, cc, a):
            t[0] += 1
            assert len(g) == {4: 30, 6: 30}[N_CTRL] and cc.shape == (N_CTRL, 4)
            return [1] * N_CTRL if pol == "go" else [0 if t[0] <= k else 1 for k in plan]
        r = run_episode(env, act)
        assert r[6]["scenario_index"] == c.scenario_index
        res.append((len(inner.controlled_vehicles), r[6]["arrived"], bool(r[3]), r[6]["static_placed"]))
    out.append(res)
print(json.dumps(out))
"""


@pytest.mark.parametrize("layout,n_ctrl,n_bg", [("SC4", 4, 2), ("SC6", 6, 0)])
def test_env_plays_n_cars(layout, n_ctrl, n_bg):
    from src.experiment.scenario_registry import layout_env_vars
    env = {k: v for k, v in os.environ.items() if not k.startswith("MAPS_N_")}
    env.update(layout_env_vars(layout))
    res = json.loads(subprocess.check_output([sys.executable, "-c", PLAY, layout], cwd=_REPO, env=env,
                                             text=True).strip().splitlines()[-1])
    for go, plan in res:
        assert go[0] == n_ctrl and go[3] == n_bg
        assert go[2] or go[1] < n_ctrl                  # always-go fails
        assert plan[1] == n_ctrl and not plan[2]        # best plan: all arrive, no crash
