"""
Single-Master (paper MAPS) input construction.

Checks that the Master input is built from the simulator in fixed slot order
(controlled vehicles first, slot i ↔ Worker i), that background vehicles fill
the remaining slots only when MASTER_SEES_BACKGROUND is on, and that the 3-car
scenario pool has the paper's 72 configurations.
"""

from __future__ import annotations

import os
import sys

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)


def _make(sees_background: bool):
    from highwayenv.utils import patch_intersection_env, register_intersection_env
    from src import project_globals
    from src.experiment import scenarios_config as sc
    from src.experiment.experiment_config import Experiment
    from src.training.general_utils import initialize_models
    from src.training.episode_utils import _unwrap_driver

    patch_intersection_env()
    register_intersection_env()
    project_globals.reset_globals()
    exp = Experiment(RENDER_MODE=None, CARS_AMOUNT=3, HIERARCHY_MODE="single",
                     MASTER_SEES_BACKGROUND=sees_background)
    exp.ENV_ID = "RELintersection-v0"
    _, _, env = initialize_models(exp, sc.make_env_config_exp5())
    drv = _unwrap_driver(env)
    drv.highway_env.reset(seed=3)
    return exp, drv


def test_three_car_pool_has_72_configs() -> None:
    from src.experiment.scenarios import base_complete_scenarios_3_cars
    assert len(base_complete_scenarios_3_cars) * 4 == 72
    assert {(len(s["agents"]), len(s["static"])) for s in base_complete_scenarios_3_cars} == {(3, 2)}


def test_master_slots_controlled_first_then_background() -> None:
    from src.training.episode_utils import _single_master_views, _vehicle_kinematics

    exp, drv = _make(sees_background=True)
    master_in, ctrl, n_bg = _single_master_views(drv, exp)
    slots = master_in.reshape(int(exp.NUM_MASTER_SLOTS), -1)
    inner = drv._get_unwrapped_env()
    frange = inner.config["observation"]["features_range"]

    assert master_in.shape == (int(exp.MASTER_OBS_DIM),)
    assert n_bg == 2
    for i, v in enumerate(inner.controlled_vehicles):
        assert np.allclose(slots[i, :4], _vehicle_kinematics(v, frange))
        assert np.allclose(ctrl[i], slots[i, :4])
    assert np.all(slots[:, 4] == 0.0)          # every slot is a raw vehicle state (id=0)
    assert np.any(slots[3:, :4] != 0.0)       # background occupies slots 3-4


def test_master_can_hide_background() -> None:
    from src.training.episode_utils import _single_master_views

    exp, drv = _make(sees_background=False)
    master_in, _, n_bg = _single_master_views(drv, exp)
    slots = master_in.reshape(int(exp.NUM_MASTER_SLOTS), -1)
    assert n_bg == 0
    assert np.all(slots[3:] == 0.0)
