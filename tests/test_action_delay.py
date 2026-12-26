"""--action-delay: actions after the first take effect some frames into their step (IntersectionEnv._simulate)."""
from __future__ import annotations

import types

import pytest

from highwayenv.intersection_class import IntersectionEnv


def _env(delay):
    log, env = [], IntersectionEnv.__new__(IntersectionEnv)
    env.config = {"simulation_frequency": 15, "policy_frequency": 1, "manual_control": False, "action_delay_frames": delay}
    env.steps = 0
    env.action_type = types.SimpleNamespace(act=lambda a: log.append((env.steps, a)))
    env.road = types.SimpleNamespace(act=lambda: None, step=lambda dt: None)
    env._automatic_rendering = lambda: None
    return env, log


@pytest.mark.parametrize("delay,times", [(None, [0, 15, 30]), (0, [0, 15, 30]), (3, [0, 18, 33]), (12, [0, 27, 42])])
def test_actions_land_at_the_right_frame(delay, times):
    env, log = _env(delay)
    for a in "abc":
        env._simulate(a)
    assert log == list(zip(times, "abc")) and env.steps == 45


def test_a_full_step_is_refused():
    env, _ = _env(15)
    env._simulate("a")
    with pytest.raises(ValueError):
        env._simulate("b")


def test_some_cars_act_on_time():
    env, log = _env(6)
    kinds = [types.SimpleNamespace(act=lambda a, i=i: log.append((env.steps, i, a))) for i in range(3)]
    env.action_type = types.SimpleNamespace(act=lambda acts: [k.act(a) for k, a in zip(kinds, acts)], agents_action_types=kinds)
    env.config["action_on_time"] = [1]
    env._simulate("abc")
    env._simulate("def")
    assert log == [(0, 0, "a"), (0, 1, "b"), (0, 2, "c"), (15, 1, "e"), (21, 0, "d"), (21, 2, "f")]
