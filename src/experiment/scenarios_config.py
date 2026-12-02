import os

from src.experiment.experiment_config import Experiment

# Observation clip (features_range), from the environment so layouts can widen it (E6 / SCI:
# 150 m, 30 m/s). Defaults 100 m / 20 m/s = every earlier night, bit-identical.
POS_RANGE = float(os.environ.get("MAPS_POS_RANGE", "100"))
VEL_RANGE = float(os.environ.get("MAPS_VEL_RANGE", "20"))
from src.project_globals import after_is_arrived_flags


def create_full_environment_config(env_config):
    """
    Creates a full experiment configuration by combining a default configuration
    with user-specified experiment configurations. If a key in the experiment_configs
    dictionary overlaps with a key in the defaults, the value from experiment_configs
    will overwrite the default value.

    The default configuration includes various settings for observations, actions,
    rewards, and environment parameters.

    Args:
        env_config (dict): A dictionary containing configuration updates.
                                   Keys in this dictionary will override the corresponding
                                   keys in the default configuration.

    Returns:
        dict: A dictionary representing the complete experiment configuration,
              enriched with the values from experiment_configs.

    Explanation of the feature in the configuration of experiment2:
    presence - Disambiguate agents at 0 offset from non-existent agents.
    x - World offset of ego vehicle or offset to ego vehicle on the x axis.
    y - World offset of ego vehicle or offset to ego vehicle on the y axis.
    vx - Velocity on the x axis of vehicle.
    vy - Velocity on the y axis of vehicle.
    cos_h, sin_h - Trigonometric heading of vehicle.
    """
    default_config = {
        "observation": {
            "type": "Kinematics",
            "features": ["x", "y", "vx", "vy"],
            "features_range": {
                "x": [-POS_RANGE, POS_RANGE],
                "y": [-POS_RANGE, POS_RANGE],
                "vx": [-VEL_RANGE, VEL_RANGE],
                "vy": [-VEL_RANGE, VEL_RANGE],
            },
            "absolute": True,
            "flatten": False,
            "observe_intentions": False,
        },
        "action": {
            # "type": "CustomDiscreteAction",
            "type": "CustomMultiAgentAction",
            "action_config": {
                "type": "CustomDiscreteAction",
            },
            "target_speeds": [5, 10],  # speed is in [m/s]
        },
        # our current reward structure is: collision: -20, arriving: +10, every step (starvation): -0.1
        "collision_reward": Experiment.COLLISION_REWARD,
        "arrived_reward": Experiment.REACHED_TARGET_REWARD,  # reward for arriving at the destination
        "normalize_reward": False,
        "starvation_reward": Experiment.STARVATION_REWARD,  # reward for every step taken
        "offroad_terminal": False,
        "duration": Experiment.EPISODE_MAX_TIME,
        "initial_vehicle_count": Experiment.CARS_AMOUNT,
        "spawn_probability": Experiment.SPAWN_PROBABILITY,
        "screen_width": Experiment.SCREEN_WIDTH,
        "screen_height": Experiment.SCREEN_HEIGHT,
        "centering_position": [0.5, 0.6],  # Do not change, this centers the simulation
        "scaling": Experiment.SCALING,
    }
    default_config.update(env_config)  # Update with values from updates
    return default_config


CONFIG_EXP5_3_controlled_cars = {

    "controlled_cars": {
        "car1": {
            "start_lane": Experiment.SOUTH_TO_NORTH,
            "destination": Experiment.OUTER_NORTH,
            "speed": Experiment.THROTTLE_SLOW,
            "init_location": {
                "longitudinal": Experiment.LONGITUDINAL,
                "lateral": Experiment.LATERAL
            },
            "color": (0, 204, 0)  # Green car
        },
        "car2": {
            "start_lane": Experiment.EAST_TO_WEST,
            "destination": Experiment.OUTER_WEST,
            "speed": Experiment.THROTTLE_SLOW,
            "init_location": {
                "longitudinal": Experiment.LONGITUDINAL + 20,
                "lateral": Experiment.LATERAL
            },
            "color": (0, 0, 204)  # car
        },
        "car3": {
            "start_lane": Experiment.EAST_TO_WEST,
            "destination": Experiment.OUTER_WEST,
            "speed": Experiment.THROTTLE_SLOW,
            "init_location": {
                "longitudinal": Experiment.LONGITUDINAL - 20,
                "lateral": Experiment.LATERAL
            },
            "color": (204, 0, 0)
        },
    },
    "static_cars": {
        "car4": {
            "start_lane": Experiment.NORTH_TO_SOUTH,
            "destination": Experiment.OUTER_WEST,
            "speed": Experiment.THROTTLE_SLOW,
            "init_location": {
                "longitudinal": Experiment.LONGITUDINAL - 40,
                "lateral": Experiment.LATERAL
            },
            "color": (0, 0, 50)
        },
        "car5": {
            "start_lane": Experiment.NORTH_TO_SOUTH,
            "destination": Experiment.OUTER_WEST,
            "speed": Experiment.FIXED_THROTTLE,
            "init_location": {
                "longitudinal": Experiment.LONGITUDINAL - 10,
                "lateral": Experiment.LATERAL
            },
            "color": (0, 50, 0)  # Green car
        }
    }
}


CONFIG_EXP7_6_controlled_cars = {
    "controlled_cars": {
        # ── Group 1 (Local Master 1): indices 0-2 ─────────────────────────────
        "car1": {
            "start_lane": Experiment.SOUTH_TO_NORTH,
            "destination": Experiment.OUTER_NORTH,
            "speed": Experiment.THROTTLE_SLOW,
            "init_location": {"longitudinal": Experiment.LONGITUDINAL, "lateral": Experiment.LATERAL},
            "color": (0, 204, 0),
        },
        "car2": {
            "start_lane": Experiment.WEST_TO_EAST,
            "destination": Experiment.OUTER_EAST,
            "speed": Experiment.THROTTLE_SLOW,
            "init_location": {"longitudinal": Experiment.LONGITUDINAL, "lateral": Experiment.LATERAL},
            "color": (0, 0, 204),
        },
        "car3": {
            "start_lane": Experiment.NORTH_TO_SOUTH,
            "destination": Experiment.OUTER_SOUTH,
            "speed": Experiment.THROTTLE_SLOW,
            "init_location": {"longitudinal": Experiment.LONGITUDINAL, "lateral": Experiment.LATERAL},
            "color": (204, 0, 0),
        },
        # ── Group 2 (Local Master 2): indices 3-5 ─────────────────────────────
        "car4": {
            "start_lane": Experiment.EAST_TO_WEST,
            "destination": Experiment.OUTER_WEST,
            "speed": Experiment.THROTTLE_SLOW,
            "init_location": {"longitudinal": Experiment.LONGITUDINAL, "lateral": Experiment.LATERAL},
            "color": (204, 204, 0),
        },
        "car5": {
            "start_lane": Experiment.SOUTH_TO_NORTH,
            "destination": Experiment.OUTER_NORTH,
            "speed": Experiment.THROTTLE_SLOW,
            # 30 units further back than car1 → guaranteed safe gap on same lane
            "init_location": {"longitudinal": Experiment.LONGITUDINAL - 30, "lateral": Experiment.LATERAL},
            "color": (0, 204, 204),
        },
        "car6": {
            "start_lane": Experiment.EAST_TO_WEST,
            "destination": Experiment.OUTER_WEST,
            "speed": Experiment.THROTTLE_SLOW,
            # 30 units further back than car4 → guaranteed safe gap on same lane
            "init_location": {"longitudinal": Experiment.LONGITUDINAL - 30, "lateral": Experiment.LATERAL},
            "color": (204, 0, 204),
        },
    },
    "static_cars": {},
}


current_experiment = CONFIG_EXP7_6_controlled_cars


full_env_config_exp7 = create_full_environment_config(current_experiment)


for _ in current_experiment["controlled_cars"]:
    after_is_arrived_flags.append(False)


def make_env_config_exp5(
    collision_reward: int   = -300,
    arrived_reward: int     = 50,
    starvation_reward: float= -5,
    high_speed_reward: float= 5,
    target_speeds: list     = None,
) -> dict:
    """
    Paper setup: 3 controlled + 2 constant-speed background cars, sampled from the
    18 base × 4 rotations = 72 ``base_complete_scenarios_3_cars`` pool.
    """
    base = dict(CONFIG_EXP5_3_controlled_cars)
    base["collision_reward"]  = collision_reward
    base["arrived_reward"]    = arrived_reward
    base["starvation_reward"] = starvation_reward
    base["high_speed_reward"] = high_speed_reward
    base["scenario_set"]      = "3_cars"
    base["initial_vehicle_count"] = 3
    cfg = create_full_environment_config(base)
    if target_speeds is not None:
        cfg["action"]["target_speeds"] = list(target_speeds)
    return cfg


def make_env_config_exp7(
    collision_reward: int   = -300,
    arrived_reward: int     = 50,
    starvation_reward: float= -5,
    high_speed_reward: float= 5,
    target_speeds: list     = None,
) -> dict:
    """
    Build a full env config for EXP-7 with fully custom reward magnitudes.
    All vehicle positions remain identical to CONFIG_EXP7_6_controlled_cars.
    target_speeds: list of 2 speeds [slow, fast] in m/s (default [5, 10]).
    """
    base = dict(CONFIG_EXP7_6_controlled_cars)
    base["collision_reward"]  = collision_reward
    base["arrived_reward"]    = arrived_reward
    base["starvation_reward"] = starvation_reward
    base["high_speed_reward"] = high_speed_reward
    cfg = create_full_environment_config(base)
    if target_speeds is not None:
        cfg["action"]["target_speeds"] = list(target_speeds)
    return cfg

# ── N-controlled-car layouts (SC4 / SC6, scripts/build_conflict_pool_n.py) ────

_N_LANES = [Experiment.SOUTH_TO_NORTH, Experiment.WEST_TO_EAST, Experiment.NORTH_TO_SOUTH, Experiment.EAST_TO_WEST]
_N_DESTS = [Experiment.OUTER_NORTH, Experiment.OUTER_EAST, Experiment.OUTER_SOUTH, Experiment.OUTER_WEST]


def make_env_config_n(
    n_controlled: int,
    n_background: int,
    scenario_set: str,
    collision_reward: int   = -300,
    arrived_reward: int     = 50,
    starvation_reward: float= -5,
    high_speed_reward: float= 5,
    target_speeds: list     = None,
) -> dict:
    """
    Same env as ``make_env_config_exp5`` (rewards, dynamics, action, observation)
    with ``n_controlled`` controlled + ``n_background`` constant-speed cars. The
    initial positions here are placeholders only: ``IntersectionEnv._reset`` places
    every controlled / background car from the chosen scenario. Placeholders sit on
    lane ``i % 4`` 30 m apart per wrap so ``_make_vehicles``' 20 m de-dup never drops
    a car. ``n_controlled=3, n_background=2, scenario_set='3_cars'`` is NOT bit-for-bit
    the exp5 config (colours / placeholder positions differ); S / SC keep using exp5.
    """
    ctrl, stat = {}, {}
    for i in range(n_controlled + n_background):
        entry = {
            "start_lane": _N_LANES[i % 4],
            "destination": _N_DESTS[i % 4],
            "speed": Experiment.THROTTLE_SLOW if i < n_controlled else Experiment.FIXED_THROTTLE,
            "init_location": {"longitudinal": Experiment.LONGITUDINAL - 30 * (i // 4),
                              "lateral": Experiment.LATERAL},
            "color": ((37 * i) % 205, (91 * i + 60) % 205, (53 * i + 120) % 205),
        }
        if i < n_controlled:
            ctrl[f"car{i + 1}"] = entry
        else:
            stat[f"car{i + 1}"] = entry
    base = {"controlled_cars": ctrl, "static_cars": stat}
    base["collision_reward"]  = collision_reward
    base["arrived_reward"]    = arrived_reward
    base["starvation_reward"] = starvation_reward
    base["high_speed_reward"] = high_speed_reward
    base["scenario_set"]      = scenario_set
    base["initial_vehicle_count"] = int(n_controlled)
    cfg = create_full_environment_config(base)
    if target_speeds is not None:
        cfg["action"]["target_speeds"] = list(target_speeds)
    return cfg
