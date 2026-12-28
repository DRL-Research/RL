from __future__ import annotations

import random

import numpy as np
from highway_env import utils
from highway_env.envs.common.abstract import AbstractEnv
from highway_env.envs.common.observation import observation_factory
from highway_env.road.lane import AbstractLane, CircularLane, LineType, StraightLane
from highway_env.road.regulation import RegulatedRoad
from highway_env.road.road import RoadNetwork
from highway_env.vehicle.kinematics import Vehicle

from src.experiment.experiment_config import Experiment
from src.experiment.scenarios import (
    base_complete_scenarios_6_cars,
    base_complete_scenarios_3_cars,
    conflict_scenarios_3_cars,
    conflict_scenarios_4_cars,
    conflict_scenarios_6_cars,
    conflict_scenarios_8_cars,
    conflict_scenarios_10_cars,
    conflict_scenarios_12_cars,
    conflict_scenarios_8_cars_new,
    conflict_scenarios_10_cars_new,
    conflict_scenarios_12_cars_new,
    conflict_scenarios_14_cars,
    conflict_scenarios_16_cars,
    conflict_scenarios_rb8, conflict_scenarios_rb10, conflict_scenarios_rb12, conflict_scenarios_di8, conflict_scenarios_di10, conflict_scenarios_di12,
    conflict_scenarios_gr12,
    conflict_base_scenarios,
    EXCLUDED_SCENARIO_INDICES,
    HELD_OUT_SCENARIO_INDICES,
    CONFLICT_HELD_OUT_INDICES,
)
from highwayenv.CustomControlledVehicle import CustomControlledVehicle
from highwayenv.route_vehicle import RouteVehicle
from highwayenv.custom_action import action_factory
from src import project_globals

# Many-car conflict pools (layouts SC8 / SC10 / SC12 families, scenario_registry); "_new" = test-only
# templates with turn combinations that the training pools do not contain (SC<N>N layouts).
_MANY_CAR_POOLS = {"8_cars_conflict": conflict_scenarios_8_cars, "10_cars_conflict": conflict_scenarios_10_cars,
                   "12_cars_conflict": conflict_scenarios_12_cars,
                   "8_cars_conflict_new": conflict_scenarios_8_cars_new,
                   "10_cars_conflict_new": conflict_scenarios_10_cars_new,
                   "12_cars_conflict_new": conflict_scenarios_12_cars_new,
                   "14_cars_conflict": conflict_scenarios_14_cars, "16_cars_conflict": conflict_scenarios_16_cars,
                   # roundabout (RB<N>) and double-intersection (DI<N>) pools, env config["road"]
                   "rb8_conflict": conflict_scenarios_rb8, "rb10_conflict": conflict_scenarios_rb10,
                   "rb12_conflict": conflict_scenarios_rb12, "di8_conflict": conflict_scenarios_di8,
                   "di10_conflict": conflict_scenarios_di10, "di12_conflict": conflict_scenarios_di12,
                   "gr12_conflict": conflict_scenarios_gr12}
# Scenario sets of the resubmission protocol (scenario_registry layouts): every config
# is usable, no 6-car EXCLUDED / HELD_OUT index sets and no conflict pool.
_PROTOCOL_SCENARIO_SETS = ("3_cars", "3_cars_conflict", "4_cars_conflict", "6_cars_conflict",
                           *_MANY_CAR_POOLS)


def rotate_lane_id(lane_id, rotation):
    """
    Rotate a lane ID clockwise by rotation steps (1-3)
    Examples: 'o0' -> 'o1' -> 'o2' -> 'o3'
    """
    if len(lane_id) < 2 or not lane_id[-1].isdigit():
        return lane_id

    prefix = lane_id[:-1]  # 'o', 'ir', 'il'
    direction = int(lane_id[-1])  # 0, 1, 2, 3

    new_direction = (direction + rotation) % 4
    return prefix + str(new_direction)


def rotate_scenario_clockwise(scenario, rotation):
    """
    Rotate an entire scenario clockwise by rotation steps
    """
    rotated_scenario = []
    for lane_key, destination, offset in scenario:
        # Rotate lane_key (can be tuple like ('o0', 'ir0', 0))
        if isinstance(lane_key, tuple):
            rotated_lane = tuple(
                rotate_lane_id(part, rotation) if isinstance(part, str) else part
                for part in lane_key
            )
        else:
            rotated_lane = rotate_lane_id(lane_key, rotation)

        # Rotate destination
        rotated_dest = rotate_lane_id(destination, rotation)

        rotated_scenario.append((rotated_lane, rotated_dest, offset))

    return rotated_scenario


def _turn_of(lane_key, destination) -> str:
    """'left' / 'straight' / 'right' / 'same_arm' of a route (scenario_registry.turn_label)."""
    if str(lane_key[0]).startswith("E_"):       # the grid of one-way lanes
        from highwayenv.roads import grid_turn
        return grid_turn(lane_key[0], destination)
    diff = (int(str(destination)[-1]) - int(lane_key[0][-1])) % 4
    return {2: "straight", 1: "right", 3: "left"}.get(diff, "same_arm")


class IntersectionEnv(AbstractEnv):
    @classmethod
    def default_config(cls) -> dict:
        config = super().default_config()
        return config

    def define_spaces(self) -> None:
        """
        Set the types and spaces of observation and action from config.
        This function overrides the define_spaces function of the base class AbstractEnv, in order to allow calling our
        own "action_factory" function from custom_action.py instead of the built-in action.py.
        """
        self.observation_type = observation_factory(self, self.config["observation"])
        self.action_type = action_factory(self, self.config["action"])
        self.observation_space = self.observation_type.space()
        self.action_space = self.action_type.space()

    # def _reward(self, action: int) -> float:
    #     """Aggregated reward, for cooperative agents."""
    #     return sum(
    #         self._agent_reward(vehicle) for vehicle in self.controlled_vehicles
    #     ) / len(self.controlled_vehicles)

    def _reward(self, action: int) -> float:
        """Aggregated reward, for cooperative agents."""
        active_vehicles = [
            vehicle for vehicle, flag in zip(self.controlled_vehicles, project_globals.after_is_arrived_flags)
            if not flag
        ]

        if not active_vehicles:
            return 0.0

        min_reward = min(self._agent_reward(vehicle) for vehicle in active_vehicles)

        if not getattr(self, '_reward_printed_this_step', False):
            self._reward_printed_this_step = True

        return min_reward


    def _rewards(self, action: int) -> dict[str, float]:
        """Multi-objective rewards, for cooperative agents."""
        agents_rewards = [
            self._agent_rewards(vehicle) for vehicle in self.controlled_vehicles
        ]
        return {
            name: sum(agent_rewards[name] for agent_rewards in agents_rewards)
                  / len(agents_rewards)
            for name in agents_rewards[0].keys()
        }

    def _agent_reward(self, vehicle: Vehicle) -> float:
        """Enhanced reward with movement incentive."""
        if self.has_arrived(vehicle):
            return self.config["arrived_reward"]
        elif vehicle.crashed:
            return self.config["collision_reward"]
        elif vehicle.speed > Experiment.FIXED_THROTTLE:
            return self.config.get("high_speed_reward", Experiment.HIGH_SPEED_REWARD)
        else:
            return self.config.get("starvation_reward", Experiment.STARVATION_REWARD)

    def _agent_rewards(self, vehicle: Vehicle) -> dict[str, float]:
        """Per-agent per-objective reward signal."""
        return {
            "collision_reward": vehicle.crashed,
            "high_speed_reward": 1,
            "arrived_reward": self.has_arrived(vehicle),
            "starvation_reward": True
        }

    def update_after_is_arrived_flags(self):
        for i, vehicle in enumerate(self.controlled_vehicles):
            if hasattr(vehicle, 'is_arrived') and vehicle.is_arrived:
                project_globals.after_is_arrived_flags[i] = True

    def _is_terminated(self) -> bool:

        self.update_after_is_arrived_flags()

        # Initialize arrived_vehicles set if not exists
        if not hasattr(self, 'arrived_vehicles'):
            self.arrived_vehicles = set()

        # Check for new arrivals
        for vehicle in self.controlled_vehicles:
            if self.has_arrived(vehicle) and vehicle not in self.arrived_vehicles:
                # New arrival
                vehicle.position = np.array(
                    [0.0 + len(self.arrived_vehicles) * 20.0, 1000 + len(self.arrived_vehicles) * 20.0],
                    dtype=np.float64)
                vehicle.target_speed = 0.0
                vehicle.MAX_SPEED = 0
                vehicle.is_arrived = True
                self.arrived_vehicles.add(vehicle)

        arrived_count = len(self.arrived_vehicles)

        # Immediate termination when all arrive
        if arrived_count == len(self.controlled_vehicles):
            return True

        return any(vehicle.crashed for vehicle in self.controlled_vehicles)

    def get_observation(self):

        self.update_after_is_arrived_flags()

        obs = []

        for vehicle in self.controlled_vehicles:
            if hasattr(vehicle, 'is_arrived') and vehicle.is_arrived:
                obs.append([0.0, 0.0, 0.0, 0.0])
            else:
                obs.append([
                    vehicle.position[0],
                    vehicle.position[1],
                    vehicle.velocity[0],
                    vehicle.velocity[1]
                ])

    def _agent_is_terminal(self, vehicle: Vehicle) -> bool:
        """The episode is over when a collision occurs or when the access ramp has been passed."""
        return vehicle.crashed or self.has_arrived(vehicle)

    def _is_truncated(self) -> bool:
        """The episode is truncated if the time limit is reached."""
        return self.time >= self.config["duration"]

    def _info(self, obs: np.ndarray, action: int) -> dict:
        info = super()._info(obs, action)
        info["agents_rewards"] = tuple(
            self._agent_reward(vehicle) for vehicle in self.controlled_vehicles
        )
        info["agents_terminated"] = tuple(
            self._agent_is_terminal(vehicle) for vehicle in self.controlled_vehicles
        )
        return info

    def _reset(self) -> None:

        # Reset flags — reinitialise the list to the current number of controlled vehicles
        # so this is safe even after reset_globals() wiped it to [].
        project_globals.after_is_arrived_flags = [False] * len(self.controlled_vehicles)

        self._make_road()
        self._make_vehicles(self.config["initial_vehicle_count"])
        if hasattr(self, 'arrived_vehicles'):
            self.arrived_vehicles.clear()

        BASE_LONG = 40

        scenario_set = self.config.get("scenario_set", "6_cars")
        if scenario_set == "3_cars":
            base_complete_scenarios = base_complete_scenarios_3_cars
        elif scenario_set == "3_cars_conflict":
            # Layout "SC": conflict-requiring 3-car pool (scripts/build_conflict_pool.py).
            base_complete_scenarios = conflict_scenarios_3_cars
        elif scenario_set == "4_cars_conflict":
            # Layout "SC4": 4 controlled + 2 background (scripts/build_conflict_pool_n.py).
            base_complete_scenarios = conflict_scenarios_4_cars
        elif scenario_set == "6_cars_conflict":
            # Layout "SC6": 6 controlled, no background (scripts/build_conflict_pool_n.py).
            base_complete_scenarios = conflict_scenarios_6_cars
        elif scenario_set in _MANY_CAR_POOLS:
            # Layouts "SC8" / "SC10" / "SC12": N controlled, no background (build_conflict_pool_n.py).
            base_complete_scenarios = _MANY_CAR_POOLS[scenario_set]
        else:
            base_complete_scenarios = base_complete_scenarios_6_cars

        # Generate rotations for complete scenarios
        def rotate_complete_scenario(scenario, rotation):
            rotated_agents = [rotate_scenario_clockwise([agent], rotation)[0] for agent in scenario["agents"]]
            rotated_static = [rotate_scenario_clockwise([static], rotation)[0] for static in scenario["static"]]
            return {
                "agents": rotated_agents,
                "static": rotated_static
            }

        # Generate expanded regular scenarios (each base × 4 rotations incl. orientation 0).
        # Double intersection (config["road"] = "double"): each base × 2 (identity, half-turn A <-> B).
        all_scenarios = []
        if self.config.get("road") in ("double", "grid"):
            from functools import partial
            from highwayenv.roads import half_turn
            half_turn_scenario = partial(half_turn, self.config["road"])
            for base_scenario in base_complete_scenarios:
                all_scenarios.append(base_scenario)
                all_scenarios.append({"agents": half_turn_scenario(base_scenario["agents"]),
                                      "static": half_turn_scenario(base_scenario["static"])})
        else:
            for base_scenario in base_complete_scenarios:
                all_scenarios.append(base_scenario)
                for rotation in [1, 2, 3]:
                    rotated_scenario = rotate_complete_scenario(base_scenario, rotation)
                    all_scenarios.append(rotated_scenario)

        # Generate 80 conflict scenarios (20 × 4 rotations)
        all_conflict = []
        for base_scenario in conflict_base_scenarios:
            all_conflict.append(base_scenario)
            for rotation in [1, 2, 3]:
                all_conflict.append(rotate_complete_scenario(base_scenario, rotation))

        # Build the active training pools
        # The exclusion / held-out / conflict index sets refer to the 6-car pool;
        # the 3-car (paper) pool keeps all 72 configs and has no conflict pool.
        if scenario_set in _PROTOCOL_SCENARIO_SETS:
            all_conflict = []
            _training_excluded = frozenset()
        else:
            _training_excluded = EXCLUDED_SCENARIO_INDICES | HELD_OUT_SCENARIO_INDICES
        active_regular = [
            s for i, s in enumerate(all_scenarios)
            if i not in _training_excluded
        ]
        active_conflict = [
            s for i, s in enumerate(all_conflict)
            if i not in CONFLICT_HELD_OUT_INDICES
        ]

        # Choose scenario
        force_idx = self.config.get("force_scenario_index", None)
        custom_regular = self.config.get("custom_regular_scenarios") or []
        custom_only = bool(self.config.get("custom_regular_only", False))
        use_held_out = self.config.get("use_held_out_scenarios", False)
        use_conflict_only = self.config.get("use_conflict_scenarios_only", False)
        conflict_ratio = self.config.get("conflict_ratio", 0.0)
        index_pool = self.config.get("scenario_index_pool") or []
        picked_index = None
        if force_idx is not None:
            picked_index = int(force_idx) % len(all_scenarios)
            chosen_scenario = all_scenarios[picked_index]
        elif index_pool:
            # Training on a frozen split manifest (scenario_registry indices).
            picked_index = int(random.choice(index_pool))
            chosen_scenario = all_scenarios[picked_index]
        elif custom_regular and custom_only:
            ix_pick = self.config.get("custom_regular_episode_index", None)
            if ix_pick is not None:
                chosen_scenario = custom_regular[int(ix_pick) % len(custom_regular)]
            else:
                chosen_scenario = random.choice(custom_regular)
        elif use_held_out:
            if scenario_set in _PROTOCOL_SCENARIO_SETS:
                raise ValueError(
                    "use_held_out_scenarios indexes the 6-car pool; for the 3-car pool "
                    "pass split manifests via custom_regular_scenarios instead."
                )
            held_regular = [all_scenarios[i] for i in sorted(HELD_OUT_SCENARIO_INDICES)]
            held_conflict = [all_conflict[i] for i in sorted(CONFLICT_HELD_OUT_INDICES)
                             if i < len(all_conflict)]
            held_out_pool = held_regular + held_conflict
            chosen_scenario = random.choice(held_out_pool)
        elif use_conflict_only:
            chosen_scenario = random.choice(active_conflict)
        elif conflict_ratio > 0.0 and active_conflict and random.random() < conflict_ratio:
            chosen_scenario = random.choice(active_conflict)
        else:
            chosen_scenario = random.choice(active_regular)

        # Place agents
        for i, (lane_key, destination, off) in enumerate(chosen_scenario["agents"]):
            vehicle = self.controlled_vehicles[i]
            lane = self.road.network.get_lane(lane_key)
            vehicle.position = np.array(lane.position(BASE_LONG + off, 0))
            vehicle.lane_index = lane_key
            vehicle.target_lane_index = lane_key
            vehicle.heading = lane.heading_at(vehicle.position)
            if hasattr(vehicle, 'plan_route_to'):
                vehicle.plan_route_to(destination)
            else:
                vehicle.route = [lane_key, (destination, 'ir' + destination[1:], 0)]
            vehicle.intent_turn = _turn_of(lane_key, destination)

        # Place static vehicles with safety check (minimum distance = 10m)
        all_vehicles = self.road.vehicles
        controlled_count = len(self.controlled_vehicles)

        # Safety check: Filter out conflicting static vehicles
        safe_static_scenario = []
        for i, (lane_key, destination, off) in enumerate(chosen_scenario["static"]):
            lane = self.road.network.get_lane(lane_key)
            position = np.array(lane.position(BASE_LONG + off, 0))

            # Check distance from controlled vehicles
            too_close_to_agent = False
            for controlled_vehicle in self.controlled_vehicles:
                if np.linalg.norm(controlled_vehicle.position - position) < 10:  # Changed to 10m
                    too_close_to_agent = True
                    break

            # Check distance from other static vehicles
            too_close_to_static = False
            for existing_lane_key, existing_dest, existing_off in safe_static_scenario:
                existing_lane = self.road.network.get_lane(existing_lane_key)
                existing_position = np.array(existing_lane.position(BASE_LONG + existing_off, 0))

                if np.linalg.norm(existing_position - position) < 10:  # Changed to 10m minimum distance
                    too_close_to_static = True
                    break

            # Only add if safe
            if not too_close_to_agent and not too_close_to_static:
                safe_static_scenario.append((lane_key, destination, off))

        # Hidden intentions (E6 / SCI; off unless config["bg_routes"] = {"turns": [...]}): every
        # placed background car gets a turn drawn uniformly from "turns" (relative to its approach:
        # left / straight / right) per episode. Training: global `random` stream; eval:
        # np.random.default_rng(config["route_seed"]) (= manifest env_seed per row, eval_job.py).
        # The turn is visible to a policy only through the Master slot's intention code
        # (IntersectionEnv.intent_turn on each vehicle; --intent), never in a Worker's own obs.
        self.last_routes = None
        br = self.config.get("bg_routes")
        if br:
            turns = list(br["turns"])
            rs = self.config.get("route_seed")
            rng = np.random.default_rng(int(rs)) if rs is not None else None
            diff = {"straight": 2, "right": 1, "left": 3}
            drawn = []
            for k, (lane_key, destination, off) in enumerate(safe_static_scenario):
                t = turns[int(rng.integers(len(turns)))] if rng is not None else random.choice(turns)
                origin = int(lane_key[0][-1])
                safe_static_scenario[k] = (lane_key, f"o{(origin + diff[t]) % 4}", off)
                drawn.append(t[0].upper())
            self.last_routes = "".join(drawn)

        # Place the safe static vehicles
        for i in range(controlled_count, min(len(all_vehicles), controlled_count + len(safe_static_scenario))):
            static_index = i - controlled_count
            if static_index >= len(safe_static_scenario):
                break

            lane_key, destination, off = safe_static_scenario[static_index]
            vehicle = all_vehicles[i]
            lane = self.road.network.get_lane(lane_key)
            vehicle.position = np.array(lane.position(BASE_LONG + off, 0))
            vehicle.lane_index = lane_key
            vehicle.target_lane_index = lane_key
            vehicle.heading = lane.heading_at(vehicle.position)
            if hasattr(vehicle, 'plan_route_to'):
                vehicle.plan_route_to(destination)
            else:
                vehicle.route = [lane_key, (destination, 'ir' + destination[1:], 0)]
            # Kinematic background cars drive straight whatever the destination says.
            vehicle.intent_turn = _turn_of(lane_key, destination) if hasattr(vehicle, 'plan_route_to') else "straight"

        # Calculate scenario info for display
        is_conflict = chosen_scenario in all_conflict
        if custom_regular and custom_only:
            scenario_index = -5
            base_scenario_num = -5
            rotation_num = 0
            self.last_scenario_pool = "regular"
        elif is_conflict:
            self.last_scenario_pool = "conflict"
            try:
                scenario_index = all_conflict.index(chosen_scenario)
            except ValueError:
                scenario_index = -1
            pool_size = len(active_conflict)
            tag = "CONFLICT"
        else:
            self.last_scenario_pool = "regular"
            try:
                scenario_index = all_scenarios.index(chosen_scenario)
            except ValueError:
                scenario_index = -1
            pool_size = len(active_regular)
            tag = "regular"

        if picked_index is not None:
            scenario_index = picked_index  # exact, even if two configs compare equal
        n_rot = 2 if self.config.get("road") in ("double", "grid") else 4
        base_scenario_num = scenario_index // n_rot if scenario_index >= 0 else -1
        rotation_num = scenario_index % n_rot if scenario_index >= 0 else 0
        rotation_names = ["Original", "90° CW", "180° CW", "270° CW"]

        # (verbose prints removed)

        self.last_scenario_index = int(scenario_index)
        self.last_base_scenario = int(base_scenario_num)
        self.last_rotation = int(rotation_num)
        self.last_static_placed = int(len(safe_static_scenario))
        self.last_static_total = int(len(chosen_scenario["static"]))

        # Hidden traffic context (layouts SCH / SC4H; off unless config["hidden_bg"] is set):
        # one value h per episode (training: drawn from the global `random` stream; eval:
        # config["hidden_bg_index"] = manifest rep % n_values, so every config is evaluated
        # once per value), applied to every
        # placed background car. Controlled cars observe only their own state, so h is
        # visible only through the global state (Master / full-observation methods).
        self.last_hidden = None
        hb = self.config.get("hidden_bg")
        if hb:
            vals = list(hb["values"])
            fixed = self.config.get("hidden_bg_index")   # set per manifest row by eval_job
            h = float(vals[int(fixed) % len(vals)] if fixed is not None else vals[random.randrange(len(vals))])
            for vehicle in all_vehicles[controlled_count:controlled_count + len(safe_static_scenario)]:
                if hb["kind"] == "speed":
                    vehicle.speed = h
                elif hb["kind"] == "shift":
                    # Move the car h metres along its lane, but never to within 10 m of another
                    # car (the spawn rule above): the shift is shortened 1 m at a time toward 0.
                    lane = self.road.network.get_lane(vehicle.lane_index)
                    s, _ = lane.local_coordinates(vehicle.position)
                    others = [v.position for v in all_vehicles[:controlled_count + len(safe_static_scenario)]
                              if v is not vehicle]
                    step = 1.0 if h > 0 else -1.0
                    d = h
                    while abs(d) > 0 and any(np.linalg.norm(np.array(lane.position(s + d, 0)) - p) < 10
                                             for p in others):
                        d = d - step if abs(d) >= 1 else 0.0
                    vehicle.position = np.array(lane.position(s + d, 0))
                    vehicle.heading = lane.heading_at(s + d)
                else:
                    raise ValueError(f"hidden_bg kind {hb['kind']!r}")
            self.last_hidden = h

        # Stochastic arrivals (layouts SCR / SC4R / SCR_J*; off unless config["arrival_jitter"]
        # = {"lo", "hi"} is set): every placed car, controlled and background, is moved an
        # independent d ~ U[lo, hi] metres along its lane (negative = further from the junction).
        # Cars are moved in order (controlled first) and each shift is shortened 1 m at a time
        # toward 0 until the car is >= 10 m from every other placed car at its current position
        # (the spawn rule above). Shifts come from np.random.default_rng(config["jitter_seed"])
        # when set (eval: one seed per manifest row) and from the global `random` stream
        # otherwise (training). A controlled car observes only its own shift.
        self.last_jitter = None
        aj = self.config.get("arrival_jitter")
        if aj:
            placed = list(all_vehicles[:controlled_count + len(safe_static_scenario)])
            js = self.config.get("jitter_seed")
            if "values" in aj:
                # Discrete mode (coarse hidden arrivals): each affected car gets one of aj["values"]
                # (cars: "all" | "bg" | "ctrl"; unaffected cars keep 0). config["jitter_code"]
                # (int, mixed radix over the affected cars in placement order) fixes the
                # combination exactly (oracle / eval); else jitter_seed, else the `random` stream.
                vals = [float(v) for v in aj["values"]]
                who = aj.get("cars", "all")
                aff = [i for i in range(len(placed))
                       if who == "all" or (who == "bg") == (i >= controlled_count)]
                code = self.config.get("jitter_code")
                if code is not None:
                    code = int(code)
                    picks = []
                    for _ in aff:
                        picks.append(code % len(vals)); code //= len(vals)
                elif js is not None:
                    picks = [int(x) for x in np.random.default_rng(int(js)).integers(0, len(vals), size=len(aff))]
                else:
                    picks = [random.randrange(len(vals)) for _ in aff]
                draws = [0.0] * len(placed)
                for i, k in zip(aff, picks):
                    draws[i] = vals[k]
            else:
                lo, hi = float(aj["lo"]), float(aj["hi"])
                if js is not None:
                    draws = [float(x) for x in np.random.default_rng(int(js)).uniform(lo, hi, size=len(placed))]
                else:
                    draws = [random.uniform(lo, hi) for _ in placed]
            applied = []
            for vehicle, d in zip(placed, draws):
                lane = self.road.network.get_lane(vehicle.lane_index)
                s, _ = lane.local_coordinates(vehicle.position)
                others = [v.position for v in placed if v is not vehicle]
                step = 1.0 if d > 0 else -1.0
                while abs(d) > 0 and any(np.linalg.norm(np.array(lane.position(s + d, 0)) - p) < 10
                                         for p in others):
                    d = d - step if abs(d) >= 1 else 0.0
                vehicle.position = np.array(lane.position(s + d, 0))
                vehicle.heading = lane.heading_at(s + d)
                applied.append(float(d))
            self.last_jitter = applied

        # Mixed vehicle dynamics (eval-only robustness shift; off unless config["dyn_spread"] = s > 0):
        # each controlled car's speed-controller gain is scaled by an independent U[1 - s, 1 + s], so cars
        # answer the same command faster or slower. Own random stream, so arrivals are unchanged.
        ds = float(self.config.get("dyn_spread") or 0.0)
        if ds:
            rng = np.random.default_rng([int(self.config.get("jitter_seed") or 0), 1])
            for vehicle, k in zip(self.controlled_vehicles, rng.uniform(1 - ds, 1 + ds, len(self.controlled_vehicles))):
                vehicle.KP_A = type(vehicle).KP_A * float(k)

    def _simulate(self, action=None) -> None:
        """With action_delay_frames = d > 0 every action after the first takes effect d simulation frames into the step, except
        those of the cars in action_on_time."""
        d = int(self.config.get("action_delay_frames") or 0)
        frames = int(self.config["simulation_frequency"] // self.config["policy_frequency"])
        if not d or self.steps == 0 or action is None:
            return super()._simulate(action)
        if not 0 < d < frames:
            raise ValueError(f"action_delay_frames must be below one step ({frames} frames), got {d}")
        on_time = self.config.get("action_on_time") or ()
        for i in on_time:
            self.action_type.agents_action_types[i].act(action[i])
        for frame in range(frames):
            if frame == d:
                if on_time:
                    for i, kind in enumerate(self.action_type.agents_action_types):
                        if i not in on_time:
                            kind.act(action[i])
                else:
                    self.action_type.act(action)
            self.road.act()
            self.road.step(1 / self.config["simulation_frequency"])
            self.steps += 1
        self.enable_auto_render = False

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        self._reward_printed_this_step = False
        obs, reward, terminated, truncated, info = super().step(action)
        self._clear_vehicles()
        return obs, reward, terminated, truncated, info

    def _make_road(self) -> None:
        """
        Make an 4-way intersection (or the road named by config["road"], highwayenv/roads.py).
        """
        road = self.config.get("road")
        if road and road != "intersection":
            from highwayenv.roads import ROADS
            return ROADS[road](self)
        lane_width = AbstractLane.DEFAULT_WIDTH
        right_turn_radius = lane_width + 5
        left_turn_radius = right_turn_radius + lane_width
        outer_distance = right_turn_radius + lane_width / 2
        access_length = 50 + 50

        net = RoadNetwork()
        n, c, s = LineType.NONE, LineType.CONTINUOUS, LineType.STRIPED
        for corner in range(4):
            angle = np.radians(90 * corner)
            is_horizontal = corner % 2
            priority = 3 if is_horizontal else 1
            rotation = np.array(
                [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
            )
            # Incoming
            start = rotation @ np.array(
                [lane_width / 2, access_length + outer_distance]
            )
            end = rotation @ np.array([lane_width / 2, outer_distance])
            net.add_lane(
                "o" + str(corner),
                "ir" + str(corner),
                StraightLane(
                    start, end, line_types=[s, c], priority=priority, speed_limit=10
                ),
            )
            # Right turn
            r_center = rotation @ (np.array([outer_distance, outer_distance]))
            net.add_lane(
                "ir" + str(corner),
                "il" + str((corner - 1) % 4),
                CircularLane(
                    r_center,
                    right_turn_radius,
                    angle + np.radians(180),
                    angle + np.radians(270),
                    line_types=[n, c],
                    priority=priority,
                    speed_limit=10,
                ),
            )
            # Left turn
            l_center = rotation @ (
                np.array(
                    [
                        -left_turn_radius + lane_width / 2,
                        left_turn_radius - lane_width / 2,
                    ]
                )
            )
            net.add_lane(
                "ir" + str(corner),
                "il" + str((corner + 1) % 4),
                CircularLane(
                    l_center,
                    left_turn_radius,
                    angle + np.radians(0),
                    angle + np.radians(-90),
                    clockwise=False,
                    line_types=[n, n],
                    priority=priority - 1,
                    speed_limit=10,
                ),
            )
            # Straight
            start = rotation @ np.array([lane_width / 2, outer_distance])
            end = rotation @ np.array([lane_width / 2, -outer_distance])
            net.add_lane(
                "ir" + str(corner),
                "il" + str((corner + 2) % 4),
                StraightLane(
                    start, end, line_types=[s, n], priority=priority, speed_limit=10
                ),
            )
            # Exit
            start = rotation @ np.flip(
                [lane_width / 2, access_length + outer_distance], axis=0
            )
            end = rotation @ np.flip([lane_width / 2, outer_distance], axis=0)
            net.add_lane(
                "il" + str((corner - 1) % 4),
                "o" + str((corner - 1) % 4),
                StraightLane(
                    end, start, line_types=[n, c], priority=priority, speed_limit=10
                ),
            )

        road = RegulatedRoad(
            network=net,
            np_random=self.np_random,
            record_history=self.config["show_trajectories"],
        )
        self.road = road

    def _make_vehicles(self, n_vehicles: int = 10) -> None:
        """
        Populate a road with several vehicles on the highway and on the merging lane
        """
        # Configure vehicles
        vehicle_type = utils.class_from_path(self.config["other_vehicles_type"])
        vehicle_type.DISTANCE_WANTED = 7
        vehicle_type.COMFORT_ACC_MAX = 6
        vehicle_type.COMFORT_ACC_MIN = -3

        # Random vehicles
        simulation_steps = 3
        for _ in range(simulation_steps):
            [
                (
                    self.road.act(),
                    self.road.step(1 / self.config["simulation_frequency"]),
                )
                for _ in range(self.config["simulation_frequency"])
            ]

        self.controlled_vehicles = []
        controlled_conf = self.config["controlled_cars"]
        other_conf = self.config["static_cars"]

        # The config's car list names 4-way-intersection nodes ("o0", ...); on the double
        # intersection those placeholder cars start at junction A (they are moved onto the
        # episode's scenario lanes in _reset).
        def _node(x):
            if self.config.get("road") == "grid":
                return "X_" + x
            if self.config.get("road") == "double" and isinstance(x, str) and not x.startswith(("A_", "B_")):
                # junction A has arms 0-2, B has 0, 2, 3: arm 3 goes to B
                return ("B_" if x[-1] == "3" else "A_") + x
            return x

        def _lane_key(k):
            if self.config.get("road") == "grid":
                return tuple("E_" + x if isinstance(x, str) else x for x in k)
            if self.config.get("road") == "double" and not str(k[0]).startswith(("A_", "B_")):
                pre = "B_" if str(k[0])[-1] == "3" else "A_"
                return tuple(pre + x if isinstance(x, str) else x for x in k)
            return k

        # Controlled vehicles
        for other_car in controlled_conf.values():
            lane = self.road.network.get_lane(_lane_key(other_car["start_lane"]))
            controlled_vehicle = CustomControlledVehicle(
                self.road,
                lane.position(other_car["init_location"]["longitudinal"], other_car["init_location"]["lateral"]),
                speed=other_car["speed"],
                heading=lane.heading_at(other_car["init_location"]["longitudinal"]),
            )
            controlled_vehicle.color = other_car["color"]
            controlled_vehicle.plan_route_to(_node(other_car["destination"]))
            self.road.vehicles.append(controlled_vehicle)
            self.controlled_vehicles.append(controlled_vehicle)

        # Regular Vehicle: Constant speed
        for other_car in other_conf.values():
            lane = self.road.network.get_lane(_lane_key(other_car["start_lane"]))
            # Route-following background (E6 / SCI: config["bg_routes"]): RouteVehicle holds its
            # initial speed (never brakes, like Vehicle) and steers along its route, so a
            # background car can turn. Otherwise the kinematic Vehicle drives straight.
            bg_cls = RouteVehicle if self.config.get("bg_routes") else Vehicle
            other_vehicle = bg_cls(
                self.road,
                lane.position(other_car["init_location"]["longitudinal"], other_car["init_location"]["lateral"]),
                speed=other_car["speed"],
                heading=lane.heading_at(other_car["init_location"]["longitudinal"]),
            )
            self.road.vehicles.append(other_vehicle)

        for v in self.road.vehicles:
            if (
                    v is not controlled_vehicle
                    and np.linalg.norm(v.position - controlled_vehicle.position) < 20
            ):
                self.road.vehicles.remove(v)

    def _spawn_vehicle(
            self,
            longitudinal: float = 0,
            position_deviation: float = 1.0,
            speed_deviation: float = 1.0,
            spawn_probability: float = 0.6,
            go_straight: bool = False,
    ) -> None:
        if self.np_random.uniform() > spawn_probability:
            return

        route = self.np_random.choice(range(4), size=2, replace=False)
        route[1] = (route[0] + 2) % 4 if go_straight else route[1]
        vehicle_type = utils.class_from_path(self.config["other_vehicles_type"])
        vehicle = vehicle_type.make_on_lane(
            self.road,
            ("o" + str(route[0]), "ir" + str(route[0]), 0),
            longitudinal=(
                    longitudinal + 5 + self.np_random.normal() * position_deviation
            ),
            speed=8 + self.np_random.normal() * speed_deviation,
        )
        for v in self.road.vehicles:
            if np.linalg.norm(v.position - vehicle.position) < 15:
                return
        vehicle.plan_route_to("o" + str(route[1]))
        vehicle.randomize_behavior()
        self.road.vehicles.append(vehicle)
        return vehicle

    def _clear_vehicles(self) -> None:
        is_leaving = (
            lambda vehicle: "il" in vehicle.lane_index[0]
                            and "o" in vehicle.lane_index[1]
                            and vehicle.lane.local_coordinates(vehicle.position)[0]
                            >= vehicle.lane.length - 4 * vehicle.LENGTH
        )
        self.road.vehicles = [
            vehicle
            for vehicle in self.road.vehicles
            if vehicle in self.controlled_vehicles
               or not (is_leaving(vehicle))
        ]

    def has_arrived(self, vehicle: Vehicle, exit_distance: float = 25) -> bool:
        return (
                "il" in vehicle.lane_index[0]
                and "o" in vehicle.lane_index[1]
                and vehicle.lane.local_coordinates(vehicle.position)[0] >= exit_distance
        )


class MultiAgentIntersectionEnv(IntersectionEnv):
    @classmethod
    def default_config(cls) -> dict:
        config = super().default_config()
        config.update(
            {
                "action": {
                    "type": "MultiAgentAction",
                    "action_config": {
                        "type": "DiscreteMetaAction",
                        "lateral": False,
                        "longitudinal": True,
                    },
                },
                "observation": {
                    "type": "MultiAgentObservation",
                    "observation_config": {"type": "Kinematics"},
                },
                "controlled_vehicles": 2,
            }
        )
        return config


class ContinuousIntersectionEnv(IntersectionEnv):
    @classmethod
    def default_config(cls) -> dict:
        config = super().default_config()
        config.update(
            {
                "observation": {
                    "type": "Kinematics",
                    "vehicles_count": 5,
                    "features": [
                        "presence",
                        "x",
                        "y",
                        "vx",
                        "vy",
                        "long_off",
                        "lat_off",
                        "ang_off",
                    ],
                },
                "action": {
                    "type": "ContinuousAction",
                    "steering_range": [-np.pi / 3, np.pi / 3],
                    "longitudinal": True,
                    "lateral": True,
                    "dynamical": True,
                },
            }
        )
        #return
        return config