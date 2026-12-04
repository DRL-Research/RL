from __future__ import annotations

import logging

import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from src import project_globals
from src.model.agent_handler import Driver
from src.model.master_model import MasterModel
from src.project_globals import rollout_buffers
from src.training.general_utils import (
    ensure_tensor,
    get_agent_values_from_observation,
    get_scaler_action_and_action_array,
    sanitize_float_vector,
)
from src.training.rollout_buffer_utils import reset_all_buffers
from src.training.team_reward import TeamReward


def reshape_drivers_states(all_drivers_states):
    all_drivers_states = (
        all_drivers_states.reshape(-1)
        if isinstance(all_drivers_states, np.ndarray) and len(all_drivers_states.shape) == 2
        else all_drivers_states
    )
    return all_drivers_states


# ── Master 25-D observations (same packing as ``run_proto_action_sweep``) ────


def _pad_vec(vec: np.ndarray, size: int) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    out = np.zeros(size, dtype=np.float32)
    out[: min(size, len(arr))] = arr[: min(size, len(arr))]
    return out


def _normalize_kinematics4(state: np.ndarray) -> np.ndarray:
    out = np.asarray(state, dtype=np.float32).copy()
    out[0:2] /= MasterModel.POSITION_SCALE
    out[2:4] /= MasterModel.SPEED_SCALE
    return out


def _master_slot(vec: np.ndarray, identifier: float, slot_vec_dim: int) -> np.ndarray:
    return np.concatenate([_pad_vec(vec, slot_vec_dim), np.asarray([identifier], dtype=np.float32)])


def _infer_slot_vec_dim(global_emb: np.ndarray, experiment) -> int:
    ge = int(np.asarray(global_emb, dtype=np.float32).reshape(-1).shape[0])
    if experiment is not None:
        emb = int(getattr(experiment, "EMBEDDING_SIZE", ge))
        return max(4, emb)
    return max(4, ge)


def _num_master_slots(experiment) -> int:
    return int(getattr(experiment, "NUM_MASTER_SLOTS", 5)) if experiment is not None else 5


def _normalize_agent_kinematics(car_state: np.ndarray, experiment) -> np.ndarray:
    st = np.asarray(car_state, dtype=np.float32).reshape(-1)
    if experiment is not None and getattr(experiment, "NORMALIZE_AGENT_OBS", False):
        return _normalize_kinematics4(st[:4])
    return st[:4].astype(np.float32)


def _build_local_master_input(
    global_emb: np.ndarray,
    group_states: np.ndarray,
    experiment=None,
) -> np.ndarray:
    slot_vec_dim = _infer_slot_vec_dim(global_emb, experiment)
    num_slots = _num_master_slots(experiment)
    ge = np.asarray(global_emb, dtype=np.float32).reshape(-1)
    norm_master = MasterModel.NORMALIZE_INPUTS or (
        experiment is not None and getattr(experiment, "NORMALIZE_MASTER_INPUTS", False)
    )

    slots = [_master_slot(ge, 1.0, slot_vec_dim)]
    for row in np.asarray(group_states, dtype=np.float32):
        st = _normalize_kinematics4(row[:4]) if norm_master else np.asarray(row[:4], dtype=np.float32)
        slots.append(_master_slot(st, 0.0, slot_vec_dim))
    while len(slots) < num_slots:
        slots.append(np.zeros(slot_vec_dim + 1, dtype=np.float32))
    return np.concatenate(slots[:num_slots]).astype(np.float32)


def _build_global_master_input(
    lm1_emb: np.ndarray,
    lm2_emb=None,
    experiment=None,
    *extra_lm_embs: np.ndarray,
) -> np.ndarray:
    """Pack local-master embeddings into the GM input (one slot per LM, id=1).

    Backward compatible: the classic 2-LM call ``_build_global_master_input(lm1,
    lm2, experiment)`` is unchanged. To support N local masters pass a list/tuple
    of embeddings as the first argument, e.g. ``_build_global_master_input([e0,
    e1, e2, ...], experiment=exp)`` — the hierarchy then scales to more masters.
    """
    # Normalise the call into a flat list of LM embeddings + the experiment.
    if isinstance(lm1_emb, (list, tuple)):
        lm_embs = list(lm1_emb)
        if lm2_emb is not None and experiment is None:
            experiment = lm2_emb
    else:
        lm_embs = [lm1_emb]
        if lm2_emb is not None:
            lm_embs.append(lm2_emb)
        if extra_lm_embs:
            lm_embs.extend(extra_lm_embs)

    slot_vec_dim = max(_infer_slot_vec_dim(e, experiment) for e in lm_embs)
    num_slots = _num_master_slots(experiment)
    slots = [
        _master_slot(np.asarray(e, dtype=np.float32).reshape(-1), 1.0, slot_vec_dim)
        for e in lm_embs[:num_slots]
    ]
    while len(slots) < num_slots:
        slots.append(np.zeros(slot_vec_dim + 1, dtype=np.float32))
    return np.concatenate(slots[:num_slots]).astype(np.float32)


def _unwrap_driver(env):
    """Walk MultiEnvWrapper → DummyVecEnv → … until we reach ``Driver`` (has ``highway_env``)."""
    cur = env
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if getattr(cur, "highway_env", None) is not None:
            return cur
        if hasattr(cur, "current") and cur.current is not None:
            cur = cur.current
        elif getattr(cur, "envs", None):
            cur = cur.envs[0]
        elif getattr(cur, "env", None) is not None:
            cur = cur.env
        else:
            break
    raise TypeError(
        f"Could not unwrap to Driver from {type(env).__name__}; "
        "expected a chain ending in an object with highway_env."
    )


def _states_matrix(driver: Driver, prepared) -> np.ndarray:
    arr = np.asarray(prepared, dtype=np.float32).reshape(-1)
    n = arr.shape[0] // 4
    return arr.reshape(n, 4)


def _pad_states_mat_rows(states_mat: np.ndarray, cars_amount: int) -> np.ndarray:
    """Ensure shape (cars_amount, 4); highway vectors can be shorter than experiment.CARS_AMOUNT."""
    sm = np.asarray(states_mat, dtype=np.float32).reshape(-1, 4)
    n = sm.shape[0]
    ca = int(cars_amount)
    if n >= ca:
        return sm[:ca].copy()
    out = np.zeros((ca, 4), dtype=np.float32)
    out[:n] = sm
    return out


def _sync_arrival_flags_length(experiment) -> None:
    """Buffers assume experiment.CARS_AMOUNT; env resets may resize flags to len(controlled_vehicles)."""
    target = int(getattr(experiment, "CARS_AMOUNT", len(project_globals.after_is_arrived_flags)))
    f = project_globals.after_is_arrived_flags
    if len(f) == target:
        return
    if len(f) < target:
        project_globals.after_is_arrived_flags = list(f) + [False] * (target - len(f))
    else:
        project_globals.after_is_arrived_flags = list(f[:target])


def _build_agent_obs_list(states_mat: np.ndarray, lm1_emb, lm2_emb, experiment) -> list[np.ndarray]:
    apm = int(getattr(experiment, "AGENTS_PER_LOCAL_MASTER", 3))
    out = []
    le = np.asarray(lm1_emb, dtype=np.float32).reshape(-1)
    ri = np.asarray(lm2_emb, dtype=np.float32).reshape(-1)
    for i in range(states_mat.shape[0]):
        emb = le if i < apm else ri
        cs = _normalize_agent_kinematics(states_mat[i], experiment)
        out.append(np.concatenate([cs.reshape(-1), emb]).astype(np.float32))
    return out


def run_episode(experiment, total_steps, env, master_model, agent_model, train_both, training_master):
    """Legacy single-vector master rollout (expects Driver wired with ``master_model``)."""
    all_rewards, actions_per_episode = [], []
    steps_counter, episode_sum_of_rewards = 0, 0
    crashed = False

    car_observations, _ = env.reset()
    done, truncated = False, False

    while not done and not truncated:
        steps_counter += 1

        all_drivers_states = env.env.current_state

        embedding, value, log_prob = master_model.get_proto_action(ensure_tensor(all_drivers_states))

        actions = Driver.get_action(
            agent_model,
            car_observations,
            total_steps,
            experiment.EXPLORATION_EXPLOITATION_THRESHOLD,
        )

        cars_scalar_action, cars_action_arrays = [], []
        for action in actions:
            car_scalar_action, car_action_array = get_scaler_action_and_action_array(action)
            cars_scalar_action.append(car_scalar_action)
            cars_action_arrays.append(car_action_array)

        cars_values, cars_log_probas = [], []
        if train_both or not training_master:
            for car_index in range(len(car_observations)):
                car_values, car_log_prob = get_agent_values_from_observation(
                    np.array(car_observations[car_index], dtype=np.float32),
                    cars_action_arrays[car_index],
                    agent_model,
                )
                cars_values.append(car_values)
                cars_log_probas.append(car_log_prob)

        env.render()

        action_tuple = tuple(cars_scalar_action)
        cars_next_obs, reward, done, truncated, info = env.step(action_tuple)
        episode_sum_of_rewards += reward
        all_rewards.append(reward)

        if done and info.get("crashed", False):
            crashed = True

        done_flag = bool(done or truncated)

        all_drivers_states = (
            all_drivers_states.reshape(-1)
            if isinstance(all_drivers_states, np.ndarray) and len(all_drivers_states.shape) == 2
            else all_drivers_states
        )

        if train_both:
            for car_index in range(len(project_globals.after_is_arrived_flags)):
                if not project_globals.after_is_arrived_flags[car_index]:
                    rollout_buffers[car_index].add(
                        np.array(car_observations[car_index], dtype=np.float32),
                        cars_action_arrays[car_index],
                        reward,
                        done_flag,
                        cars_values[car_index],
                        cars_log_probas[car_index],
                    )
            master_model.rollout_buffer.add(all_drivers_states, embedding, reward, done_flag, value, log_prob)
        elif training_master:
            master_model.rollout_buffer.add(all_drivers_states, embedding, reward, done_flag, value, log_prob)
        else:
            for car_index in range(len(project_globals.after_is_arrived_flags)):
                if not project_globals.after_is_arrived_flags[car_index]:
                    rollout_buffers[car_index].add(
                        np.array(car_observations[car_index], dtype=np.float32),
                        cars_action_arrays[car_index],
                        reward,
                        done_flag,
                        cars_values[car_index],
                        cars_log_probas[car_index],
                    )

        car_observations = cars_next_obs

    return episode_sum_of_rewards, actions_per_episode, steps_counter, crashed


def _run_episode_hierarchical(
    episode_idx: int,
    total_steps: int,
    env,
    master_model,
    agent_model,
    experiment,
    *,
    train_both: bool,
    training_local_master: bool,
    training_agent: bool,
    training_global_master: bool,
    collect_bootstrap: bool,
):
    drv = _unwrap_driver(env)
    hw = drv.highway_env

    master_model.rollout_buffer.reset()
    reset_all_buffers()

    raw_obs, info = hw.reset()
    prepared = drv._prepare_state_for_master(raw_obs)
    drv.current_state = prepared
    states_mat = _pad_states_mat_rows(_states_matrix(drv, prepared), experiment.CARS_AMOUNT)
    states_mat = np.nan_to_num(states_mat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    _sync_arrival_flags_length(experiment)

    global_emb_prev = np.zeros(experiment.EMBEDDING_SIZE, dtype=np.float32)

    episode_sum_of_rewards = 0.0
    actions_per_episode = []
    steps_counter = 0
    crashed = False
    done = truncated = False

    warmup_eps = int(getattr(experiment, "WARMUP_EPISODES", 0))

    fill_lm = train_both or training_local_master
    fill_gm = train_both or training_global_master
    fill_agents = train_both or training_agent

    bootstrap_snap = {}

    reward_mode = getattr(experiment, "AGENT_REWARD_MODE", "global")

    while not done and not truncated:
        steps_counter += 1

        lm1_in = _build_local_master_input(global_emb_prev, states_mat[: experiment.AGENTS_PER_LOCAL_MASTER], experiment)
        lm2_in = _build_local_master_input(
            global_emb_prev,
            states_mat[experiment.AGENTS_PER_LOCAL_MASTER : experiment.CARS_AMOUNT],
            experiment,
        )

        lm1_emb, lv1, lp1 = master_model.get_proto_action(lm1_in)
        lm2_emb, lv2, lp2 = master_model.get_proto_action(lm2_in)
        gm_in = _build_global_master_input(lm1_emb, lm2_emb, experiment)
        gm_emb, gv, gp = master_model.get_proto_action(gm_in)

        lm1_emb = sanitize_float_vector(lm1_emb, dim=int(experiment.EMBEDDING_SIZE))
        lm2_emb = sanitize_float_vector(lm2_emb, dim=int(experiment.EMBEDDING_SIZE))
        gm_emb = sanitize_float_vector(gm_emb, dim=int(experiment.EMBEDDING_SIZE))

        car_observations = _build_agent_obs_list(states_mat, lm1_emb, lm2_emb, experiment)
        _sid = int(experiment.STATE_INPUT_SIZE)
        car_observations = [sanitize_float_vector(o, dim=_sid) for o in car_observations]

        use_random = warmup_eps > 0 and episode_idx <= warmup_eps
        if use_random:
            actions = [np.array([np.random.randint(0, 2)], dtype=np.int64) for _ in car_observations]
            cars_values, cars_log_probas = [], []
            if fill_agents:
                for car_index in range(len(car_observations)):
                    car_values, car_log_prob = get_agent_values_from_observation(
                        np.array(car_observations[car_index], dtype=np.float32),
                        actions[car_index],
                        agent_model,
                    )
                    cars_values.append(car_values)
                    cars_log_probas.append(car_log_prob)
        else:
            actions = Driver.get_action(
                agent_model,
                car_observations,
                total_steps + steps_counter,
                experiment.EXPLORATION_EXPLOITATION_THRESHOLD,
            )
            cars_values, cars_log_probas = [], []
            if fill_agents:
                for car_index in range(len(car_observations)):
                    car_values, car_log_prob = get_agent_values_from_observation(
                        np.array(car_observations[car_index], dtype=np.float32),
                        actions[car_index],
                        agent_model,
                    )
                    cars_values.append(car_values)
                    cars_log_probas.append(car_log_prob)

        cars_scalar_action = []
        cars_action_arrays = []
        for action in actions:
            car_scalar_action, car_action_array = get_scaler_action_and_action_array(action)
            cars_scalar_action.append(car_scalar_action)
            cars_action_arrays.append(car_action_array)

        drv.render()

        action_tuple = tuple(cars_scalar_action)
        raw_next, reward, done, truncated, step_info = hw.step(action_tuple)
        episode_sum_of_rewards += float(reward)
        actions_per_episode.append(tuple(cars_scalar_action))

        # info["crashed"] is the ego only; count a crash of any controlled car.
        if done and any(getattr(v, "crashed", False) for v in drv._get_unwrapped_env().controlled_vehicles):
            crashed = True

        prepared_next = drv._prepare_state_for_master(raw_next)
        drv.current_state = prepared_next
        states_mat = _pad_states_mat_rows(_states_matrix(drv, prepared_next), experiment.CARS_AMOUNT)
        states_mat = np.nan_to_num(states_mat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        _sync_arrival_flags_length(experiment)

        terminal = bool(done or truncated)
        done_flag = terminal

        per_agent_rewards = step_info.get("agents_rewards")
        if per_agent_rewards is None or len(per_agent_rewards) < experiment.CARS_AMOUNT:
            per_agent_rewards = [float(reward)] * experiment.CARS_AMOUNT

        gm_r = float(reward)
        lm1_r = min(float(x) for x in per_agent_rewards[: experiment.AGENTS_PER_LOCAL_MASTER])
        lm2_r = min(float(x) for x in per_agent_rewards[experiment.AGENTS_PER_LOCAL_MASTER :])
        if reward_mode == "global":
            lm1_r = lm2_r = gm_r

        if fill_lm and len(project_globals.local_master_rollout_buffers) >= 2:
            project_globals.local_master_rollout_buffers[0].add(
                lm1_in,
                lm1_emb,
                lm1_r,
                done_flag,
                lv1,
                lp1,
            )
            project_globals.local_master_rollout_buffers[1].add(
                lm2_in,
                lm2_emb,
                lm2_r,
                done_flag,
                lv2,
                lp2,
            )
        if fill_gm and project_globals.global_master_rollout_buffer is not None:
            project_globals.global_master_rollout_buffer.add(
                gm_in,
                gm_emb,
                gm_r,
                done_flag,
                gv,
                gp,
            )

        if fill_agents:
            for car_index in range(len(project_globals.after_is_arrived_flags)):
                if not project_globals.after_is_arrived_flags[car_index]:
                    ar = gm_r if reward_mode == "global" else (
                        lm1_r if car_index < experiment.AGENTS_PER_LOCAL_MASTER else lm2_r
                    )
                    rollout_buffers[car_index].add(
                        np.array(car_observations[car_index], dtype=np.float32),
                        cars_action_arrays[car_index],
                        ar,
                        done_flag,
                        cars_values[car_index],
                        cars_log_probas[car_index],
                    )

        global_emb_prev = gm_emb.copy()

        if collect_bootstrap:
            lm1_b = _build_local_master_input(global_emb_prev, states_mat[: experiment.AGENTS_PER_LOCAL_MASTER], experiment)
            lm2_b = _build_local_master_input(
                global_emb_prev,
                states_mat[experiment.AGENTS_PER_LOCAL_MASTER : experiment.CARS_AMOUNT],
                experiment,
            )
            e1_b, _, _ = master_model.get_proto_action(lm1_b)
            e2_b, _, _ = master_model.get_proto_action(lm2_b)
            e1_b = sanitize_float_vector(e1_b, dim=int(experiment.EMBEDDING_SIZE))
            e2_b = sanitize_float_vector(e2_b, dim=int(experiment.EMBEDDING_SIZE))
            gm_b = _build_global_master_input(e1_b, e2_b, experiment)
            agent_boot = _build_agent_obs_list(states_mat, e1_b, e2_b, experiment)
            bootstrap_snap = {
                "last_lm1_obs": lm1_b,
                "last_lm2_obs": lm2_b,
                "last_gm_obs": gm_b,
                "last_agent_obs": [
                    sanitize_float_vector(o, dim=int(experiment.STATE_INPUT_SIZE)) for o in agent_boot
                ],
                "last_done": terminal,
            }

    arrived = sum(
        1
        for v in drv._get_unwrapped_env().controlled_vehicles
        if getattr(v, "is_arrived", False)
    )
    arrival_rate = 100.0 * arrived / max(1, experiment.CARS_AMOUNT)

    if collect_bootstrap and not bootstrap_snap:
        lm1_b = _build_local_master_input(global_emb_prev, states_mat[: experiment.AGENTS_PER_LOCAL_MASTER], experiment)
        lm2_b = _build_local_master_input(
            global_emb_prev,
            states_mat[experiment.AGENTS_PER_LOCAL_MASTER : experiment.CARS_AMOUNT],
            experiment,
        )
        e1, _, _ = master_model.get_proto_action(lm1_b)
        e2, _, _ = master_model.get_proto_action(lm2_b)
        e1 = sanitize_float_vector(e1, dim=int(experiment.EMBEDDING_SIZE))
        e2 = sanitize_float_vector(e2, dim=int(experiment.EMBEDDING_SIZE))
        gm_b = _build_global_master_input(e1, e2, experiment)
        agent_boot = _build_agent_obs_list(states_mat, e1, e2, experiment)
        bootstrap_snap = {
            "last_lm1_obs": lm1_b,
            "last_lm2_obs": lm2_b,
            "last_gm_obs": gm_b,
            "last_agent_obs": [
                sanitize_float_vector(o, dim=int(experiment.STATE_INPUT_SIZE)) for o in agent_boot
            ],
            "last_done": True,
        }

    return (
        episode_sum_of_rewards,
        actions_per_episode,
        steps_counter,
        crashed,
        arrival_rate,
        bootstrap_snap if collect_bootstrap else {},
    )


# ── Single-Master (paper MAPS) path ──────────────────────────────────────────


def _vehicle_kinematics(vehicle, features_range: dict) -> np.ndarray:
    """[x, y, vx, vy] scaled like highway-env Kinematics (normalize=True, clip=True)."""
    if getattr(vehicle, "is_arrived", False):
        return np.zeros(4, dtype=np.float32)
    raw = np.array(
        [vehicle.position[0], vehicle.position[1], vehicle.velocity[0], vehicle.velocity[1]],
        dtype=np.float32,
    )
    out = np.zeros(4, dtype=np.float32)
    for k, name in enumerate(("x", "y", "vx", "vy")):
        lo, hi = features_range.get(name, (-1.0, 1.0))
        out[k] = np.clip(2.0 * (raw[k] - lo) / (hi - lo) - 1.0, -1.0, 1.0)
    return out


# E6 intention code in the Master slot's id field: ordinal in path length through the junction;
# 0 = no intention announced (absent car, or --intent off).
INTENT_CODE = {"right": 1.0 / 3.0, "straight": 2.0 / 3.0, "left": 1.0}


def _intent_code(vehicle) -> float:
    return float(INTENT_CODE.get(getattr(vehicle, "intent_turn", None), 0.0))


def _single_master_views(drv: Driver, experiment):
    """
    Build the paper's Master input directly from the simulator (not from the
    observer-centric Kinematics rows, whose order is by distance to car 0).

    Slots: controlled vehicles in fixed index order (slot i ↔ Worker i), then
    background vehicles (if MASTER_SEES_BACKGROUND) by distance to the origin,
    zero-padded / truncated to NUM_MASTER_SLOTS. Each slot is [x, y, vx, vy, id=0].

    Returns (master_input[MASTER_OBS_DIM], controlled_states[CARS_AMOUNT, 4], n_background_observed).
    """
    env = drv._get_unwrapped_env()
    frange = (env.config.get("observation") or {}).get("features_range") or {}
    ctrl = list(env.controlled_vehicles)
    ctrl_states = np.zeros((int(experiment.CARS_AMOUNT), 4), dtype=np.float32)
    for i, v in enumerate(ctrl[: int(experiment.CARS_AMOUNT)]):
        ctrl_states[i] = _vehicle_kinematics(v, frange)

    # E6 (--intent -> env config "intent_obs"): the slot's id field carries the car's announced
    # turn (INTENT_CODE); otherwise it stays 0.0 as in every earlier run.
    intent = bool(env.config.get("intent_obs", False))
    ids = [_intent_code(v) if intent else 0.0 for v in ctrl[: int(experiment.CARS_AMOUNT)]]
    rows = [ctrl_states[i] for i in range(ctrl_states.shape[0])]
    ids += [0.0] * (len(rows) - len(ids))
    n_bg = 0
    if getattr(experiment, "MASTER_SEES_BACKGROUND", True):
        ctrl_ids = {id(v) for v in ctrl}
        bg = [v for v in env.road.vehicles if id(v) not in ctrl_ids]
        bg.sort(key=lambda v: float(np.linalg.norm(v.position)))
        for v in bg:
            rows.append(_vehicle_kinematics(v, frange))
            ids.append(_intent_code(v) if intent else 0.0)
            n_bg += 1

    num_slots = _num_master_slots(experiment)
    # Single-Master slots only ever hold 4-D vehicle states (no sub-master
    # embeddings), so the slot width is fixed and independent of d.
    slot_vec_dim = int(getattr(experiment, "AGENT_STATE_SIZE", 4))
    norm_master = MasterModel.NORMALIZE_INPUTS or getattr(experiment, "NORMALIZE_MASTER_INPUTS", False)
    slots = []
    for r, ident in zip(rows[:num_slots], ids[:num_slots]):
        st = _normalize_kinematics4(r) if norm_master else r
        # an arrived / absent car (all-zero state) carries no intention either
        slots.append(_master_slot(st, ident if np.any(st != 0) else 0.0, slot_vec_dim))
    while len(slots) < num_slots:
        slots.append(np.zeros(slot_vec_dim + 1, dtype=np.float32))
    master_in = np.concatenate(slots).astype(np.float32)
    return master_in, ctrl_states, min(n_bg, max(0, num_slots - ctrl_states.shape[0]))


def _single_agent_obs(ctrl_states: np.ndarray, z: np.ndarray, experiment) -> list[np.ndarray]:
    sid = int(experiment.STATE_INPUT_SIZE)
    z = np.asarray(z, dtype=np.float32).reshape(-1)
    return [
        sanitize_float_vector(
            np.concatenate([_normalize_agent_kinematics(ctrl_states[i], experiment), z]), dim=sid
        )
        for i in range(ctrl_states.shape[0])
    ]


def _noisy(states: np.ndarray, experiment, frange: dict) -> np.ndarray:
    """Eval-time Gaussian sensing noise (metres, m/s) in normalised feature units."""
    sp = float(getattr(experiment, "OBS_NOISE_POS", 0.0))
    sv = float(getattr(experiment, "OBS_NOISE_VEL", 0.0))
    if sp <= 0 and sv <= 0:
        return states
    out = np.array(states, dtype=np.float32, copy=True)
    live = np.any(out != 0, axis=-1)          # arrived / padded rows stay exactly zero
    scale = np.array([
        sp * 2.0 / (frange.get("x", (-100, 100))[1] - frange.get("x", (-100, 100))[0]),
        sp * 2.0 / (frange.get("y", (-100, 100))[1] - frange.get("y", (-100, 100))[0]),
        sv * 2.0 / (frange.get("vx", (-20, 20))[1] - frange.get("vx", (-20, 20))[0]),
        sv * 2.0 / (frange.get("vy", (-20, 20))[1] - frange.get("vy", (-20, 20))[0]),
    ], dtype=np.float32)
    out[..., :4] += np.random.normal(size=out[..., :4].shape).astype(np.float32) * scale * live[..., None]
    return np.clip(out, -1.0, 1.0)


def _run_episode_single(
    episode_idx: int,
    total_steps: int,
    env,
    master_model,
    agent_model,
    experiment,
    *,
    training_master: bool,
    training_agent: bool,
    on_step=None,
):
    """
    One episode of the paper's MAPS: one Master, one shared z_t per step.

    Unlike the two-level path, buffers are NOT reset per episode: they are filled
    for EPISODE_AMOUNT_FOR_TRAIN episodes and reset by the training step.
    ``episode_start`` is stored with SB3 semantics (True on an episode's first
    transition) so GAE does not leak across episode boundaries.
    """
    drv = _unwrap_driver(env)
    hw = drv.highway_env
    hw.reset()
    _sync_arrival_flags_length(experiment)
    inner = drv._get_unwrapped_env()

    master_buf = (
        project_globals.local_master_rollout_buffers[0]
        if project_globals.local_master_rollout_buffers else None
    )
    emb_dim = int(experiment.EMBEDDING_SIZE)
    warmup_eps = int(getattr(experiment, "WARMUP_EPISODES", 0))
    z_override = getattr(experiment, "PROTO_PLAN_OVERRIDE", None)  # None | 'zero' | 'random'
    _stab = getattr(experiment, "STAB", None)
    # --diff-z: reparameterised Master sampling + per-transition (s_t, eps_t, sigma_t) side
    # store on each Worker buffer. Training only, and only with a real channel.
    diff_z = bool(getattr(_stab, "diff_z", False)) and training_agent and z_override is None

    master_in, ctrl_states, n_bg = _single_master_views(drv, experiment)
    frange = (inner.config.get("observation") or {}).get("features_range") or {}
    z_latency = int(getattr(experiment, "Z_LATENCY", 0))      # Workers act on z from k steps ago
    z_loss_p = float(getattr(experiment, "Z_LOSS_P", 0.0))    # iid broadcast loss, Workers hold last z
    z_history: list[np.ndarray] = []
    z_held = None
    n_lost = 0
    episode_sum_of_rewards = 0.0
    actions_per_episode = []
    steps_counter = 0
    crashed = False
    done = truncated = False
    first_add_agent = [True] * int(experiment.CARS_AMOUNT)
    first_add_master = True
    team = TeamReward(
        getattr(experiment, "MASTER_REWARD_MODE", "step_min"), int(experiment.CARS_AMOUNT),
        beta=float(getattr(experiment, "SOFTMIN_BETA", 0.05)),
        alpha=float(getattr(experiment, "CVAR_ALPHA", 0.34)),
    )
    worker_own = getattr(experiment, "WORKER_REWARD", "team") == "own"
    shaped_return = 0.0

    while not done and not truncated:
        steps_counter += 1
        m_in = master_in
        if getattr(experiment, "OBS_NOISE_POS", 0.0) or getattr(experiment, "OBS_NOISE_VEL", 0.0):
            slots = master_in.reshape(_num_master_slots(experiment), -1).copy()
            slots[:, :4] = _noisy(slots[:, :4], experiment, frange)
            m_in = slots.reshape(-1)
        dz_row = None
        if diff_z:
            z, mv, mlp, dz_s, dz_eps, dz_sig = master_model.get_proto_action_reparam(m_in)
            dz_row = (dz_s, dz_eps, dz_sig)
        else:
            z, mv, mlp = master_model.get_proto_action(m_in)
        z = sanitize_float_vector(z, dim=emb_dim)
        if z_override == "zero":
            z = np.zeros(emb_dim, dtype=np.float32)
        elif z_override == "random":
            z = np.random.uniform(-1.0, 1.0, size=emb_dim).astype(np.float32)

        # What the Workers actually receive (V2I imperfections; eval-time only).
        z_history.append(z)
        z_rx = z_history[max(0, len(z_history) - 1 - z_latency)]
        if z_loss_p > 0 and z_held is not None and np.random.random() < z_loss_p:
            z_rx = z_held
            n_lost += 1
        z_held = z_rx

        car_observations = _single_agent_obs(_noisy(ctrl_states, experiment, frange), z_rx, experiment)

        if warmup_eps > 0 and episode_idx <= warmup_eps:
            actions = [np.array([np.random.randint(0, 2)], dtype=np.int64) for _ in car_observations]
        elif training_agent and getattr(experiment, "WORKER_SAMPLE_ACTIONS", False):
            # Optional (--worker-sample): on-policy sampled Worker actions during training.
            actions = [agent_model.predict(o, deterministic=False)[0] for o in car_observations]
        else:
            actions = Driver.get_action(
                agent_model, car_observations, total_steps + steps_counter,
                experiment.EXPLORATION_EXPLOITATION_THRESHOLD,
            )
        cars_values, cars_log_probas = [], []
        if training_agent:
            for car_index in range(len(car_observations)):
                v, lp = get_agent_values_from_observation(
                    np.array(car_observations[car_index], dtype=np.float32),
                    actions[car_index], agent_model,
                )
                cars_values.append(v)
                cars_log_probas.append(lp)

        cars_scalar_action, cars_action_arrays = [], []
        for action in actions:
            s, a = get_scaler_action_and_action_array(action)
            cars_scalar_action.append(s)
            cars_action_arrays.append(a)

        # Flags BEFORE the step: an agent that has already arrived contributes no transition.
        arrived_before = list(project_globals.after_is_arrived_flags)

        drv.render()
        _, reward, done, truncated, step_info = hw.step(tuple(cars_scalar_action))
        reward = float(reward)
        episode_sum_of_rewards += reward
        actions_per_episode.append(tuple(cars_scalar_action))
        # info["crashed"] is the ego (controlled_vehicles[0]) only; count any controlled car.
        if done and any(getattr(v, "crashed", False) for v in inner.controlled_vehicles):
            crashed = True
        _sync_arrival_flags_length(experiment)

        per_vehicle = list(step_info.get("agents_rewards") or [reward] * int(experiment.CARS_AMOUNT))
        active = [not f for f in arrived_before[: int(experiment.CARS_AMOUNT)]]
        team_r = team.step(per_vehicle[: int(experiment.CARS_AMOUNT)], active, reward)
        shaped_return += team_r

        if training_master and master_buf is not None:
            master_buf.add(master_in, z, team_r, first_add_master, mv, mlp)
            first_add_master = False
        if training_agent:
            for car_index in range(len(car_observations)):
                if arrived_before[car_index]:
                    continue
                rollout_buffers[car_index].add(
                    np.array(car_observations[car_index], dtype=np.float32),
                    cars_action_arrays[car_index],
                    float(per_vehicle[car_index]) if worker_own else team_r,
                    first_add_agent[car_index],
                    cars_values[car_index],
                    cars_log_probas[car_index],
                )
                first_add_agent[car_index] = False
                if diff_z:
                    from src.training.training_loop_utils import diffz_store
                    # z is recomputable only if the Worker saw this step's own z
                    diffz_store(rollout_buffers[car_index]).append(dz_row if z_rx is z else None)

        master_in, ctrl_states, n_bg_now = _single_master_views(drv, experiment)
        if on_step is not None:
            on_step(inner, steps_counter, z, tuple(cars_scalar_action), step_info)

    arrived = sum(1 for v in inner.controlled_vehicles if getattr(v, "is_arrived", False))
    arrival_rate = 100.0 * arrived / max(1, experiment.CARS_AMOUNT)

    z_b, _, _ = master_model.get_proto_action(master_in)
    z_b = sanitize_float_vector(z_b, dim=emb_dim)
    bootstrap = {
        "last_lm1_obs": master_in,
        "last_lm2_obs": None,
        "last_gm_obs": None,
        "last_agent_obs": _single_agent_obs(ctrl_states, z_b, experiment),
        # Time-limit truncation is bootstrapped; termination (crash / all arrived) is not.
        "last_done": bool(done),
    }
    episode_info = {
        "scenario_index": int(getattr(inner, "last_scenario_index", -1)),
        "static_placed": int(getattr(inner, "last_static_placed", -1)),
        "n_background_observed": int(n_bg),
        "steps": int(steps_counter),
        "truncated": bool(truncated and not done),
        "arrived": int(arrived),
        "team_return": float(shaped_return),
        "z_packets_lost": int(n_lost),
    }
    return episode_sum_of_rewards, actions_per_episode, steps_counter, crashed, arrival_rate, bootstrap, episode_info


def process_episode(
    episode_idx,
    total_steps,
    env,
    master_model,
    agent_model,
    experiment,
    train_both=False,
    training_master=False,
    *,
    training_local_master=None,
    training_agent=False,
    training_global_master=False,
    collect_bootstrap=False,
    **kwargs,
):
    """
    Unified entry used by ``training_handler`` (hierarchical flags) or legacy callers.

    Returns either a 5-tuple (legacy) or a 6-tuple ending with bootstrap dict when
    ``collect_bootstrap=True``.
    """
    kwargs.pop("training_master", None)

    logger.info("Episode %d", episode_idx)

    if getattr(experiment, "HIERARCHY_MODE", "two_level") == "single":
        out = _run_episode_single(
            episode_idx, total_steps, env, master_model, agent_model, experiment,
            training_master=bool(train_both or training_local_master or training_global_master),
            training_agent=bool(train_both or training_agent),
            on_step=kwargs.get("on_step"),
        )
        reward, actions, steps, crashed, arrival_rate, bootstrap, info = out
        logger.info("Episode %d ended with %s | arrival≈%.1f%%", episode_idx,
                    "Collision" if crashed else "Success", arrival_rate)
        if collect_bootstrap:
            return reward, actions, steps, crashed, arrival_rate, bootstrap, info
        return reward, actions, steps, crashed, arrival_rate

    hierarchical = training_local_master is not None or training_global_master

    if hierarchical:
        out = _run_episode_hierarchical(
            episode_idx,
            total_steps,
            env,
            master_model,
            agent_model,
            experiment,
            train_both=train_both,
            training_local_master=bool(training_local_master),
            training_agent=training_agent,
            training_global_master=training_global_master,
            collect_bootstrap=collect_bootstrap,
        )
        reward = out[0]
        actions = out[1]
        steps = out[2]
        crashed = out[3]
        arrival_rate = out[4]
        bootstrap = out[5]
        status = "Collision" if crashed else "Success"
        logger.info("Episode %d ended with %s | arrival≈%.1f%%", episode_idx, status, arrival_rate)
        if collect_bootstrap:
            return reward, actions, steps, crashed, arrival_rate, bootstrap
        return reward, actions, steps, crashed, arrival_rate

    master_model.rollout_buffer.reset()
    reset_all_buffers()

    reward, actions, steps, crashed = run_episode(
        experiment,
        total_steps,
        env,
        master_model,
        agent_model,
        train_both=train_both,
        training_master=training_master,
    )
    status = "Collision" if crashed else "Success"
    logger.info("Episode %d ended with %s", episode_idx, status)
    arrival_rate = 0.0
    try:
        inner = _unwrap_driver(env)._get_unwrapped_env()
        arrived = sum(1 for v in inner.controlled_vehicles if getattr(v, "is_arrived", False))
        arrival_rate = 100.0 * arrived / max(1, experiment.CARS_AMOUNT)
    except Exception:
        pass

    if collect_bootstrap:
        drv = _unwrap_driver(env)
        raw_obs, _ = drv.highway_env.reset()
        prepared = drv._prepare_state_for_master(raw_obs)
        sm = _states_matrix(drv, prepared)
        zero_gm = np.zeros(experiment.EMBEDDING_SIZE, dtype=np.float32)
        lm1_in = _build_local_master_input(zero_gm, sm[: experiment.AGENTS_PER_LOCAL_MASTER], experiment)
        lm2_in = _build_local_master_input(
            zero_gm,
            sm[experiment.AGENTS_PER_LOCAL_MASTER : experiment.CARS_AMOUNT],
            experiment,
        )
        e1, _, _ = master_model.get_proto_action(lm1_in)
        e2, _, _ = master_model.get_proto_action(lm2_in)
        gm_in = _build_global_master_input(e1, e2, experiment)
        agent_obs = _build_agent_obs_list(sm, e1, e2, experiment)
        bootstrap = {
            "last_lm1_obs": lm1_in,
            "last_lm2_obs": lm2_in,
            "last_gm_obs": gm_in,
            "last_agent_obs": [np.asarray(o, dtype=np.float32).reshape(-1) for o in agent_obs],
            "last_done": False,
        }
        return reward, actions, steps, crashed, arrival_rate, bootstrap

    return reward, actions, steps, crashed, arrival_rate


def build_local_master_input(global_emb: np.ndarray, group_states: np.ndarray, experiment=None) -> np.ndarray:
    return _build_local_master_input(global_emb, group_states, experiment)


def build_global_master_input(lm1_emb: np.ndarray, lm2_emb: np.ndarray, experiment=None) -> np.ndarray:
    return _build_global_master_input(lm1_emb, lm2_emb, experiment)
