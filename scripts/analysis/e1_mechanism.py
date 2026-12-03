"""E1: what does the Master's z do? Mechanism analysis on the P10 checkpoints (eval-only).

Spec: docs/reports/2026-12-03/e1/E1_PREREG.md (pre-registered; deviations in its section 5).

  # one (arm, seed, split) job: both eval passes, counterfactual z, t=0 features
  ~/.venvs/maps-resub/bin/python scripts/analysis/e1_mechanism.py collect --arm M2_plain --seed 100 --split id
  # every job, up to 8 worker processes (skips jobs that already have DONE)
  ~/.venvs/maps-resub/bin/python scripts/analysis/e1_mechanism.py run --workers 8 [--smoke]
  # statistics, figures, results/E1/analysis.json, docs/reports/2026-12-03/e1/REPORT_E1.md
  ~/.venvs/maps-resub/bin/python scripts/analysis/e1_mechanism.py analyse

Episodes are the P10 ones: eval_manifests/SCH/eval_{id,all}.csv, reps 0..2 (rep r plays hidden
value index r % 3), the same per-row seeding as scripts/eval_job.py (run_baseline), the same
greedy policy (QMixLearner._qvals / greedy_act). Nothing in src/ or highwayenv/ is changed: the
analysis wraps the learner and env from the outside.

Pass A (Master z): the eval_job policy, step for step. Per step it also recomputes z and Q from
the global state through our own code path and records the max |difference| (sanity: must be 0),
and at decision steps t <= 10 (0-based) runs the E1a / S5 counterfactuals. Episode success must
equal P10's eval episodes.csv row for row (sanity: eval determinism).
Pass B (shuffled z, E1c): episode k is replayed with the z sequence recorded in pass A for episode
DERANGE[k] (a fixed derangement, the same for every arm and seed), at the same step index, holding
the donor's last z when the donor episode is shorter. Workers' own observations are unchanged.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from src.experiment.scenario_registry import layout_env_vars  # noqa: E402

os.environ.update(layout_env_vars("SCH"))   # MAPS_N_CTRL=3, MAPS_N_SLOTS=5 before src.baseline.common

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PY = os.path.expanduser("~/.venvs/maps-resub/bin/python")
P10 = os.path.join(_REPO, "results", "P10")
OUT = os.path.join(_REPO, "results", "E1")
REP = os.path.join(_REPO, "docs", "reports", "2026-12-03", "e1")
LAYOUT = "SCH"
SPLITS = {"id": "eval_id", "all": "eval_all"}
ARMS_Z = ["M2_plain", "C_randproj"]               # E1a / E1b / E1c (+ S1, S2)
SEEDS = {"M2_plain": list(range(100, 120)), "C_randproj": list(range(100, 120)), "vdn": list(range(100, 110))}
ALL_ARMS = ["M2_plain", "C_randproj", "vdn"]      # vdn: S1 probe only
T_MAX_CF = 10                                     # E1a: decision steps t = 0..10 (0-based)
CF_OFFSET = 10.0                                  # E1a: move car i 10 m closer to the centre
S5_OFFSETS = [-20.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0]   # metres, + = closer
TIE = 1e-6
N_HIDDEN = 3
DERANGE_SEED = 20261203
B = 10_000

# Action space (highwayenv/custom_action.py, CustomDiscreteAction with target_speeds [5, 10]):
#   0 = "SLOWER" (yield)  -> the "slow" group
#   1 = "FASTER" (go)     -> the "go" group
# One action per group, so "max Q within the group" is just that action's Q.
SLOW_ACTIONS = (0,)
GO_ACTIONS = (1,)


# ── counterfactual state shift (pure, unit-tested in tests/test_e1_mechanism.py) ──────────────

def scale_kinematics(raw4, frange: dict) -> np.ndarray:
    """[x, y, vx, vy] in metres, m/s -> the Master slot scaling of
    src.training.episode_utils._vehicle_kinematics (highway-env normalize=True, clip=True)."""
    raw4 = np.asarray(raw4, dtype=np.float32)
    out = np.zeros(4, dtype=np.float32)
    for k, name in enumerate(("x", "y", "vx", "vy")):
        lo, hi = frange.get(name, (-1.0, 1.0))
        out[k] = np.clip(2.0 * (raw4[k] - lo) / (hi - lo) - 1.0, -1.0, 1.0)
    return out


def shifted_slot(position, velocity, direction, offset_m: float, frange: dict) -> np.ndarray:
    """Scaled [x, y, vx, vy] of a car moved ``offset_m`` metres along the unit ``direction``
    (its lane heading, pointing toward the intersection centre for a car that has not yet
    entered), in raw world coordinates, speed and velocity unchanged."""
    u = np.asarray(direction, dtype=np.float64)
    u = u / max(np.linalg.norm(u), 1e-12)
    p = np.asarray(position, dtype=np.float64) + float(offset_m) * u
    return scale_kinematics([p[0], p[1], velocity[0], velocity[1]], frange)


def counterfactual_gs(gs, i: int, slot4) -> np.ndarray:
    """Global state (N_SLOTS*5,) with slot i's [x, y, vx, vy] replaced by ``slot4`` (id bit kept).
    Background slots keep their order (they are sorted by their own distance to the origin)."""
    from src.baseline.common import N_SLOTS, STATE_DIM
    g = np.array(gs, dtype=np.float32, copy=True).reshape(N_SLOTS, STATE_DIM + 1)
    g[i, :STATE_DIM] = slot4
    return g.reshape(-1)


def lane_direction(v) -> np.ndarray:
    """Unit heading of the car's current lane at its longitudinal position."""
    lane = v.lane
    s, _ = lane.local_coordinates(v.position)
    h = lane.heading_at(s)
    return np.array([np.cos(h), np.sin(h)])


def is_waiting(v) -> bool:
    """Controlled car that has not yet entered the intersection: on an incoming lane o{c} -> ir{c}
    (intersection_class._make_road) and not arrived."""
    if getattr(v, "is_arrived", False):
        return False
    li = getattr(v, "lane_index", None)
    return bool(li) and str(li[0]).startswith("o") and str(li[1]).startswith("ir")


# ── policy helpers ───────────────────────────────────────────────────────────────────────────

def load_learner(arm: str, seed: int):
    import torch
    from src.baseline.common import load_policy
    run_dir = os.path.join(P10, arm, f"seed_{seed}")
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    torch.set_num_threads(1)
    torch.manual_seed(0)                 # as eval_job.run_baseline
    policy = load_policy(run_dir, cfg)
    return policy.__self__, cfg


def q_from_z(learner, gs, ctrl, z):
    """Q (K, N_CTRL, 2) for K broadcast z's (K, d) with every Worker's own observation from (gs, ctrl)."""
    import torch
    from src.baseline.common import N_CTRL, local_obs
    o = torch.as_tensor(local_obs(gs, ctrl, learner.obs_kind, learner.agent_id))
    z = torch.as_tensor(np.asarray(z, dtype=np.float32)).view(-1, learner.z_dim)
    K = z.shape[0]
    with torch.no_grad():
        return learner.q(learner._with_z(o.unsqueeze(0).expand(K, -1, -1), z)).view(K, N_CTRL, 2).numpy()


def z_from_gs(learner, gs_batch):
    """z for raw (uncanonicalised) global states (K, 25), through the learner's own Master input path
    (rotation by the episode's canon k, set at the episode's first _qvals call)."""
    import torch
    from src.baseline.common import canon_gs
    s = np.asarray(gs_batch, dtype=np.float32)
    if learner.master_canon:
        s = canon_gs(s, learner._canon_k)
    with torch.no_grad():
        return learner._z(learner.master, torch.as_tensor(s)).numpy()


def slow_go_gap(q):
    """Q(slow) - Q(go), max within each group; q (..., 2)."""
    return q[..., list(SLOW_ACTIONS)].max(-1) - q[..., list(GO_ACTIONS)].max(-1)


def derangement(n: int, seed: int = DERANGE_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    while True:
        p = rng.permutation(n)
        if n < 2 or not np.any(p == np.arange(n)):
            return p


def manifest_rows(split: str) -> pd.DataFrame:
    m = pd.read_csv(os.path.join(_REPO, "eval_manifests", LAYOUT, f"{SPLITS[split]}.csv"))
    return m[m["rep"] < N_HIDDEN].reset_index(drop=True)   # default_reps for hidden layouts = 3


# ── collection ───────────────────────────────────────────────────────────────────────────────

def collect(arm: str, seed: int, split: str, limit: int = 0, identity_check: bool = False) -> dict:
    import torch
    from src.baseline.common import N_CTRL, BaselineEnv, env_config_for_layout, local_obs, run_episode
    from src.experiment.scenario_registry import scenario_set_for_layout

    out = os.path.join(OUT, arm, f"seed_{seed}", split)
    os.makedirs(out, exist_ok=True)
    t_start = time.time()
    learner, cfg = load_learner(arm, seed)
    a = cfg["args"]
    has_z = learner.has_master
    if has_z and learner.z_override != "none":
        raise SystemExit(f"{arm}: z_override {learner.z_override}")
    env = BaselineEnv(env_config_for_layout(LAYOUT, a), sees_background=not a.get("hide_background", False))
    inner = env.inner
    frange = (inner.config.get("observation") or {}).get("features_range") or {}
    man = manifest_rows(split)
    if limit:
        man = man.head(limit)
    p10 = pd.read_csv(os.path.join(P10, arm, f"seed_{seed}", f"{SPLITS[split]}_trained", "episodes.csv"))
    p10_succ = dict(zip(p10.episode_idx, p10.success))
    team = dict(team_mode=a.get("team_reward", "return_min"), softmin_beta=a.get("softmin_beta", 0.05),
                cvar_alpha=a.get("cvar_alpha", 0.34))

    def setup(m):
        s_ = int(m.env_seed)
        random.seed(s_)
        np.random.seed(s_)
        torch.manual_seed(s_)
        inner.config["scenario_set"] = scenario_set_for_layout(m.layout)
        inner.config["force_scenario_index"] = int(m.scenario_index)
        inner.config["hidden_bg_index"] = int(m.rep) % N_HIDDEN
        learner.episode_reset()

    ep_rows, z_seqs, feat0 = [], [], []
    cf_rows = []                  # E1a / S5 records: (episode, t, i, j, offset, gap)
    max_dq = max_dz = 0.0
    for k, m in enumerate(man.itertuples(index=False)):
        setup(m)
        st = {"t": 0, "z": [], "entry": [None] * N_CTRL, "feat0": None, "t0": None}

        def act(gs, ctrl, active, st=st, k=k):
            nonlocal max_dq, max_dz
            t = st["t"]
            vs = list(inner.controlled_vehicles)[:N_CTRL]
            if t == 0:
                pos = [np.asarray(v.position, float) for v in vs]
                spd = [max(float(np.linalg.norm(v.velocity)), 0.1) for v in vs]
                ttc = np.array([np.linalg.norm(p) / s_ for p, s_ in zip(pos, spd)])
                st["t0"] = {"ttc": ttc.tolist()}
            if has_z:
                q = learner._qvals(gs, ctrl)               # the eval_job path (sets canon k at t = 0)
                q = q.numpy().reshape(N_CTRL, 2)
                z = learner.last_z.copy()
                st["z"].append(z)
                z_re = z_from_gs(learner, gs[None])[0]   # our recomputation of the same z / Q
                q_re = q_from_z(learner, gs, ctrl, z_re[None])[0]
                max_dz = max(max_dz, float(np.abs(z_re - z).max()))
                max_dq = max(max_dq, float(np.abs(q_re - q).max()))
                if t == 0:
                    st["feat0"] = z
                waiting = [n for n, v in enumerate(vs) if is_waiting(v)]
                if t <= T_MAX_CF and len(waiting) >= 2:
                    base_gap = slow_go_gap(q)            # (N_CTRL,)
                    for i in waiting:
                        v = vs[i]
                        u = lane_direction(v)
                        slots = [shifted_slot(v.position, v.velocity, u, off, frange) for off in S5_OFFSETS]
                        gsb = np.stack([counterfactual_gs(gs, i, sl) for sl in slots])
                        zb = z_from_gs(learner, gsb)
                        gaps = np.stack([slow_go_gap(q_from_z(learner, gs, ctrl, zz[None])[0]) for zz in zb])
                        i0 = S5_OFFSETS.index(0.0)
                        max_dq = max(max_dq, float(np.abs(gaps[i0] - base_gap).max()))
                        for j in waiting:
                            if j == i:
                                continue
                            for oi, off in enumerate(S5_OFFSETS):
                                cf_rows.append((k, t, i, j, off, float(gaps[oi, j]), float(base_gap[j])))
                acts = q.argmax(-1).tolist()             # == learner.greedy_act
            else:
                if t == 0:
                    o = torch.as_tensor(local_obs(gs, ctrl, learner.obs_kind, learner.agent_id))
                    with torch.no_grad():
                        h = learner.q[:-1](o).numpy()     # last hidden layer, (N_CTRL, 128)
                    st["feat0"] = h.mean(0)
                acts = learner.greedy_act(gs, ctrl, active)
            st["t"] = t + 1
            return acts

        def on_step(inner_, step, _z, acts, info, st=st):
            for n, v in enumerate(list(inner_.controlled_vehicles)[:N_CTRL]):
                if st["entry"][n] is None and (getattr(v, "is_arrived", False) or not is_waiting(v)):
                    st["entry"][n] = step

        _, _, steps, crashed, _, _, info = run_episode(env, act, obs_noise_pos=0.0, obs_noise_vel=0.0,
                                                       on_step=on_step, **team)
        if info["scenario_index"] != int(m.scenario_index):
            raise RuntimeError(f"env played {info['scenario_index']}, manifest asked {m.scenario_index}")
        succ = int(info["arrived"] == N_CTRL)
        ttc = np.array(st["t0"]["ttc"])
        entry = [e if e is not None else 10 ** 6 for e in st["entry"]]
        first_entry = int(np.argmin(entry)) if min(entry) < 10 ** 6 else -1
        ep_rows.append({
            "episode_idx": k, "scenario_id": m.scenario_id, "turn_combo": m.turn_combo, "rep": int(m.rep),
            "env_seed": int(m.env_seed), "hidden_h": info.get("hidden_h"), "steps": int(steps),
            "success_A": succ, "collision_A": int(bool(crashed)), "success_P10": int(p10_succ.get(k, -1)),
            "arrival_class": int(np.argmin(ttc)),                 # slot index = car index (canon rotates only)
            "ttc_sorted": json.dumps(np.sort(ttc).round(4).tolist()),
            "ttc_first_pair": float(np.sort(ttc)[1]),             # S1: when the earliest pair can meet
            "first_entry_class": first_entry, "entry_steps": json.dumps(st["entry"]),
        })
        z_seqs.append(np.asarray(st["z"], np.float32) if has_z else None)
        feat0.append(np.asarray(st["feat0"], np.float32))

    # Pass B: shuffled z (E1c). identity_check=True replays each episode's OWN z (must equal pass A).
    if has_z:
        perm = np.arange(len(man)) if identity_check else derangement(len(manifest_rows(split)))[: len(man)]
        if not identity_check and limit:
            perm = derangement(len(man))
        for k, m in enumerate(man.itertuples(index=False)):
            setup(m)
            donor = z_seqs[int(perm[k])]
            st = {"t": 0}

            def act_b(gs, ctrl, active, st=st, donor=donor):
                z = donor[min(st["t"], len(donor) - 1)]
                st["t"] += 1
                return q_from_z(learner, gs, ctrl, z[None])[0].argmax(-1).tolist()

            _, _, steps_b, crashed_b, _, _, info_b = run_episode(env, act_b, obs_noise_pos=0.0, obs_noise_vel=0.0,
                                                                 **team)
            ep_rows[k]["donor_idx"] = int(perm[k])
            ep_rows[k]["success_B"] = int(info_b["arrived"] == N_CTRL)
            ep_rows[k]["collision_B"] = int(bool(crashed_b))
    env.close()

    df = pd.DataFrame(ep_rows)
    df.to_csv(os.path.join(out, "episodes.csv"), index=False)
    np.save(os.path.join(out, "feat0.npy"), np.stack(feat0))
    if has_z:
        np.savez_compressed(os.path.join(out, "z_seqs.npz"), *z_seqs)
        cf = pd.DataFrame(cf_rows, columns=["episode_idx", "t", "i", "j", "offset", "gap", "gap_base"])
        cf.to_csv(os.path.join(out, "counterfactual.csv.gz"), index=False)
    job = {"arm": arm, "seed": seed, "split": split, "n_episodes": len(df), "has_z": has_z,
           "identity_check": identity_check, "max_abs_dz_recompute": max_dz, "max_abs_dq_recompute": max_dq,
           "sr_A": float(df.success_A.mean()),
           "sr_P10": float(df.success_P10.mean()),
           "n_success_mismatch_vs_P10": int((df.success_A != df.success_P10).sum()),
           "sr_B": float(df.success_B.mean()) if has_z else None,
           "wallclock_s": round(time.time() - t_start, 1)}
    json.dump(job, open(os.path.join(out, "job.json"), "w"), indent=2)
    with open(os.path.join(out, "DONE"), "w") as f:
        f.write("ok\n")
    print(json.dumps(job))
    return job


# ── runner ───────────────────────────────────────────────────────────────────────────────────

def _job(spec):
    arm, seed, split, extra = spec
    out = os.path.join(OUT, arm, f"seed_{seed}", split)
    if os.path.exists(os.path.join(out, "DONE")) and not extra:
        return 0
    os.makedirs(out, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", **layout_env_vars(LAYOUT)}
    with open(os.path.join(out, "collect.log"), "w") as f:
        rc = subprocess.call([PY, os.path.abspath(__file__), "collect", "--arm", arm, "--seed", str(seed),
                              "--split", split] + list(extra), stdout=f, stderr=subprocess.STDOUT, env=env,
                             cwd=_REPO)
    print(f"[{dt.datetime.now():%H:%M:%S}] {arm} {seed} {split} rc={rc}", flush=True)
    return rc


def run_all(workers: int, smoke: bool) -> None:
    if smoke:
        specs = [(arm, 100, "id", []) for arm in ALL_ARMS]
    else:
        specs = [(arm, s, sp, []) for arm in ALL_ARMS for s in SEEDS[arm] for sp in SPLITS]
        specs.sort(key=lambda t: t[2] != "all")      # long eval_all jobs first
    with ProcessPoolExecutor(workers) as ex:
        rcs = list(ex.map(_job, specs))
    print(f"done: {sum(r == 0 for r in rcs)}/{len(rcs)} ok", flush=True)


# ── statistics ───────────────────────────────────────────────────────────────────────────────

def boot_mean(x, rng, B=B):
    """Seed bootstrap of a per-seed statistic: (mean, lo, hi, p two-sided vs 0) — p as compare.py
    (bootstrap distribution centred at 0, |.| >= |obs|)."""
    x = np.asarray(x, float)
    obs = x.mean()
    d = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = float(np.mean(np.abs(d - d.mean()) >= abs(obs)))
    return float(obs), float(lo), float(hi), max(p, 1.0 / B)


def boot_diff(a, b, rng, B=B):
    """Independent seed bootstrap per arm (training seeds are not paired), mean(a) - mean(b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    obs = a.mean() - b.mean()
    d = a[rng.integers(0, len(a), (B, len(a)))].mean(1) - b[rng.integers(0, len(b), (B, len(b)))].mean(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = float(np.mean(np.abs(d - d.mean()) >= abs(obs)))
    return float(obs), float(lo), float(hi), max(p, 1.0 / B)


def holm(p):
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj.tolist()


def logreg_cv_acc(X, y, n_splits=5, C=1.0, seed=0, groups=None):
    """Multinomial logistic regression (L2, C, lbfgs, unpenalised intercept: the scikit-learn
    LogisticRegression objective sum_i CE_i + ||W||^2 / (2C)) on standardised X, k-fold CV accuracy
    (shuffled KFold, random_state=seed; GroupKFold-like split when ``groups`` is given).
    scikit-learn is not installed in the project venv, so the same convex objective is solved with
    torch L-BFGS (unique optimum)."""
    import torch
    X = np.asarray(X, np.float64)
    y = np.asarray(y)
    n = len(y)
    rng = np.random.default_rng(seed)
    if groups is None:
        idx = rng.permutation(n)
        folds = np.array_split(idx, n_splits)
    else:
        ug = rng.permutation(np.unique(groups))
        gf = np.array_split(ug, n_splits)
        folds = [np.flatnonzero(np.isin(groups, g)) for g in gf]
    correct = 0
    for f in folds:
        tr = np.setdiff1d(np.arange(n), f)
        if len(f) == 0:
            continue
        classes = np.unique(y[tr])
        if len(classes) == 1:
            correct += int(np.sum(y[f] == classes[0]))
            continue
        mu, sd = X[tr].mean(0), X[tr].std(0)
        sd[sd < 1e-12] = 1.0
        Xtr = torch.as_tensor((X[tr] - mu) / sd)
        Xte = torch.as_tensor((X[f] - mu) / sd)
        ytr = torch.as_tensor(np.searchsorted(classes, y[tr]))
        W = torch.zeros(X.shape[1], len(classes), dtype=torch.float64, requires_grad=True)
        b = torch.zeros(len(classes), dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=500, tolerance_grad=1e-9, tolerance_change=1e-12,
                                line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(Xtr @ W + b, ytr, reduction="sum") + 0.5 / C * (W ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            pred = classes[(Xte @ W + b).argmax(1).numpy()]
        correct += int(np.sum(pred == y[f]))
    return correct / n


def _load(arm, seed, split):
    d = os.path.join(OUT, arm, f"seed_{seed}", split)
    if not os.path.exists(os.path.join(d, "DONE")):
        return None
    r = {"ep": pd.read_csv(os.path.join(d, "episodes.csv")), "feat0": np.load(os.path.join(d, "feat0.npy")),
         "job": json.load(open(os.path.join(d, "job.json")))}
    if os.path.exists(os.path.join(d, "counterfactual.csv.gz")):
        r["cf"] = pd.read_csv(os.path.join(d, "counterfactual.csv.gz"))
        zz = np.load(os.path.join(d, "z_seqs.npz"))
        r["z"] = [zz[f"arr_{k}"] for k in range(len(zz.files))]
    return r


def per_seed_stats(arm, seed, split):
    r = _load(arm, seed, split)
    if r is None:
        return None
    ep, X = r["ep"], r["feat0"]
    row = {"arm": arm, "seed": seed, "split": split, "n_episodes": len(ep),
           "sr_A": ep.success_A.mean(), "sr_P10": ep.success_P10.mean(),
           "n_success_mismatch_vs_P10": int((ep.success_A != ep.success_P10).sum()),
           "max_abs_dq_recompute": r["job"]["max_abs_dq_recompute"]}
    # S1 / E1b probes on t = 0 features (z or VDN hidden)
    tq = pd.qcut(ep.ttc_first_pair.rank(method="first"), 3, labels=False).to_numpy()   # tertiles within seed
    targets = {"arrival": ep.arrival_class.to_numpy(), "ttc_first_pair": tq,
               "hidden_h": ep.hidden_h.astype(float).round(1).to_numpy(), "turn_combo": ep.turn_combo.to_numpy(),
               "first_entry": ep.first_entry_class.to_numpy()}
    for name, y in targets.items():
        row[f"probe_{name}"] = logreg_cv_acc(X, y)
        row[f"probe_{name}_majority"] = pd.Series(y).value_counts(normalize=True).iloc[0]
    row["probe_arrival_groupcv"] = logreg_cv_acc(X, targets["arrival"], groups=ep.scenario_id.to_numpy())
    if "cf" not in r:
        return row
    cf = r["cf"]
    # E1a: the +10 m counterfactual, Δ_j = gap(z(s+_i)) - gap(z(s))
    key = ["episode_idx", "t", "i", "j"]
    c10 = cf[cf.offset == CF_OFFSET].merge(cf[cf.offset == 0.0][key + ["gap"]], on=key, suffixes=("", "_0"))
    delta = c10.gap.to_numpy() - c10.gap_0.to_numpy()      # same batched code path for both z's
    nz = np.abs(delta) >= TIE
    row["e1a_n_triples"] = int(len(delta))
    row["e1a_n_ties"] = int((~nz).sum())
    row["e1a_agree"] = float((delta[nz] > 0).mean()) if nz.any() else np.nan
    row["e1a_mean_delta"] = float(delta.mean()) if len(delta) else np.nan
    for off in S5_OFFSETS:
        g = cf[cf.offset == off].gap.to_numpy()
        row[f"s5_pslow_{off:+.0f}"] = float((g >= 0).mean()) if len(g) else np.nan
        row[f"s5_gap_{off:+.0f}"] = float(g.mean()) if len(g) else np.nan
    # E1c
    row["sr_B"] = ep.success_B.mean()
    row["e1c_drop"] = ep.success_A.mean() - ep.success_B.mean()
    # S2: variance of z across episodes at t = 0 vs within an episode over time
    z0 = np.stack([z[0] for z in r["z"]])
    row["s2_var_across_t0"] = float(z0.var(0).sum())
    row["s2_var_within"] = float(np.mean([z.var(0).sum() for z in r["z"] if len(z) > 1]))
    row["s2_ratio"] = row["s2_var_across_t0"] / max(row["s2_var_within"], 1e-12)
    return row


def p10_episodes(arm, split):
    fr = []
    for s in SEEDS.get(arm, range(100, 120)):
        p = os.path.join(P10, arm, f"seed_{s}", f"{SPLITS[split]}_trained", "episodes.csv")
        if os.path.exists(p):
            d = pd.read_csv(p)
            d["seed"] = s
            fr.append(d)
    return pd.concat(fr, ignore_index=True) if fr else None


def analyse() -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats

    rng = np.random.default_rng(0)
    figdir = os.path.join(REP, "fig")
    os.makedirs(figdir, exist_ok=True)
    rows = [per_seed_stats(arm, s, sp) for arm in ALL_ARMS for s in SEEDS[arm] for sp in SPLITS]
    ps = pd.DataFrame([r for r in rows if r is not None])
    for sp in SPLITS:
        ps[ps.split == sp].to_csv(os.path.join(OUT, f"per_seed_{sp}.csv"), index=False)
    res = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "B": B, "splits": {}}

    def arm_vals(sp, arm, col):
        return ps[(ps.split == sp) & (ps.arm == arm)][col].dropna().to_numpy(float)

    for sp in SPLITS:
        R = {"n_seeds": {arm: int(((ps.split == sp) & (ps.arm == arm)).sum()) for arm in ALL_ARMS}}
        fam = []
        a, b = arm_vals(sp, "M2_plain", "e1a_agree"), arm_vals(sp, "C_randproj", "e1a_agree")
        fam.append(("E1a", "agreement M2_plain - C_randproj", *boot_diff(a, b, rng)))
        a, b = arm_vals(sp, "M2_plain", "probe_arrival"), arm_vals(sp, "C_randproj", "probe_arrival")
        fam.append(("E1b", "probe acc M2_plain - C_randproj", *boot_diff(a, b, rng)))
        fam.append(("E1c", "SR(Master z) - SR(shuffled z), M2_plain",
                    *boot_mean(arm_vals(sp, "M2_plain", "e1c_drop"), rng)))
        ph = holm([f[5] for f in fam])
        R["family"] = [{"test": f[0], "contrast": f[1], "delta": f[2], "lo": f[3], "hi": f[4], "p": f[5],
                        "p_holm": h, "confirmed": bool(f[2] > 0 and h < 0.05)} for f, h in zip(fam, ph)]
        desc = {}
        for arm in ARMS_Z:
            desc[arm] = {
                "e1a_agree": boot_mean(arm_vals(sp, arm, "e1a_agree"), rng)[:3],
                "e1a_agree_vs_0.5": boot_mean(arm_vals(sp, arm, "e1a_agree") - 0.5, rng),
                "e1a_mean_delta": boot_mean(arm_vals(sp, arm, "e1a_mean_delta"), rng),
                "e1a_triples_per_seed": float(arm_vals(sp, arm, "e1a_n_triples").mean()),
                "e1a_ties_per_seed": float(arm_vals(sp, arm, "e1a_n_ties").mean()),
                "e1b_acc": boot_mean(arm_vals(sp, arm, "probe_arrival"), rng)[:3],
                "e1b_majority": float(arm_vals(sp, arm, "probe_arrival_majority").mean()),
                "e1b_acc_groupcv": boot_mean(arm_vals(sp, arm, "probe_arrival_groupcv"), rng)[:3],
                "sr_master": float(arm_vals(sp, arm, "sr_A").mean()),
                "sr_shuffled": float(arm_vals(sp, arm, "sr_B").mean()),
                "e1c_drop": boot_mean(arm_vals(sp, arm, "e1c_drop"), rng),
                "s2_var_across_t0": float(arm_vals(sp, arm, "s2_var_across_t0").mean()),
                "s2_var_within": float(arm_vals(sp, arm, "s2_var_within").mean()),
                "s2_ratio_median": float(np.median(arm_vals(sp, arm, "s2_ratio"))),
            }
        R["descriptive"] = desc
        R["e1b_groupcv_diff"] = boot_diff(arm_vals(sp, "M2_plain", "probe_arrival_groupcv"),
                                          arm_vals(sp, "C_randproj", "probe_arrival_groupcv"), rng)
        R["e1c_randproj_drop"] = desc["C_randproj"]["e1c_drop"]
        # S1
        s1 = {}
        for tname in ("arrival", "ttc_first_pair", "hidden_h", "turn_combo", "first_entry"):
            s1[tname] = {arm: {"acc": boot_mean(arm_vals(sp, arm, f"probe_{tname}"), rng)[:3],
                               "majority": float(arm_vals(sp, arm, f"probe_{tname}_majority").mean())}
                         for arm in ALL_ARMS}
        R["S1"] = s1
        # S5 curves
        R["S5"] = {arm: {"offset": S5_OFFSETS,
                         "p_slow": [float(arm_vals(sp, arm, f"s5_pslow_{o:+.0f}").mean()) for o in S5_OFFSETS],
                         "gap": [float(arm_vals(sp, arm, f"s5_gap_{o:+.0f}").mean()) for o in S5_OFFSETS]}
                   for arm in ARMS_Z}
        # sanity
        R["sanity"] = {"max_abs_dq_recompute": float(ps[ps.split == sp].max_abs_dq_recompute.max()),
                       "n_success_mismatch_vs_P10": int(ps[ps.split == sp].n_success_mismatch_vs_P10.sum())}
        res["splits"][sp] = R

    # S3: per-cell eval_id H1 split, existing P10 episodes (M2_plain - C_zero_z)
    m2, cz = p10_episodes("M2_plain", "id"), p10_episodes("C_zero_z", "id")
    cells = sorted(m2.scenario_id.unique())
    s3 = []
    for c in cells:
        a = m2[m2.scenario_id == c].groupby("seed").success.mean().to_numpy()
        b = cz[cz.scenario_id == c].groupby("seed").success.mean().to_numpy()
        d, lo, hi, p = boot_diff(a, b, rng)
        s3.append({"cell": c, "turn_combo": c.split(":")[-1], "sr_M2": float(a.mean()), "sr_zero": float(b.mean()),
                   "delta": d, "lo": lo, "hi": hi})
    npos = sum(r["delta"] > 0 for r in s3)
    nneg = sum(r["delta"] < 0 for r in s3)
    res["S3"] = {"cells": s3, "n_pos": int(npos), "n_neg": int(nneg), "n_zero": len(s3) - npos - nneg,
                 "sign_test_p": float(stats.binomtest(npos, npos + nneg, 0.5).pvalue) if npos + nneg else None,
                 "n_ci_excludes_0": int(sum(r["lo"] > 0 or r["hi"] < 0 for r in s3))}

    # S4: failure taxonomy (existing P10 episodes)
    s4 = {}
    for sp in SPLITS:
        s4[sp] = {}
        for arm in ["M2_plain", "C_zero_z", "C_randproj", "vdn"]:
            d = p10_episodes(arm, sp)
            ns = d.seed.nunique()
            cr = d[d.collision == 1]
            s4[sp][arm] = {
                "n_seeds": int(ns), "episodes_per_seed": float(len(d) / ns),
                "crashes_per_seed": float(len(cr) / ns), "timeouts_per_seed": float(d.timeout.sum() / ns),
                "by_pair": {k: float(v / ns) for k, v in cr.collision_pair_type.value_counts().items()},
                "by_h": {f"{k:+.0f}": float(v / ns) for k, v in cr.hidden_h.value_counts().sort_index().items()},
                "by_turn_combo": {k: float(v / ns) for k, v in cr.turn_combo.value_counts().sort_index().items()},
                "episodes_by_turn_combo_per_seed": {k: float(v / ns) for k, v in
                                                    d.turn_combo.value_counts().sort_index().items()},
            }
    res["S4"] = s4
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "analysis.json"), "w"), indent=2, default=float)
    figures(ps, res, plt, figdir)
    open(os.path.join(OUT, "tables.md"), "w").write(tables_md(res))
    print(tables_md(res))
    return res


def tables_md(res) -> str:
    """Markdown tables for REPORT_E1.md (numbers only; interpretation is written by hand)."""
    f3 = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    L = []
    for sp, R in res["splits"].items():
        L += [f"### {SPLITS[sp]} (seeds: {R['n_seeds']})", "",
              "| test | contrast | Δ | 95% CI | p | p (Holm) | confirmed |", "|---|---|---:|---|---:|---:|---|"]
        for f in R["family"]:
            L.append(f"| {f['test']} | {f['contrast']} | {f['delta']:+.3f} | [{f['lo']:+.3f}, {f['hi']:+.3f}] | "
                     f"{f['p']:.4f} | {f['p_holm']:.4f} | {'yes' if f['confirmed'] else 'no'} |")
        L += ["", "| arm | E1a agreement | E1a vs 0.5 (Δ, p) | mean Δ gap | triples/seed | ties/seed | "
              "E1b acc (episode CV) | E1b acc (cell-grouped CV) | majority | SR Master z | SR shuffled z | "
              "E1c drop [CI] |", "|---|---|---|---:|---:|---:|---|---|---:|---:|---:|---|"]
        for arm, d in R["descriptive"].items():
            v5 = d["e1a_agree_vs_0.5"]
            L.append(f"| {arm} | {f3(d['e1a_agree'])} | {v5[0]:+.3f}, p={v5[3]:.4f} | {d['e1a_mean_delta'][0]:+.4f} | "
                     f"{d['e1a_triples_per_seed']:.0f} | {d['e1a_ties_per_seed']:.0f} | {f3(d['e1b_acc'])} | "
                     f"{f3(d['e1b_acc_groupcv'])} | {d['e1b_majority']:.3f} | {d['sr_master']:.3f} | "
                     f"{d['sr_shuffled']:.3f} | {f3(d['e1c_drop'])} |")
        g = R["e1b_groupcv_diff"]
        L += ["", f"E1b sensitivity, cell-grouped CV: M2_plain - C_randproj = {g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}], "
                  f"p = {g[3]:.4f} (not in the family).", "",
              "S1 probes (CV accuracy, mean [95% CI] over seeds; majority-class rate in brackets):", "",
              "| target | " + " | ".join(ALL_ARMS) + " |", "|---|" + "---|" * len(ALL_ARMS)]
        for t, row in R["S1"].items():
            L.append(f"| {t} | " + " | ".join(f"{f3(row[a]['acc'])} ({row[a]['majority']:.2f})" for a in ALL_ARMS) + " |")
        L += ["", "S2 z variance (mean over seeds): " + "; ".join(
            f"{a}: across episodes at t=0 {d['s2_var_across_t0']:.4f}, within episode over time "
            f"{d['s2_var_within']:.4f}, median ratio {d['s2_ratio_median']:.2f}" for a, d in R["descriptive"].items()),
              "", "S5 (offset m: P(slow) / mean gap): " + "; ".join(
            f"{a}: " + ", ".join(f"{o:+.0f}: {p:.3f}/{g:+.3f}" for o, p, g in zip(c["offset"], c["p_slow"], c["gap"]))
            for a, c in R["S5"].items()),
              "", f"Sanity: max |Q recomputed - Q eval| = {R['sanity']['max_abs_dq_recompute']:.2e}; "
                  f"episodes whose success differs from P10 = {R['sanity']['n_success_mismatch_vs_P10']}.", ""]
    s3 = res["S3"]
    L += ["### S3 per-cell eval_id H1 (M2_plain - C_zero_z, P10 episodes)", "",
          f"Cells with Δ > 0: {s3['n_pos']}, Δ < 0: {s3['n_neg']}, Δ = 0: {s3['n_zero']}; sign test p = "
          f"{s3['sign_test_p']:.3f}; cells whose 95% CI excludes 0: {s3['n_ci_excludes_0']}.", "",
          "| cell | SR M2_plain | SR C_zero_z | Δ [95% CI] |", "|---|---:|---:|---|"]
    for r in s3["cells"]:
        L.append(f"| {r['cell']} | {r['sr_M2']:.3f} | {r['sr_zero']:.3f} | {r['delta']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] |")
    L += ["", "### S4 failure taxonomy (P10 episodes; counts per seed)", ""]
    for sp, D in res["S4"].items():
        L += [f"**{SPLITS[sp]}**", "", "| arm | seeds | episodes/seed | crashes/seed | timeouts/seed | cc / cb | "
              "crashes by h (-40 / 0 / +30) | crashes by turn combo |", "|---|---:|---:|---:|---:|---|---|---|"]
        for arm, d in D.items():
            bh = " / ".join(f"{d['by_h'].get(k, 0.0):.2f}" for k in ("-40", "+0", "+30"))
            tc = ", ".join(f"{k} {v:.2f}" for k, v in d["by_turn_combo"].items())
            L.append(f"| {arm} | {d['n_seeds']} | {d['episodes_per_seed']:.0f} | {d['crashes_per_seed']:.2f} | "
                     f"{d['timeouts_per_seed']:.2f} | {d['by_pair'].get('cc', 0.0):.2f} / {d['by_pair'].get('cb', 0.0):.2f} | "
                     f"{bh} | {tc} |")
        L.append("")
    return "\n".join(L) + "\n"


def figures(ps, res, plt, figdir):
    col = {"M2_plain": "#1f77b4", "C_randproj": "#ff7f0e", "vdn": "#7f7f7f"}
    # S5: P(slow) and Q gap vs counterfactual offset
    fig, ax = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for c, sp in enumerate(SPLITS):
        for arm in ARMS_Z:
            s5 = res["splits"][sp]["S5"][arm]
            ax[0, c].plot(s5["offset"], s5["p_slow"], "o-", color=col[arm], label=arm)
            ax[1, c].plot(s5["offset"], s5["gap"], "o-", color=col[arm], label=arm)
        ax[0, c].set_title(f"{SPLITS[sp]}")
        ax[0, c].set_ylabel("P(slow) of other waiting car j")
        ax[1, c].set_ylabel("mean Q(slow) - Q(go) of j")
        ax[1, c].set_xlabel("offset of car i in the Master state (m, + = closer to centre)")
        for r in range(2):
            ax[r, c].axvline(0, color="k", lw=0.5)
            ax[r, c].grid(alpha=0.3)
    ax[0, 0].legend()
    fig.suptitle("E1 S5: Workers' yielding vs counterfactual position of another car (only z changes)")
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "s5_offset_curve.png"), dpi=130)
    plt.close(fig)
    # E1a/b/c per-seed statistics
    fig, ax = plt.subplots(2, 3, figsize=(12, 7))
    for r, sp in enumerate(SPLITS):
        d = ps[ps.split == sp]
        for c, (colname, title, ref) in enumerate([("e1a_agree", "E1a agreement (Δ>0)", 0.5),
                                                   ("probe_arrival", "E1b probe accuracy (arrival order)", None),
                                                   ("e1c_drop", "E1c SR(Master z) - SR(shuffled z)", 0.0)]):
            for x, arm in enumerate(ARMS_Z):
                v = d[d.arm == arm][colname].dropna().to_numpy()
                ax[r, c].scatter(np.full(len(v), x) + np.random.default_rng(x).uniform(-0.12, 0.12, len(v)), v,
                                 s=14, color=col[arm], alpha=0.7)
                ax[r, c].plot([x - 0.25, x + 0.25], [v.mean(), v.mean()], color="k", lw=2)
            if ref is not None:
                ax[r, c].axhline(ref, color="k", lw=0.5, ls="--")
            if colname == "probe_arrival":
                ax[r, c].axhline(d[d.arm == "M2_plain"].probe_arrival_majority.mean(), color="k", lw=0.5, ls=":")
            ax[r, c].set_xticks(range(len(ARMS_Z)), ARMS_Z)
            ax[r, c].set_title(f"{title}\n{SPLITS[sp]}", fontsize=9)
            ax[r, c].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "e1_per_seed.png"), dpi=130)
    plt.close(fig)
    # PCA of z at t = 0 coloured by arrival-order class (4 example seeds per arm, eval_all)
    fig, ax = plt.subplots(2, 4, figsize=(14, 7))
    for r, arm in enumerate(ARMS_Z):
        for c, s in enumerate(SEEDS[arm][:4]):
            L = _load(arm, s, "all")
            if L is None:
                continue
            X = L["feat0"] - L["feat0"].mean(0)
            _, _, Vt = np.linalg.svd(X, full_matrices=False)
            P = X @ Vt[:2].T
            y = L["ep"].arrival_class.to_numpy()
            for k_ in np.unique(y):
                ax[r, c].scatter(P[y == k_, 0], P[y == k_, 1], s=10, label=f"car {k_} first")
            ax[r, c].set_title(f"{arm} seed {s}", fontsize=9)
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
    ax[0, 0].legend(fontsize=7)
    fig.suptitle("z at t=0 (2-d PCA of 4-d z), eval_all, coloured by arrival-order class (visual only)")
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "z0_pca_arrival.png"), dpi=130)
    plt.close(fig)
    # S3 per-cell
    s3 = res["S3"]["cells"]
    fig, ax = plt.subplots(figsize=(11, 4))
    xs = np.arange(len(s3))
    ax.errorbar(xs, [r["delta"] for r in s3], yerr=[[r["delta"] - r["lo"] for r in s3], [r["hi"] - r["delta"] for r in s3]],
                fmt="o", capsize=3)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(xs, [r["cell"].replace("SCH:", "") for r in s3], rotation=60, fontsize=7)
    ax.set_ylabel("SR M2_plain - C_zero_z")
    ax.set_title("E1 S3: per-cell eval_id H1 contrast (P10 episodes, seed bootstrap 95% CI)")
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "s3_per_cell.png"), dpi=130)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--arm", required=True)
    c.add_argument("--seed", type=int, required=True)
    c.add_argument("--split", choices=list(SPLITS), required=True)
    c.add_argument("--limit", type=int, default=0)
    c.add_argument("--identity-check", action="store_true", help="pass B replays each episode's own z")
    c.add_argument("--out-root", default="")
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--smoke", action="store_true")
    sub.add_parser("analyse")
    a = p.parse_args(argv)
    global OUT
    if a.cmd == "collect":
        if a.out_root:
            OUT = os.path.abspath(a.out_root)
        collect(a.arm, a.seed, a.split, a.limit, a.identity_check)
    elif a.cmd == "run":
        run_all(a.workers, a.smoke)
    else:
        analyse()


if __name__ == "__main__":
    main()
