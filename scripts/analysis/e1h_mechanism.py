"""E1-h: does the Master's z carry the hidden background timing h? (eval-only, P10 checkpoints)

Spec: docs/reports/2026-12-04/e1h/E1H_PREREG.md (pre-registered; deviations in its section 5).

  # one (arm, seed) job on the new E1H episode set
  ~/.venvs/maps-resub/bin/python scripts/analysis/e1h_mechanism.py collect --arm M2_plain --seed 100
  # every job, <= 2 worker processes (skips jobs that already have DONE)
  ~/.venvs/maps-resub/bin/python scripts/analysis/e1h_mechanism.py run --workers 2 [--smoke]
  # statistics, figures, results/E1H/analysis.json + tables.md
  ~/.venvs/maps-resub/bin/python scripts/analysis/e1h_mechanism.py analyse

New episodes: the 72 eval_all cells (rep 0 rows, i.e. one row per cell) x 3 hidden values x J = 3
arrival-jitter draws (every placed car moved U[-5, 5] m along its lane by the env's own
`arrival_jitter`, jitter_seed = 70_000_000 + row). SCH is deterministic given (cell, h), so plain
fresh env seeds would replay E1's episodes; the jitter makes the states new. Policy, seeding and
the learner's z path are E1's (scripts/analysis/e1_mechanism.py). Nothing in src/ or highwayenv/
is changed.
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

from scripts.analysis import e1_mechanism as E1  # noqa: E402  (sets the SCH layout env vars)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PY = E1.PY
P10 = E1.P10
OUT = os.path.join(_REPO, "results", "E1H")
REP = os.path.join(_REPO, "docs", "reports", "2026-12-04", "e1h")
LAYOUT = "SCH"
H_VALUES = [-40.0, 0.0, 30.0]
N_HIDDEN = 3
J_DRAWS = 3
JITTER = {"lo": -5.0, "hi": 5.0}
JITTER_SEED0 = 70_000_000
K_STEPS = 3                      # z features / H2h use decision steps t = 0..K_STEPS-1
CROSS_TOL = 2.0                  # m, junction paths closer than this are "crossing"
N_PATH_PTS = 50
R_PROJ = 20                      # random 25 -> 4 projections per training seed (H1h-b comparator)
ARMS = ["M2_plain", "C_zero_z", "C_randproj"]
Z_ARMS = ["M2_plain", "C_randproj"]
SEEDS = {a: list(range(100, 120)) for a in ARMS}
TIE = E1.TIE
B = E1.B


# ── episode set ──────────────────────────────────────────────────────────────────────────────

def episode_rows() -> pd.DataFrame:
    m = pd.read_csv(os.path.join(_REPO, "eval_manifests", LAYOUT, "eval_all.csv"))
    cells = m[m["rep"] == 0].reset_index(drop=True)          # one row per (base, rotation) cell
    rows = []
    for _, c in cells.iterrows():
        for hi in range(N_HIDDEN):
            for j in range(J_DRAWS):
                rows.append({"scenario_index": int(c.scenario_index), "scenario_id": c.scenario_id,
                             "base": c.scenario_id.split(":")[1], "turn_combo": c.turn_combo,
                             "h_index": hi, "h_nominal": H_VALUES[hi], "jitter_draw": j})
    df = pd.DataFrame(rows)
    df["jitter_seed"] = JITTER_SEED0 + np.arange(len(df))
    return df


# ── counterfactual background shift (pure, unit-tested in tests/test_e1h_mechanism.py) ────────

def rebuild_master_state(ctrl_slots, bg, frange: dict, n_slots: int, shifts=None) -> np.ndarray:
    """The Master input as src.training.episode_utils._single_master_views builds it, with some
    background cars moved along their lanes.

    ctrl_slots: (N_CTRL, 4) scaled controlled-car slots (kept as they are).
    bg: list of dicts {pos (2,), vel (2,), arrived bool, dir (2,) unit lane heading}.
    shifts: list (len(bg)) of metres to move each background car along ``dir`` (None / 0 = stay).
    Background slots are re-sorted by the (moved) distance to the origin, as the env does."""
    shifts = shifts if shifts is not None else [0.0] * len(bg)
    rows = [np.asarray(c, np.float32) for c in ctrl_slots]
    moved = []
    for b, d in zip(bg, shifts):
        p = np.asarray(b["pos"], np.float64) + float(d) * np.asarray(b["dir"], np.float64)
        moved.append((float(np.linalg.norm(p)), p, b))
    moved.sort(key=lambda t: t[0])
    for _, p, b in moved:
        if b.get("arrived", False):
            rows.append(np.zeros(4, np.float32))
        else:
            rows.append(E1.scale_kinematics([p[0], p[1], b["vel"][0], b["vel"][1]], frange))
    slots = [np.append(r, 0.0).astype(np.float32) for r in rows[:n_slots]]
    while len(slots) < n_slots:
        slots.append(np.zeros(5, np.float32))
    return np.concatenate(slots).astype(np.float32)


def paths_cross(pts_a, pts_b, entry_a, entry_b, tol: float = CROSS_TOL) -> bool:
    """Two junction paths (sampled points (n, 2)) cross if they come within ``tol`` metres, unless
    the cars enter from the same approach (then they follow / diverge, never cross)."""
    if pts_a is None or pts_b is None or entry_a == entry_b:
        return False
    d = np.linalg.norm(np.asarray(pts_a)[:, None, :] - np.asarray(pts_b)[None, :, :], axis=-1)
    return bool(d.min() < tol)


def junction_path(v, network, straight: bool = False):
    """(entry node, sampled points) of the car's junction lane ir{a} -> il{b}.

    Controlled cars follow their route, so the lane is the route's ir -> il entry. Background cars
    are plain highway-env ``Vehicle``s: they keep their heading and speed and drive straight through
    whatever their nominal route says (checked on a trajectory, see prereg section 5), so their
    junction path is the straight lane ir{a} -> il{(a+2) % 4} of the approach they are on."""
    if straight:
        li = getattr(v, "lane_index", None)
        if li and str(li[1]).startswith("ir"):
            a = int(str(li[1])[2:])
            return _lane_points(network, (f"ir{a}", f"il{(a + 2) % 4}", 0))
        return None, None
    for li in list(getattr(v, "route", None) or []) + [getattr(v, "lane_index", None)]:
        if li and str(li[0]).startswith("ir") and str(li[1]).startswith("il"):
            return _lane_points(network, (li[0], li[1], li[2] if li[2] is not None else 0))
    return None, None


def _lane_points(network, li):
    lane = network.get_lane(li)
    s = np.linspace(0.0, lane.length, N_PATH_PTS)
    return str(li[0]), np.array([lane.position(x, 0) for x in s])


# ── collection ───────────────────────────────────────────────────────────────────────────────

def collect(arm: str, seed: int, limit: int = 0) -> dict:
    import torch
    from src.baseline.common import N_CTRL, N_SLOTS, BaselineEnv, canon_k, env_config_for_layout, run_episode
    from src.experiment.scenario_registry import scenario_set_for_layout
    from src.training.episode_utils import _vehicle_kinematics

    out = os.path.join(OUT, arm, f"seed_{seed}")
    os.makedirs(out, exist_ok=True)
    t_start = time.time()
    learner, cfg = E1.load_learner(arm, seed)
    a = cfg["args"]
    if not learner.has_master:
        raise SystemExit(f"{arm}: no Master")
    live_z = learner.z_override == "none"
    if not live_z and learner.z_override != "zero":
        raise SystemExit(f"{arm}: z_override {learner.z_override}")
    env = BaselineEnv(env_config_for_layout(LAYOUT, a), sees_background=not a.get("hide_background", False))
    inner = env.inner
    net = inner.road.network if inner.road is not None else None
    frange = (inner.config.get("observation") or {}).get("features_range") or {}
    man = episode_rows()
    if limit:
        man = man.head(limit)
    team = dict(team_mode=a.get("team_reward", "return_min"), softmin_beta=a.get("softmin_beta", 0.05),
                cvar_alpha=a.get("cvar_alpha", 0.34))

    ep_rows, z0s, zm, gs0s, cf_rows = [], [], [], [], []
    sanity = {"max_abs_dz_recompute": 0.0, "max_abs_dgs_rebuild": 0.0, "n_canon_k_mismatch": 0}
    for k, m in enumerate(man.itertuples(index=False)):
        s_ = int(m.jitter_seed)
        random.seed(s_)
        np.random.seed(s_)
        torch.manual_seed(s_)
        inner.config["scenario_set"] = scenario_set_for_layout(LAYOUT)
        inner.config["force_scenario_index"] = int(m.scenario_index)
        inner.config["hidden_bg_index"] = int(m.h_index)
        inner.config["arrival_jitter"] = dict(JITTER)
        inner.config["jitter_seed"] = s_
        learner.episode_reset()
        st = {"t": 0, "z": [], "gs0": None, "crash": None}

        def act(gs, ctrl, active, st=st, k=k, m=m):
            t = st["t"]
            q = learner._qvals(gs, ctrl).numpy().reshape(N_CTRL, 2)
            z = learner.last_z.copy()
            if t == 0:
                st["gs0"] = np.asarray(gs, np.float32).copy()
                if learner.master_canon and canon_k(gs) != learner._canon_k:
                    sanity["n_canon_k_mismatch"] += 1
            if t < K_STEPS:
                st["z"].append(z)
            if live_z and t < K_STEPS:
                road = inner.road
                ctrl_v = list(inner.controlled_vehicles)[:N_CTRL]
                ids = {id(v) for v in inner.controlled_vehicles}
                bgs = [v for v in road.vehicles if id(v) not in ids]
                bg = [{"pos": np.asarray(v.position, float), "vel": np.asarray(v.velocity, float),
                       "arrived": bool(getattr(v, "is_arrived", False)),
                       "dir": E1.lane_direction(v)} for v in bgs]
                ctrl_slots = np.stack([_vehicle_kinematics(v, frange) for v in ctrl_v])
                g_re = rebuild_master_state(ctrl_slots, bg, frange, N_SLOTS)
                sanity["max_abs_dgs_rebuild"] = max(sanity["max_abs_dgs_rebuild"],
                                                    float(np.abs(g_re - np.asarray(gs, np.float32)).max()))
                waiting = [n for n, v in enumerate(ctrl_v) if E1.is_waiting(v)]
                elig = [n for n, v in enumerate(bgs) if E1.is_waiting(v)]
                if waiting and elig:
                    nw = road.network
                    jp_c = {n: junction_path(ctrl_v[n], nw) for n in waiting}
                    jp_b = {n: junction_path(bgs[n], nw, straight=True) for n in elig}
                    crossing = {n: any(paths_cross(jp_c[n][1], jp_b[b][1], jp_c[n][0], jp_b[b][0]) for b in elig)
                                for n in waiting}
                    h = H_VALUES[int(m.h_index)]
                    hps = [hp for hp in H_VALUES if hp != h]
                    gsb = [np.asarray(gs, np.float32)]
                    for hp in hps:
                        sh = [(hp - h) if n in elig else 0.0 for n in range(len(bgs))]
                        gsb.append(rebuild_master_state(ctrl_slots, bg, frange, N_SLOTS, sh))
                    zb = E1.z_from_gs(learner, np.stack(gsb))
                    sanity["max_abs_dz_recompute"] = max(sanity["max_abs_dz_recompute"],
                                                         float(np.abs(zb[0] - z).max()))
                    gaps = E1.slow_go_gap(E1.q_from_z(learner, gs, ctrl, zb))    # (1 + len(hps), N_CTRL)
                    for c, hp in enumerate(hps, start=1):
                        for n in waiting:
                            cf_rows.append((k, t, h, hp, n, int(crossing[n]), len(elig),
                                            float(gaps[0, n]), float(gaps[c, n])))
            st["t"] = t + 1
            return q.argmax(-1).tolist()

        def on_step(inner_, step, _z, acts, info, st=st):
            if st["crash"] is None:
                ids = {id(v) for v in inner_.controlled_vehicles}
                crashed = [v for v in inner_.road.vehicles if getattr(v, "crashed", False)]
                if crashed:
                    st["crash"] = "cc" if sum(1 for v in crashed if id(v) in ids) >= 2 else "cb"

        _, _, steps, crashed, _, _, info = run_episode(env, act, obs_noise_pos=0.0, obs_noise_vel=0.0,
                                                       on_step=on_step, **team)
        if info["scenario_index"] != int(m.scenario_index):
            raise RuntimeError(f"env played {info['scenario_index']}, manifest asked {m.scenario_index}")
        succ = int(info["arrived"] == N_CTRL)
        jit = getattr(inner, "last_jitter", None)
        ep_rows.append({"episode_idx": k, "scenario_id": m.scenario_id, "base": m.base, "turn_combo": m.turn_combo,
                        "h_index": int(m.h_index), "hidden_h": info.get("hidden_h"), "jitter_draw": int(m.jitter_draw),
                        "jitter_seed": int(m.jitter_seed), "jitter": json.dumps([round(x, 3) for x in (jit or [])]),
                        "steps": int(steps), "success": succ, "collision": int(bool(crashed)),
                        "timeout": int(not succ and not crashed),
                        "collision_pair_type": st["crash"] if crashed else "none"})
        zs = np.asarray(st["z"], np.float32)
        z0s.append(zs[0])
        zm.append(zs.mean(0))
        gs0s.append(st["gs0"])
    env.close()

    df = pd.DataFrame(ep_rows)
    df.to_csv(os.path.join(out, "episodes.csv"), index=False)
    np.savez_compressed(os.path.join(out, "feat.npz"), z0=np.stack(z0s), zmean=np.stack(zm), gs0=np.stack(gs0s))
    if live_z:
        cf = pd.DataFrame(cf_rows, columns=["episode_idx", "t", "h", "h_prime", "j", "crossing", "n_bg_moved",
                                            "gap_base", "gap_cf"])
        cf.to_csv(os.path.join(out, "counterfactual.csv.gz"), index=False)
    job = {"arm": arm, "seed": seed, "n_episodes": len(df), "live_z": live_z, **sanity,
           "sr": float(df.success.mean()), "wallclock_s": round(time.time() - t_start, 1)}
    json.dump(job, open(os.path.join(out, "job.json"), "w"), indent=2)
    with open(os.path.join(out, "DONE"), "w") as f:
        f.write("ok\n")
    print(json.dumps(job))
    return job


# ── runner ───────────────────────────────────────────────────────────────────────────────────

def _job(spec):
    arm, seed = spec
    out = os.path.join(OUT, arm, f"seed_{seed}")
    if os.path.exists(os.path.join(out, "DONE")):
        return 0
    os.makedirs(out, exist_ok=True)
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", **E1.layout_env_vars(LAYOUT)}
    with open(os.path.join(out, "collect.log"), "w") as f:
        rc = subprocess.call([PY, os.path.abspath(__file__), "collect", "--arm", arm, "--seed", str(seed)],
                             stdout=f, stderr=subprocess.STDOUT, env=env, cwd=_REPO)
    print(f"[{dt.datetime.now():%H:%M:%S}] {arm} {seed} rc={rc}", flush=True)
    return rc


def run_all(workers: int, smoke: bool) -> None:
    specs = [(arm, 100) for arm in ARMS] if smoke else [(arm, s) for s in range(100, 120) for arm in ARMS]
    with ProcessPoolExecutor(workers) as ex:
        rcs = list(ex.map(_job, specs))
    print(f"done: {sum(r == 0 for r in rcs)}/{len(rcs)} ok", flush=True)


# ── statistics ───────────────────────────────────────────────────────────────────────────────

def _load(arm, seed):
    d = os.path.join(OUT, arm, f"seed_{seed}")
    if not os.path.exists(os.path.join(d, "DONE")):
        return None
    f = np.load(os.path.join(d, "feat.npz"))
    r = {"ep": pd.read_csv(os.path.join(d, "episodes.csv")), "z0": f["z0"], "zmean": f["zmean"], "gs0": f["gs0"],
         "job": json.load(open(os.path.join(d, "job.json")))}
    p = os.path.join(d, "counterfactual.csv.gz")
    if os.path.exists(p):
        r["cf"] = pd.read_csv(p)
    return r


def canon_states(gs0) -> np.ndarray:
    from src.baseline.common import canon_gs, canon_k
    return np.stack([canon_gs(g, canon_k(g)) for g in gs0])


def randproj_acc(S, y, groups, seed: int, R: int = R_PROJ) -> float:
    """H1h-b comparator: mean base-grouped CV probe accuracy over R random Gaussian 25 -> 4
    projections of the canonical Master input (rng 1000*seed + r); unit variance per dim is applied
    by the probe's per-fold standardisation."""
    acc = []
    for r in range(R):
        P = np.random.default_rng(1000 * seed + r).standard_normal((S.shape[1], 4))
        acc.append(E1.logreg_cv_acc(S @ P, y, groups=groups))
    return float(np.mean(acc))


def h2h_stats(cf: pd.DataFrame, crossing: int) -> dict:
    c = cf[cf.crossing == crossing]
    delta = (c.gap_cf - c.gap_base).to_numpy()
    sgn = np.sign((c.h_prime - c.h).to_numpy())
    nz = np.abs(delta) >= TIE
    return {"n": int(len(delta)), "n_ties": int((~nz).sum()),
            "agree": float((np.sign(delta[nz]) == sgn[nz]).mean()) if nz.any() else np.nan,
            "mean_abs_delta": float(np.abs(delta).mean()) if len(delta) else np.nan}


def per_seed_stats(arm, seed):
    r = _load(arm, seed)
    if r is None:
        return None
    ep = r["ep"]
    row = {"arm": arm, "seed": seed, "n_episodes": len(ep), "sr": ep.success.mean(), **{
        k: r["job"][k] for k in ("max_abs_dz_recompute", "max_abs_dgs_rebuild", "n_canon_k_mismatch")}}
    for hi, hv in enumerate(H_VALUES):
        e = ep[ep.h_index == hi]
        row[f"sr_h{hv:+.0f}"] = e.success.mean()
        row[f"crash_cc_h{hv:+.0f}"] = int((e.collision_pair_type == "cc").sum())
        row[f"crash_cb_h{hv:+.0f}"] = int((e.collision_pair_type == "cb").sum())
        row[f"timeout_h{hv:+.0f}"] = int(e.timeout.sum())
    row["G_h30"] = row["sr_h+30"] - 0.5 * (row["sr_h-40"] + row["sr_h+0"])
    if arm not in Z_ARMS:
        return row
    y = ep.h_index.to_numpy()
    gb, gc = ep.base.to_numpy(), ep.scenario_id.to_numpy()
    S = canon_states(r["gs0"])
    row["probe_z0_base"] = E1.logreg_cv_acc(r["z0"], y, groups=gb)
    row["probe_zmean_base"] = E1.logreg_cv_acc(r["zmean"], y, groups=gb)
    row["probe_z0_cell"] = E1.logreg_cv_acc(r["z0"], y, groups=gc)
    row["probe_z0_episode"] = E1.logreg_cv_acc(r["z0"], y)
    row["probe_rp_base"] = randproj_acc(S, y, gb, seed)
    row["probe_state_base"] = E1.logreg_cv_acc(S, y, groups=gb)
    row["probe_state_cell"] = E1.logreg_cv_acc(S, y, groups=gc)
    row["probe_state_episode"] = E1.logreg_cv_acc(S, y)
    row["z0_var"] = float(r["z0"].var(0).sum())
    row["n_distinct_gs0"] = int(len(np.unique(np.round(r["gs0"], 5), axis=0)))
    cf = r["cf"]
    for cr, tag in ((1, "x"), (0, "nx")):
        s = h2h_stats(cf, cr)
        for kk, vv in s.items():
            row[f"h2h_{tag}_{kk}"] = vv
    # S2: non-crossing, fraction Δ > 0 under h' > h (no predicted sign)
    c = cf[(cf.crossing == 0) & (cf.h_prime > cf.h)]
    d = (c.gap_cf - c.gap_base).to_numpy()
    row["h2h_nx_frac_pos_closer"] = float((d[np.abs(d) >= TIE] > 0).mean()) if (np.abs(d) >= TIE).any() else np.nan
    return row


def analyse() -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(0)
    figdir = os.path.join(REP, "fig")
    os.makedirs(figdir, exist_ok=True)
    rows = [per_seed_stats(arm, s) for arm in ARMS for s in SEEDS[arm]]
    ps = pd.DataFrame([r for r in rows if r is not None])
    ps.to_csv(os.path.join(OUT, "per_seed.csv"), index=False)

    def v(arm, col):
        return ps[ps.arm == arm][col].dropna().to_numpy(float)

    def paired(arm, a_col, b_col):
        d = ps[ps.arm == arm][[a_col, b_col]].dropna()
        return (d[a_col] - d[b_col]).to_numpy(float)

    res = {"generated": dt.datetime.now().isoformat(timespec="seconds"), "B": B,
           "n_seeds": {a: int((ps.arm == a).sum()) for a in ARMS}}
    fam = [("H1h-a", "probe acc(M2_plain z0) - 1/3", *E1.boot_mean(v("M2_plain", "probe_z0_base") - 1.0 / 3, rng)),
           ("H1h-b", "probe acc(M2_plain z0) - acc(random 4-d proj of Master input)",
            *E1.boot_mean(paired("M2_plain", "probe_z0_base", "probe_rp_base"), rng)),
           ("H2h", "sign agreement (crossing Workers) - 0.5, M2_plain",
            *E1.boot_mean(v("M2_plain", "h2h_x_agree") - 0.5, rng)),
           ("H3h", "[SR(+30) - SR(other h)] M2_plain - C_zero_z",
            *E1.boot_diff(v("M2_plain", "G_h30"), v("C_zero_z", "G_h30"), rng))]
    ph = E1.holm([f[5] for f in fam])
    res["family"] = [{"test": f[0], "contrast": f[1], "delta": f[2], "lo": f[3], "hi": f[4], "p": f[5],
                      "p_holm": h, "confirmed": bool(f[2] > 0 and h < 0.05)} for f, h in zip(fam, ph)]
    desc = {}
    for arm in ARMS:
        d = {"sr": E1.boot_mean(v(arm, "sr"), rng)[:3],
             "sr_by_h": {f"{hv:+.0f}": E1.boot_mean(v(arm, f"sr_h{hv:+.0f}"), rng)[:3] for hv in H_VALUES},
             "G_h30": E1.boot_mean(v(arm, "G_h30"), rng)[:3],
             "crash_cc_by_h": {f"{hv:+.0f}": float(v(arm, f"crash_cc_h{hv:+.0f}").mean()) for hv in H_VALUES},
             "crash_cb_by_h": {f"{hv:+.0f}": float(v(arm, f"crash_cb_h{hv:+.0f}").mean()) for hv in H_VALUES},
             "timeout_by_h": {f"{hv:+.0f}": float(v(arm, f"timeout_h{hv:+.0f}").mean()) for hv in H_VALUES}}
        p10 = E1.p10_episodes(arm, "all")
        d["sr_p10_eval_all"] = float(p10.groupby("seed").success.mean().mean()) if p10 is not None else None
        if arm in Z_ARMS:
            for col in ("probe_z0_base", "probe_zmean_base", "probe_z0_cell", "probe_z0_episode", "probe_rp_base",
                        "probe_state_base", "probe_state_cell", "probe_state_episode", "h2h_x_agree",
                        "h2h_nx_agree", "h2h_nx_frac_pos_closer", "h2h_x_mean_abs_delta", "h2h_nx_mean_abs_delta"):
                d[col] = E1.boot_mean(v(arm, col), rng)[:3]
            for col in ("h2h_x_n", "h2h_x_n_ties", "h2h_nx_n", "h2h_nx_n_ties", "z0_var", "n_distinct_gs0"):
                d[col] = float(v(arm, col).mean())
        desc[arm] = d
    res["descriptive"] = desc
    res["secondary_contrasts"] = {
        "zmean_minus_rp_M2": E1.boot_mean(paired("M2_plain", "probe_zmean_base", "probe_rp_base"), rng),
        "z0_M2_minus_z0_randproj": E1.boot_diff(v("M2_plain", "probe_z0_base"), v("C_randproj", "probe_z0_base"), rng),
        "h2h_randproj_minus_0.5": E1.boot_mean(v("C_randproj", "h2h_x_agree") - 0.5, rng),
        "sr_M2_minus_zero_by_h": {f"{hv:+.0f}": E1.boot_diff(v("M2_plain", f"sr_h{hv:+.0f}"),
                                                             v("C_zero_z", f"sr_h{hv:+.0f}"), rng) for hv in H_VALUES},
    }
    res["sanity"] = {"max_abs_dz_recompute": float(ps.max_abs_dz_recompute.max()),
                     "max_abs_dgs_rebuild": float(ps.max_abs_dgs_rebuild.max()),
                     "n_canon_k_mismatch": int(ps.n_canon_k_mismatch.sum())}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "analysis.json"), "w"), indent=2, default=float)
    figures(ps, res, plt, figdir)
    open(os.path.join(OUT, "tables.md"), "w").write(tables_md(res))
    print(tables_md(res))
    return res


def tables_md(res) -> str:
    f3 = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    L = [f"Seeds: {res['n_seeds']}", "", "| test | contrast | Δ | 95% CI | p | p (Holm) | confirmed |",
         "|---|---|---:|---|---:|---:|---|"]
    for f in res["family"]:
        L.append(f"| {f['test']} | {f['contrast']} | {f['delta']:+.3f} | [{f['lo']:+.3f}, {f['hi']:+.3f}] | "
                 f"{f['p']:.4f} | {f['p_holm']:.4f} | {'yes' if f['confirmed'] else 'no'} |")
    D = res["descriptive"]
    L += ["", "Probe accuracy for h (3 classes, chance 1/3), mean [95% CI] over seeds:", "",
          "| feature | CV | M2_plain | C_randproj |", "|---|---|---|---|"]
    for col, feat, cv in [("probe_z0_base", "z at t=0", "base-grouped (confirmatory)"),
                          ("probe_zmean_base", "mean z, t=0..2", "base-grouped"),
                          ("probe_z0_cell", "z at t=0", "cell-grouped"),
                          ("probe_z0_episode", "z at t=0", "episode (leaky)"),
                          ("probe_rp_base", "random 4-d proj of Master input", "base-grouped (comparator)"),
                          ("probe_state_base", "full 25-d Master input", "base-grouped (upper bound)"),
                          ("probe_state_cell", "full 25-d Master input", "cell-grouped"),
                          ("probe_state_episode", "full 25-d Master input", "episode (leaky)")]:
        L.append(f"| {feat} | {cv} | {f3(D['M2_plain'][col])} | {f3(D['C_randproj'][col])} |")
    L += ["", "H2h counterfactual background shift (fraction of non-tie records with sign(Δ gap) = sign(h' - h)):", "",
          "| arm | crossing agree | records/seed (ties) | mean abs Δ | non-crossing agree | non-crossing records/seed "
          "| non-crossing P(Δ>0 | closer) | mean abs Δ (non-crossing) |", "|---|---|---:|---:|---|---:|---|---:|"]
    for arm in Z_ARMS:
        d = D[arm]
        L.append(f"| {arm} | {f3(d['h2h_x_agree'])} | {d['h2h_x_n']:.0f} ({d['h2h_x_n_ties']:.0f}) | "
                 f"{d['h2h_x_mean_abs_delta'][0]:.4f} | {f3(d['h2h_nx_agree'])} | {d['h2h_nx_n']:.0f} | "
                 f"{f3(d['h2h_nx_frac_pos_closer'])} | {d['h2h_nx_mean_abs_delta'][0]:.4f} |")
    L += ["", "Behaviour on the E1H set (SR mean [95% CI]; crashes / timeouts per seed out of 216 episodes per h):", "",
          "| arm | SR all | SR P10 eval_all | SR h=-40 | SR h=0 | SR h=+30 | G = SR(+30) - SR(others) | "
          "crashes cc / cb (-40, 0, +30) | timeouts (-40, 0, +30) |", "|---|---|---:|---|---|---|---|---|---|"]
    for arm in ARMS:
        d = D[arm]
        cc = ", ".join(f"{d['crash_cc_by_h'][k]:.1f}/{d['crash_cb_by_h'][k]:.1f}" for k in ("-40", "+0", "+30"))
        to = ", ".join(f"{d['timeout_by_h'][k]:.1f}" for k in ("-40", "+0", "+30"))
        L.append(f"| {arm} | {f3(d['sr'])} | {d['sr_p10_eval_all']:.3f} | {f3(d['sr_by_h']['-40'])} | "
                 f"{f3(d['sr_by_h']['+0'])} | {f3(d['sr_by_h']['+30'])} | {f3(d['G_h30'])} | {cc} | {to} |")
    sc = res["secondary_contrasts"]
    g = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}], p = {t[3]:.4f}"
    L += ["", "Secondary contrasts (not in the family):", "",
          f"- mean-z (t=0..2) probe - random projection, M2_plain: {g(sc['zmean_minus_rp_M2'])}",
          f"- z0 probe M2_plain - C_randproj: {g(sc['z0_M2_minus_z0_randproj'])}",
          f"- H2h agreement - 0.5, C_randproj: {g(sc['h2h_randproj_minus_0.5'])}"] + [
          f"- SR M2_plain - C_zero_z at h={k}: {g(t)}" for k, t in sc["sr_M2_minus_zero_by_h"].items()]
    s = res["sanity"]
    L += ["", f"Sanity: max |rebuilt Master state - env state| = {s['max_abs_dgs_rebuild']:.2e}; max |z recomputed - "
              f"z| = {s['max_abs_dz_recompute']:.2e}; canon k mismatches = {s['n_canon_k_mismatch']}; distinct t=0 "
              f"states per seed (M2_plain) = {D['M2_plain']['n_distinct_gs0']:.0f} of 648; z0 total variance "
              f"M2_plain {D['M2_plain']['z0_var']:.3f}, C_randproj {D['C_randproj']['z0_var']:.4f}.", ""]
    return "\n".join(L) + "\n"


def figures(ps, res, plt, figdir):
    col = {"M2_plain": "#1f77b4", "C_randproj": "#ff7f0e", "C_zero_z": "#2ca02c"}
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    # probes
    feats = [("probe_z0_base", "z t=0"), ("probe_rp_base", "rand proj"), ("probe_state_base", "full state")]
    for x, (c, lab) in enumerate(feats):
        for o, arm in zip((-0.15, 0.15), Z_ARMS):
            vv = ps[ps.arm == arm][c].dropna().to_numpy()
            ax[0].scatter(np.full(len(vv), x + o) + np.random.default_rng(x).uniform(-0.05, 0.05, len(vv)), vv, s=12,
                          color=col[arm], alpha=0.7, label=arm if x == 0 else None)
    ax[0].axhline(1 / 3, color="k", ls="--", lw=0.7)
    ax[0].set_xticks(range(len(feats)), [f[1] for f in feats])
    ax[0].set_ylabel("base-grouped CV accuracy for h")
    ax[0].set_title("H1h probes (per seed)")
    ax[0].legend(fontsize=8)
    # H2h
    for x, arm in enumerate(Z_ARMS):
        for o, c in zip((-0.15, 0.15), ("h2h_x_agree", "h2h_nx_agree")):
            vv = ps[ps.arm == arm][c].dropna().to_numpy()
            ax[1].scatter(np.full(len(vv), x + o), vv, s=12, color=col[arm], marker="o" if c.endswith("x_agree") else "x")
    ax[1].axhline(0.5, color="k", ls="--", lw=0.7)
    ax[1].set_xticks(range(len(Z_ARMS)), Z_ARMS)
    ax[1].set_title("H2h sign agreement (o crossing, x non-crossing)")
    # SR by h
    for arm in ARMS:
        m = [res["descriptive"][arm]["sr_by_h"][f"{hv:+.0f}"] for hv in H_VALUES]
        ax[2].errorbar(H_VALUES, [t[0] for t in m], yerr=[[t[0] - t[1] for t in m], [t[2] - t[0] for t in m]],
                       fmt="o-", capsize=3, color=col[arm], label=arm)
    ax[2].set_xticks(H_VALUES)
    ax[2].set_xlabel("hidden background shift h (m)")
    ax[2].set_ylabel("SR (E1H set)")
    ax[2].set_title("H3h: SR by h")
    ax[2].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.3)
    fig.suptitle("E1-h (post hoc follow-up, new jittered episodes, P10 checkpoints)")
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "e1h_summary.png"), dpi=130)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--arm", required=True)
    c.add_argument("--seed", type=int, required=True)
    c.add_argument("--limit", type=int, default=0)
    c.add_argument("--out-root", default="")
    r = sub.add_parser("run")
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--smoke", action="store_true")
    sub.add_parser("analyse")
    a = p.parse_args(argv)
    global OUT
    if a.cmd == "collect":
        if a.out_root:
            OUT = os.path.abspath(a.out_root)
        collect(a.arm, a.seed, a.limit)
    elif a.cmd == "run":
        run_all(a.workers, a.smoke)
    else:
        analyse()


if __name__ == "__main__":
    main()
