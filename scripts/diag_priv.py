"""Diagnosis for P7: is the other cars' state *learnably* useful to a decentralised policy?

Supervised check on the SCR oracle data (docs/reports/2026-12-01/p0/jitter_oracle_SCR_raw npz):
every (config, episode) has a success table over the 216 open-loop delay plans. We rebuild each
episode's step-0 observation, then train a parameter-shared per-car network obs_i -> delay_i
(6 classes) with loss -log sum_{successful plans} prod_i p_i(plan_i), and score the joint argmax
plan on held-out episodes (2-fold by episode, as the oracle's CV). Encodings compared:

  own      own 4-D state                         (= VDN input)
  own+id   own state + agent one-hot
  nbr      own + other cars, relative, nearest-first, zero-padded (= VDN-privileged input)
  slot     own + agent one-hot + raw global state in fixed slot order (= vdn_full input)
  shifts   oracle features: config one-hot + every car's jitter (upper reference)

If `nbr` stays at the `own` level while `slot`/`shifts` approach the global oracle, the
nearest-first encoding is the bottleneck; if all stay at `own`, the mapping needs more data.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import warnings

import numpy as np
import torch
import torch.nn as nn

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jitter_oracle as JO  # noqa: E402


def build_obs(layout, idxs, n_eps, lo, hi):
    warnings.filterwarnings("ignore")
    from src.baseline import common as C
    JO._ARGS = argparse.Namespace(layout=layout, lo=lo, hi=hi)
    e = JO.env()
    out = {k: [] for k in ("own", "nbr", "slot", "gs", "jit")}
    for ci, idx in enumerate(idxs):
        for ep in range(n_eps):
            c = e.inner.config
            c["force_scenario_index"] = int(idx)
            c["jitter_seed"] = JO.episode_seed(layout, int(idx), ep)
            random.seed(0); np.random.seed(0)
            e.highway_env.reset()
            gs, ctrl, _ = e.views()
            out["own"].append(C.local_obs(gs, ctrl, "local", False))
            out["nbr"].append(C.local_obs(gs, ctrl, "nbr:inf", False))
            out["slot"].append(C.local_obs(gs, ctrl, "full", True))
            out["gs"].append(np.asarray(gs, np.float32))
            out["jit"].append(np.asarray(e.inner.last_jitter, np.float64))
    return {k: np.stack(v) for k, v in out.items()}


def train_eval(X, ok, plans, tr, te, n_ctrl, n_del, seed, hidden=128, epochs=400):
    """X: (E, n, d); ok: (E, P) bool; plans: (P, n) delay indices."""
    torch.manual_seed(seed)
    d = X.shape[-1]
    net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                        nn.Linear(hidden, n_del))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt = torch.tensor(X, dtype=torch.float32)
    okt = torch.tensor(ok)
    P = torch.tensor(plans)
    mu, sd = Xt[tr].reshape(-1, d).mean(0), Xt[tr].reshape(-1, d).std(0) + 1e-6
    Xn = (Xt - mu) / sd
    keep = okt[tr].any(1)                       # episodes no plan solves carry no signal
    tri = torch.tensor(tr)[keep]
    for _ in range(epochs):
        lp = torch.log_softmax(net(Xn[tri]), -1)                       # (B, n, D)
        lpp = sum(lp[:, i, P[:, i]] for i in range(n_ctrl))           # (B, P)
        lpp = lpp.masked_fill(~okt[tri], -1e9)
        loss = -torch.logsumexp(lpp, 1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        def score(idx):
            a = net(Xn[idx]).argmax(-1)                                # (B, n)
            pid = (a[:, None, :] == P[None]).all(-1).float().argmax(1)
            return float(okt[idx, :][torch.arange(len(idx)), pid].float().mean())
        return score(torch.tensor(tr)), score(torch.tensor(te))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="docs/reports/2026-12-01/p0/jitter_oracle_SCR_e40cv_raw.npz")
    p.add_argument("--layout", default="SCR")
    p.add_argument("--lo", type=float, default=-40.0)
    p.add_argument("--hi", type=float, default=30.0)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--out", default="docs/reports/2026-12-02/diag/diag_priv_supervised.json")
    a = p.parse_args()
    R = np.load(a.raw)
    steps, shifts, delays, idxs = R["steps"], R["shifts"], list(R["delays"]), R["scenario_index"]
    Cn, E, Pn = steps.shape
    n = 3
    import itertools
    plans = np.array(list(itertools.product(range(len(delays)), repeat=n)))
    ok = (steps >= 0).reshape(Cn * E, Pn)
    cache = os.path.join(os.path.dirname(a.out), "diag_obs_cache.npz")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    if os.path.exists(cache):
        O = dict(np.load(cache))
    else:
        O = build_obs(a.layout, idxs, E, a.lo, a.hi)
        np.savez_compressed(cache, **O)
    jd = np.abs(O["jit"].reshape(Cn * E, -1) - shifts.reshape(Cn * E, -1)).max()
    print(f"jitter replay max |diff| vs oracle: {jd:.2e}", flush=True)
    assert jd < 1e-6, "step-0 replay does not match the oracle episodes"
    eye = np.eye(n, dtype=np.float32)
    own = O["own"]
    cfg = np.repeat(np.eye(Cn, dtype=np.float32), E, 0)                    # (CE, Cn)
    sh = shifts.reshape(Cn * E, -1).astype(np.float32) / 40.0
    feats = {
        "own": own,
        "own+id": np.concatenate([own, np.broadcast_to(eye, own.shape[:1] + eye.shape)], -1),
        "nbr": O["nbr"],
        "slot": O["slot"],
        "shifts": np.concatenate([np.broadcast_to(eye, (len(own),) + eye.shape),
                                  np.repeat(np.concatenate([cfg, sh], 1)[:, None], n, 1)], -1),
    }
    ep = np.tile(np.arange(E), Cn)
    folds = [(np.where(ep % 2 == 0)[0], np.where(ep % 2 == 1)[0]),
             (np.where(ep % 2 == 1)[0], np.where(ep % 2 == 0)[0])]
    res = {"global_oracle_any_plan": float(ok.any(1).mean())}
    for k, X in feats.items():
        trs, tes = [], []
        for s in range(a.seeds):
            for tr, te in folds:
                r_tr, r_te = train_eval(np.ascontiguousarray(X), ok, plans, tr, te, n, len(delays), s)
                trs.append(r_tr); tes.append(r_te)
        res[k] = {"train": float(np.mean(trs)), "heldout": float(np.mean(tes)),
                  "heldout_sd": float(np.std(tes)), "dim": int(X.shape[-1])}
        print(f"{k:7s} dim {X.shape[-1]:3d}  train {np.mean(trs):.3f}  held-out {np.mean(tes):.3f} ± {np.std(tes):.3f}",
              flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
