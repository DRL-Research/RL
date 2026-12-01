"""Own-state bound for rotation-invariant ('ego') Workers, from the exact coarse-oracle tables.

A Worker with --own-obs ego sees its distance to the centre and its velocity, not its approach,
so its policy is one shared table: (initial distance [, own turn]) -> open-loop delay, the same
for every car and every config (parameter sharing; rotations look identical). We optimise that
table by coordinate ascent from many random starts (a lower bound on the true optimum) over the
tables of scripts/coarse_oracle.py and write a pipeline-readable oracle JSON:
  global_oracle       some plan solves (config, hidden value)      (needs the global state)
  own_state_estimate  best shared ego table, own turn included (conservative: the turn is only
                      partly visible in ego features)

  python scripts/ego_oracle.py --raw docs/reports/2026-12-02/coarse/coarse_B_bg3_raw.npz --combos 4 --layout SC
"""
import argparse, json, os, random, sys, warnings
import numpy as np
_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)); sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coarse_oracle as CO  # noqa: E402


def car_keys(idxs):
    warnings.filterwarnings("ignore")
    CO._A = argparse.Namespace(values=[0.0], cars="all")
    e = CO.env()
    rows = []
    for idx in idxs:
        c = e.inner.config
        c["force_scenario_index"] = int(idx); c["jitter_code"] = 0
        random.seed(0); np.random.seed(0); e.highway_env.reset()
        r = []
        for v in e.inner.controlled_vehicles:
            last = e.inner.road.network.get_lane(v.route[-1])
            dh = (last.heading_at(last.length) - v.heading + np.pi) % (2 * np.pi) - np.pi
            r.append((int(round(float(np.linalg.norm(v.position)))), "L" if dh > 0.5 else ("R" if dh < -0.5 else "S")))
        rows.append(r)
    return rows


def best_table(ok, kid, D, starts, seed=0):
    """ok: (cases, plans) success; kid: (cases, 3) key index per car -> best shared-table score."""
    rng = np.random.default_rng(seed)
    nk = int(kid.max()) + 1
    def score(t):
        p = (t[kid[:, 0]] * D + t[kid[:, 1]]) * D + t[kid[:, 2]]
        return ok[np.arange(len(ok)), p].mean()
    best = 0.0
    for _ in range(starts):
        tab = rng.integers(0, D, nk); cur = score(tab); imp = True
        while imp:
            imp = False
            for k in range(nk):
                for v in range(D):
                    t2 = tab.copy(); t2[k] = v; s = score(t2)
                    if s > cur + 1e-12:
                        tab, cur, imp = t2, s, True
        best = max(best, cur)
    return float(best)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True)
    p.add_argument("--combos", default="all", help="comma list of combination codes to keep, or 'all'")
    p.add_argument("--layout", required=True)
    p.add_argument("--starts", type=int, default=400)
    p.add_argument("--out-dir", default="docs/reports/2026-12-02/coarse")
    a = p.parse_args()
    R = np.load(a.raw)
    st, idxs, D = R["steps"], R["scenario_index"], len(R["delays"])
    keep = list(range(st.shape[1])) if a.combos == "all" else [int(x) for x in a.combos.split(",")]
    st = st[:, keep]                                          # (configs, combos, plans)
    ok = (st >= 0).reshape(-1, st.shape[-1])
    rows = car_keys(idxs)
    res = {"layout": a.layout, "own_obs": "ego", "raw": a.raw, "combos": keep, "n_configs": len(idxs),
           "global_oracle": float(ok.any(1).mean())}
    for name, f in (("dist", lambda q: q[0]), ("dist_turn", lambda q: q), ("abs_config", None)):
        if f is None:   # reference: absolute own state identifies the config -> per-config best plan
            res["config_only_bound"] = float((st >= 0).mean(1).max(-1).mean())
            continue
        keys = sorted({f(q) for r in rows for q in r}); K = {k: i for i, k in enumerate(keys)}
        kid = np.repeat(np.array([[K[f(q)] for q in r] for r in rows]), len(keep), 0)
        res[f"own_ego_{name}"] = best_table(ok, kid, D, a.starts)
        res[f"n_keys_{name}"] = len(keys)
    res["own_state_estimate"] = max(res["own_ego_dist"], res["own_ego_dist_turn"])
    res["info_gap_estimate"] = res["global_oracle"] - res["own_state_estimate"]
    out = os.path.join(a.out_dir, f"jitter_oracle_{a.layout}.json")
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
