"""Diagnosis for P7: does a simple, smooth rule turn full information into success on SCR?

Closed-loop first-come-first-served by time-to-centre (TTC = distance / speed, metres from the
simulator). A controlled car keeps going (action 1) if it is committed (past the centre or within
COMMIT m of it) or if its TTC is at least MARGIN s below every other *approaching* car's TTC
(scope 'all' = controlled + background, 'ctrl' = controlled only); otherwise it yields (0).
'own' variants see nothing about others. Episodes = the oracle's (config, episode) jitter seeds.

Parameters (margin 0 s, commit 15 m, rear gap 25 m) were picked on episodes 0-3 of each config;
the reported numbers use episodes 4-39 only.
"""
import argparse, json, os, random, sys, warnings
import numpy as np
_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir)); sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jitter_oracle as JO  # noqa: E402


REAR_GAP = 20.0


def make_policy(e, scope, margin, commit):
    def act(gs, ct, a):
        env = e.inner
        ctrl = list(env.controlled_vehicles)
        ids = {id(v) for v in ctrl}
        others_pool = [v for v in env.road.vehicles if (scope == "all" or id(v) in ids)]
        def ttc(v):
            p, vel = np.asarray(v.position, float), np.asarray(v.velocity, float)
            return np.linalg.norm(p) / max(np.linalg.norm(vel), 0.5), float(p @ vel) < 0, np.linalg.norm(p)
        acts = []
        for v in ctrl:
            if v not in env.road.vehicles:
                acts.append(1); continue
            t, appr, dist = ttc(v)
            if not appr or dist < commit:
                acts.append(1); continue
            # background cars do not brake: never yield with a car closing in from behind in our lane
            pv = np.asarray(v.position, float); u = pv / max(np.linalg.norm(pv), 1e-6)
            rear = False
            for w in env.road.vehicles:
                if w is v: continue
                pw = np.asarray(w.position, float); dw = np.linalg.norm(pw)
                if dw > dist and abs(u[0] * pw[1] - u[1] * pw[0]) < 3.0 and pw @ u > 0:
                    gap = dw - dist
                    if gap < REAR_GAP:
                        rear = True
            if rear:
                acts.append(1); continue
            go = True
            for w in others_pool:
                if w is v: continue
                tw, aw, dw = ttc(w)
                if (aw and tw <= t + margin) or (not aw and dw < commit):
                    go = False; break
            acts.append(1 if go else 0)
        return acts[: len(ct)]
    return act


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layout", default="SCR"); p.add_argument("--lo", type=float, default=-40); p.add_argument("--hi", type=float, default=30)
    p.add_argument("--episodes", type=int, default=40)
    p.add_argument("--ep-start", type=int, default=4, help="episodes 0..3 were used to pick the parameters")
    p.add_argument("--out", default="docs/reports/2026-12-02/diag/diag_fcfs.json")
    a = p.parse_args()
    warnings.filterwarnings("ignore")
    from src.baseline.common import run_episode
    from src.experiment.scenario_registry import scenario_set_for_layout
    JO._ARGS = argparse.Namespace(layout=a.layout, lo=a.lo, hi=a.hi)
    e = JO.env()
    idxs = np.load("docs/reports/2026-12-01/p0/jitter_oracle_SCR_e40cv_raw.npz")["scenario_index"]
    res = {}
    global REAR_GAP
    for scope, margin, commit, rg in [(sc, m, c, g) for sc, m, c, g in (("all", 0.0, 15.0, 25.0), ("ctrl", 0.0, 15.0, 25.0), ("all", 0.0, 15.0, 0.0))]:
            REAR_GAP = rg
            if True:
                ok = []
                for idx in idxs:
                    for ep in range(a.ep_start, a.episodes):
                        c = e.inner.config
                        c["force_scenario_index"] = int(idx); c["jitter_seed"] = JO.episode_seed(a.layout, int(idx), ep)
                        random.seed(0); np.random.seed(0)
                        _, _, steps, crashed, _, _, info = run_episode(e, make_policy(e, scope, margin, commit))
                        ok.append(info["arrived"] == 3 and not crashed)
                k = f"{scope}_m{margin}_c{commit:g}_rear{rg:g}"
                res[k] = float(np.mean(ok)); print(k, round(res[k], 3), flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
