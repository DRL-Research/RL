"""Evaluation-only disturbances (src/baseline/disturb.py): what they change, and what they must leave alone."""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
N = 8
ENV = {**os.environ, "MAPS_N_CTRL": "8", "MAPS_N_SLOTS": "8", "MAPS_POS_RANGE": "200", "MAPS_VEL_RANGE": "30", "OMP_NUM_THREADS": "1"}
if os.environ.get("MAPS_N_CTRL", "3") != "8":
    # The car count is fixed when src.baseline.common is first imported, so this file runs in a process of its own.
    def test_in_a_process_with_eight_cars():
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", os.path.abspath(__file__)], env=ENV, cwd=REPO,
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-4000:]
else:
    sys.path[:0] = [REPO, os.path.join(REPO, "scripts")]
    from src.baseline import disturb as D
    spec = importlib.util.spec_from_file_location("dt", os.path.join(REPO, "scripts/cluster/2026-12-25-disturbances.py"))
    dt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dt)

    TRAIN = {"maps_q": "--method maps_q --own-obs egof --master-canon --master-arch attn --per-agent-z --embedding-size 4 --mixer qmix "
                       "--master-aux 1.0 --aux-target both --hidden 32,32 --learning-starts 1",
             "qmix": "--method qmix --own-obs egof --hidden 32,32 --learning-starts 1"}

    @pytest.fixture(scope="module")
    def work(tmp_path_factory):
        d = tmp_path_factory.mktemp("dt")
        dt.train_rows(N, str(d / "all.csv"), reps=1)
        pd.read_csv(d / "all.csv").iloc[::8].to_csv(d / "rows.csv", index=False)       # 6 training scenarios
        for m, flags in TRAIN.items():
            subprocess.run([sys.executable, "scripts/training/train_baseline.py", "--out", str(d / m), "--seed", "3", "--episodes", "20",
                            "--log-every", "0", "--train-manifest", "eval_manifests/SC8RW/id_train.csv", *flags.split()], env=ENV, cwd=REPO,
                           check=True, capture_output=True)
        return d

    _cache = {}

    def ev(work, method, *flags):
        import eval_job
        key = (method, flags)
        if key not in _cache:
            out = str(work / f"ev{len(_cache)}")
            eval_job.main(["--run", str(work / method), "--manifest", str(work / "rows.csv"), "--out", out, *flags])
            _cache[key] = pd.read_csv(os.path.join(out, "episodes.csv"))
        return _cache[key]

    def sched(work, cond):
        if cond not in _cache:
            out = str(work / f"sched_{cond}")
            assert dt.evaluate(N, "scheduler", 0, None, cond, str(work / "rows.csv"), out) == 0
            _cache[cond] = pd.read_csv(os.path.join(out, "episodes.csv"))
        return _cache[cond]

    SAME = ["success", "collision", "steps", "episode_reward", "per_vehicle_arrival_step", "min_gap", "min_ttc", "collision_step"]

    def same(a, b, cols=SAME):
        pd.testing.assert_frame_equal(a[cols], b[cols], check_exact=True)

    def differs(a, b):
        return not a[SAME].equals(b[SAME])

    def test_cars_are_nested_fixed_and_vary():
        sets = [[D.uncontrolled_cars(s, k) for k in (0, 1, 2, 4, 8)] for s in range(200)]
        for a in sets:
            assert [len(x) for x in a] == [0, 1, 2, 4, 8]
            assert all(set(x) <= set(y) for x, y in zip(a, a[1:]))
        share = np.bincount([a[1][0] for a in sets], minlength=8) / 200
        assert share.min() > .05 and D.uncontrolled_cars(5, 4) == D.uncontrolled_cars(5, 4)
        t = [D.outage_step(s, "random", 17) for s in range(500)]
        assert min(t) == 1 and max(t) == 16 and D.outage_step(3, "7", 0) == 7

    @pytest.mark.parametrize("method", ["maps_q", "qmix"])
    def test_safety_measures_do_not_change_the_rollout(work, method):
        a, b = ev(work, method), ev(work, method, "--safety")
        same(a, b, [c for c in a.columns if c != "wallclock_s"])
        assert not {"n_uncontrolled", "ttc_box_min"} & set(a.columns)

    def test_uncontrolled_cars_are_the_same_for_every_method(work):
        f = [ev(work, m, "--uncontrolled", "2", "--safety") for m in ("maps_q", "qmix")] + [sched(work, "k2"), sched(work, "k2_informed")]
        want = [json.dumps(D.uncontrolled_cars(s, 2)) for s in f[0].env_seed]
        assert all(list(e.uncontrolled_cars) == want for e in f)
        assert all((e.success <= e.success_obeying).all() for e in f)
        assert all((e.collision == (e.crash_obeying | e.crash_uncontrolled)).all() for e in f)
        assert differs(f[0], ev(work, "maps_q"))

    def test_all_cars_uncontrolled_is_the_idm_rule(work):
        import eval_job
        a, b = (ev(work, m, "--uncontrolled", "8") for m in ("maps_q", "qmix"))
        eval_job.main(["--method", "idm", "--run", str(work / "idm"), "--manifest", str(work / "rows.csv"), "--out", str(work / "idm_out")])
        c = pd.read_csv(work / "idm_out/episodes.csv")
        same(a, c), same(b, c), same(sched(work, "all_idm"), c)

    def test_messages_stop(work):
        none = ev(work, "maps_q")
        late = ev(work, "maps_q", "--outage-at", "99")
        same(none, late)
        assert (late.messages_lost == 0).all()
        zero, hold = (ev(work, "maps_q", "--outage-at", "3", "--outage-mode", m) for m in ("zero", "hold"))
        assert (zero.messages_lost == zero.steps - 3).all() and (hold.messages_lost == hold.steps - 3).all()
        rnd = ev(work, "maps_q", "--outage-at", "random", "--outage-typical", "17")
        assert list(rnd.outage_step) == [D.outage_step(s, "random", 17) for s in rnd.env_seed]
        # losing every message after the first one is what --z-loss-p 1 does
        same(ev(work, "maps_q", "--outage-at", "1"), ev(work, "maps_q", "--z-loss-p", "1.0", "--reps", "1"))

    def test_messages_the_workers_receive():
        import torch
        from types import SimpleNamespace
        from src.baseline.qmix import QMixLearner
        for zero in (False, True):
            s = SimpleNamespace(eval_z_latency=0, eval_z_loss_p=0.0, eval_z_out_from=2, eval_z_out_zero=zero, eval_z_lost=None, _z_hist=[], _z_rx=None, z_packets_lost=0)
            got = [float(QMixLearner._z_channel(s, torch.full((1, 2), float(t)))[0, 0]) for t in (1, 2, 3, 4)]
            assert got == ([1, 2, 0, 0] if zero else [1, 2, 2, 2]) and s.z_packets_lost == 2

    def test_scheduler_failure_keeps_the_last_command():
        class Policy:
            t = 0

            def episode_reset(self):
                self.t = 0

            def act(self, gs, ctrl, active):
                self.t += 1
                return [self.t] * N
        from types import SimpleNamespace
        args = SimpleNamespace(outage_at="2", outage_mode="hold")
        d = D.Disturbance(Policy().act, args, scheduler=True)
        d.begin(0, None)
        d.episode_reset()
        gs = np.zeros(N * 5, np.float32)
        assert [d.greedy_act(gs, np.zeros((N, 4)), np.ones(N, bool))[0] for _ in range(4)] == [1, 2, 2, 2] and d.lost == 2
        d.episode_reset()
        assert d.greedy_act(gs, np.zeros((N, 4)), np.ones(N, bool))[0] == 1

    def test_order(work):
        """QMIX's cars do not see an index, so their order cannot matter; the Master has a learned embedding per row."""
        same(ev(work, "qmix"), ev(work, "qmix", "--slot-perm", "1"))
        import torch
        from src.baseline.common import load_policy
        cfg = json.load(open(work / "maps_q/config.json"))
        torch.manual_seed(0)
        L = load_policy(str(work / "maps_q"), cfg).__self__
        s = torch.rand(1, N * 5)
        P = D.PermutedMaster(L.master, True)
        with torch.no_grad():
            z = L.master(s)
            assert torch.equal(P(s), z)                       # identity order
            P.order = D.slot_order(1, 1)
            assert not torch.allclose(P(s), z, atol=1e-4)     # not equivariant
            L.master.pos[:] = L.master.pos[:1].clone()        # the row embeddings are the only reason
            assert torch.allclose(P(s), L.master(s), atol=1e-5)

    @pytest.mark.parametrize("method,flags", [("qmix", ["--outage-at", "3"]), ("qmix", ["--slot-perm-net", "1"]), ("maps_q", ["--outage-at", "0"]),
                                              ("maps_q", ["--uncontrolled", "9"]), ("maps_q", ["--outage-at", "random"])])
    def test_meaningless_settings_are_refused(work, method, flags):
        with pytest.raises(SystemExit):
            ev(work, method, *flags)

    def test_scheduler_without_disturbance_is_the_plain_rule(work):
        sys.path.insert(0, os.path.join(REPO, "scripts/evaluation"))
        import eval_rules
        eval_rules.evaluate("fcfs", "SC8RW", "", dict(margin=.25, box=11.0), str(work / "plain"), manifest=str(work / "rows.csv"))
        same(pd.read_csv(work / "plain/episodes.csv"), sched(work, "none"))
        assert differs(sched(work, "k4"), sched(work, "k4_informed"))

    def test_time_to_collision_and_gap():
        half = (2.5, 1.0)
        def ttc(pa, ha, va, pb, hb, vb):
            u = np.array([[[np.cos(ha), np.sin(ha)], [np.cos(hb), np.sin(hb)]]])
            return D.pair_ttc(np.array([np.subtract(pb, pa)], float), np.array([vb * u[0, 1] - va * u[0, 0]]), u, half)[0]
        assert ttc((0, 0), 0, 10, (25, 0), 0, 5) == pytest.approx(4.0)                    # following: 20 m between bumpers at 5 m/s
        assert ttc((0, 0), 0, 10, (25, 0), np.pi, 10) == pytest.approx(1.0)               # head-on
        assert ttc((0, 0), 0, 10, (25, 4), np.pi, 10) == np.inf                           # opposite lanes pass
        assert ttc((-20, 0), 0, 10, (0, -20), np.pi / 2, 10) == pytest.approx(1.65)       # crossing at a right angle
        assert ttc((0, 0), 0, 5, (25, 0), 0, 10) == np.inf and ttc((0, 0), 0, 5, (3, 0), 0, 5) == 0
        gap = lambda pa, ha, pb, hb: D.pair_gap(np.array([pa], float), np.array([[np.cos(ha), np.sin(ha)]]), np.array([pb], float),
                                                np.array([[np.cos(hb), np.sin(hb)]]), half)[0]
        assert gap((0, 0), 0, (25, 0), 0) == pytest.approx(20) and gap((0, 0), 0, (0, 4), 0) == pytest.approx(2)
        assert gap((0, 0), 0, (6, 0), np.pi / 2) == pytest.approx(2.5) and gap((0, 0), 0, (1, 0), 1.0) == 0

    def test_safety_columns(work):
        e = pd.concat([ev(work, "maps_q", "--safety"), ev(work, "qmix", "--safety"), sched(work, "none")])
        c = e[e.collision == 1]
        assert len(c) and c.crash_pair.notna().all() and (c.gap_box_min == 0).all() and (c.ttc_below_limit == 1).all()
        assert e[e.collision == 0].crash_pair.isna().all() and (e[e.collision == 0].gap_box_min > 0).all()
        assert (e.hard_brake_car_steps_own <= e.hard_brake_car_steps).all() and (e.hard_brake_car_steps <= e.car_steps).all()
        assert all(sum(json.loads(p).values()) == N * (N - 1) // 2 for p in e.pair_counts)
        assert all(p in json.loads(q) for p, q in zip(c.crash_pair, c.pair_counts))

    def test_task_list_covers_every_evaluation_once():
        ev_ = dt.evaluations()
        assert len(ev_) == len({x[:3] + (x[4],) for x in ev_})
        assert {(n, m) for n, m, *_ in ev_} == {(n, m) for n in (8, 10, 12) for m in ("q_both", "qmix", "scheduler")}

    def test_analysis_reads_a_complete_round(work, monkeypatch):
        """Made-up episodes with a known difference go through the whole read-out."""
        spec = importlib.util.spec_from_file_location("an", os.path.join(REPO, "scripts/analysis/2026-12-25-disturbances-analyse.py"))
        an = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(an)
        monkeypatch.setattr(an.dt, "OUT", str(work / "round"))
        monkeypatch.setattr(an.dt, "models", lambda: [(n, m, s, None) for n in (8, 10, 12) for m in ("q_both", "qmix") for s in range(4)])
        base = pd.concat([sched(work, "none").assign(rep=r) for r in range(10)], ignore_index=True)
        rng = np.random.default_rng(0)
        for n, m, s, _, c in an.dt.evaluations():
            d = an.dt.folder(n, m, s, c)
            os.makedirs(d)
            rate = {"q_both": .9, "qmix": .7, "scheduler": .5}[m] if n != 12 else .6
            ok = (rng.random(len(base)) < rate).astype(int)
            base.assign(success=ok, success_obeying=ok, collision=1 - ok).to_csv(os.path.join(d, "episodes.csv"), index=False)
            open(os.path.join(d, "DONE"), "w").close()
        an.main()
        res = json.load(open(work / "round/DT.json"))
        assert res["primary"]["8"]["significant"] and res["primary"]["8"]["diff"] > .2 and not res["primary"]["12"]["diff"] > .2
        os.remove(os.path.join(an.dt.folder(8, "qmix", 0, "k1"), "DONE"))
        with pytest.raises(SystemExit):
            an.main()
