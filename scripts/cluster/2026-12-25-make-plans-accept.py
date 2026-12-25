"""Plans of docs/reports/2026-12-25/2026-12-25-preregistration-review-rounds.md.

  python scripts/cluster/2026-12-25-make-plans-accept.py

Cluster: MC12, DZ10, DZ12, DC12, IM10, IM12 and the tuning screens HMT, CPT, CQT. Mac: WT12.
"""
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("old", os.path.join(HERE, "2026-12-25-make-plans-double-old-fleets.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
eq, r, write = m.eq, m.r, m.write
MAPS = eq.MAIN["q_both"]
LABELS = " --master-aux 1.0 --aux-target both"
MAPS12 = m.MAPS_SINGLE[12]

HAMMER = "--method hammer --own-obs egof --master-canon --msg-dim 8 --lr 0.0003 --ent-coef 0.05"
COPA = ("--method copa --own-obs egof --master-canon --mixer-embed 128 --eps-decay-episodes 450 --target-update-episodes 50 "
        "--updates-per-episode 4 ")
CENTRAL = ("--method central_q --own-obs egof --master-arch attn --master-canon --mixer qmix --eps-decay-episodes 450 --hidden 128,128 "
           "--target-update-episodes 50 --updates-per-episode 4 ")
CL = " --agent-aux 1.0 --aux-target both"
copa = lambda d, k, l1, l2, lr: COPA + f"--embedding-size {d} --z-period {k} --copa-lambda1 {l1} --copa-lambda2 {l2} --lr {lr}"  # noqa: E731
SCREENS = {
    "HMT": {"hammer": [
        HAMMER, HAMMER + " --hammer-variant v2", HAMMER.replace("--lr 0.0003", "--lr 0.001") + " --hammer-variant v2",
        HAMMER.replace("--lr 0.0003", "--lr 0.001"), HAMMER.replace("--lr 0.0003", "--lr 0.003"), HAMMER.replace("0.05", "0.01"),
        HAMMER + " --batch-episodes 8", HAMMER + " --master-arch attn", HAMMER + " --hammer-variant v2 --master-arch attn",
        HAMMER.replace("--msg-dim 8", "--msg-dim 1"), HAMMER + " --hammer-variant v2 --batch-episodes 8",
        HAMMER.replace("0.05", "0.01") + " --hammer-variant v2"]},
    "CPT": {"copa": [copa(8, 4, .001, .0001, .0003), copa(8, 4, .001, .0001, .001), copa(8, 4, .01, .001, .001),
                     copa(8, 2, .001, .0001, .001), copa(128, 4, .001, .0001, .0003), copa(128, 4, .001, .0001, .001)]},
    "CQT": {"central_q": [CENTRAL + "--central-width 64 --lr 0.001" + CL, CENTRAL + "--central-width 64 --lr 0.0003" + CL,
                          CENTRAL + "--central-width 128 --lr 0.0003" + CL, CENTRAL + "--central-width 128 --lr 0.001" + CL,
                          CENTRAL + "--central-width 64 --lr 0.001", CENTRAL + "--central-width 128 --lr 0.0003"]},
}


def main():
    assert LABELS in MAPS
    write("MC12", "SC12RW", eq.FLAGS, {"q_both": 50, "qb_zero": 50, "qmix": 50}, 4300, [[["q_both", "qb_zero"], ["q_both", "qmix"]]], {})
    for i, n in enumerate((10, 12)):
        rnd, s0 = m.DOUBLE[n]
        di = eq.arms_of(f"{rnd}.json")["q_both"]
        write(f"DZ{n}", f"DI{n}RW", {"qb_zero": di + " --z-override zero"}, {"qb_zero": 20}, 4500 + 20 * i, [[["q_both", "qb_zero"]]],
              {"q_both": [[rnd, "q_both", r(s0, 10)], [f"DD{n}", "q_both", r(2200 + 200 * i, 10)]]})
        write(f"IM{n}", f"SC{n}RW", {"imitate": MAPS + " --imitate sched"}, {"imitate": 20}, 4540 + 20 * i, [[["q_both", "imitate"]]],
              {"q_both": MAPS12 if n == 12 else m.MAPS_SINGLE[10]})
    shared = MAPS.replace("--per-agent-z", "--shared-aux")
    write("DC12", "SC12RW", {"shared": shared, "no_labels": MAPS.replace(LABELS, ""), "every4": MAPS + " --z-period 4"},
          {"shared": 20, "no_labels": 20, "every4": 20}, 4600, [[["q_both", a] for a in ("shared", "no_labels", "every4")]], {"q_both": MAPS12})
    for i, (rnd, methods) in enumerate(SCREENS.items()):
        arms = {f"{k}_{j}": f for k, fl in methods.items() for j, f in enumerate(fl)}
        seeds = r(4700 + 10 * i, 3)
        jobs = [(a, s) for s in seeds for a in arms]
        p = {"round": rnd, "layout": "SC10RW", "episodes": 12000, "train_split": "tune", "evals": "val", "snapshot_at": [2000, 4000, 8000],
             "snapshot_evals": ["val"], "screen": True, "arms": arms, "arm_seeds": {a: seeds for a in arms}, "seeds": seeds,
             "alpha_one_sided": 0.025, "cpu_pin": m.CPU, "analyse": "scripts/analysis/2026-12-24-sizes-old-baselines-analyse.py",
             "shards": [jobs[k:k + 2] for k in range(0, len(jobs), 2)]}
        eq.json.dump(p, open(os.path.join(eq.D, f"2026-12-25-{rnd}.json"), "w"), indent=1)
        print(rnd, len(jobs), "runs", len(p["shards"]), "tasks")
    weak = MAPS.replace("--aux-target both", "--aux-target sched") + " --aux-corrupt 0.2 --aux-corrupt-mode fixed"
    # Both arms use the same seeds: with --aux-corrupt-mode fixed the seed also draws the teacher's mistakes.
    write("WT12", "SC12RW", {"maps_weak": weak, "copy_weak": weak + " --imitate sched"}, {"maps_weak": 20, "copy_weak": 20}, 4800,
          [[["maps_weak", "copy_weak"]]], {}, cpu_pin="Gil's Mac only (both arms); never pooled with cluster runs",
          analyse="scripts/analysis/2026-12-25-weak-teacher-analyse.py")
    f = os.path.join(eq.D, "2026-12-25-WT12.json")
    p = eq.json.load(open(f))
    seeds = r(4800, 20)
    jobs = [(a, s) for s in seeds for a in p["arms"]]
    p.update(seeds=seeds, arm_seeds={a: seeds for a in p["arms"]}, sources={a: [["WT12", a, seeds]] for a in p["arms"]},
             shards=[jobs[k:k + 2] for k in range(0, len(jobs), 2)])
    eq.json.dump(p, open(f, "w"), indent=1)


if __name__ == "__main__":
    main()
