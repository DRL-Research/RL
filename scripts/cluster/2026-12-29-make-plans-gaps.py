"""Plans of docs/reports/2026-12-29/2026-12-29-preregistration-gaps.md: every cell of the paper that says "pending" or "not run".

  python scripts/cluster/2026-12-29-make-plans-gaps.py now              CD8/10/12 and IM8 (cluster); CMM12, QT10, QTD10, CR10, CRD10, HMT3 (Mac)
  python scripts/cluster/2026-12-29-make-plans-gaps.py tune4 A B C ...   HMT4: settings of HMT3 again on new seeds, or NAME=FLAGS for a new one
  python scripts/cluster/2026-12-29-make-plans-gaps.py hammer FLAGS      HM12, HR12, HR10, HRD10 (Mac) and HC8, HC10, HE8, HE10, HE12 (cluster)
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("closest", os.path.join(HERE, "2026-12-26-make-plans-closest.py"))
cl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cl)
old, more, eq, r, rw, MAC = cl.old, cl.more, cl.eq, cl.r, cl.rw, cl.MAC
OUT = os.path.join(eq.R, "docs/reports/2026-12-29")
HAMMER = "--method hammer --own-obs egof --master-canon --msg-dim 8 "
H18 = HAMMER + "--ent-coef 0.05 --lr 0.0003 --hammer-relu"
LATE = rw.CHANNEL.replace(" --label-at-use", "")      # HAMMER and COPA have no labels
FINAL_ONLY = dict(sources={}, cpu_pin=MAC, analyse="scripts/cluster/2026-12-26-realistic-more.py")


def write(rnd, *a, **kw):
    eq.D = OUT
    old.write(rnd, *a, **kw)
    os.replace(os.path.join(OUT, f"2026-12-25-{rnd}.json"), os.path.join(OUT, f"2026-12-29-{rnd}.json"))


def double(n):
    rnd, s0 = old.DOUBLE[n]
    return {"q_both": [[rnd, "q_both", r(s0, 10)], [f"DD{n}", "q_both", r(2000 + 100 * (n - 8), 10)]]}


def screen(rnd, arms, seeds):
    p = json.load(open(os.path.join(cl.SRC, "2026-12-25-HMT.json")))
    jobs = [(a, s) for s in seeds for a in arms]
    p.update(round=rnd, arms=arms, arm_seeds={a: seeds for a in arms}, seeds=seeds, cpu_pin="Gil's Mac",
             shards=[jobs[i:i + 2] for i in range(0, len(jobs), 2)])
    json.dump(p, open(os.path.join(OUT, f"2026-12-29-{rnd}.json"), "w"), indent=1)
    print(rnd, len(jobs), "runs")


HMT3 = {"hammer_18": H18, "hammer_20": H18 + " --hammer-variant v2", "hammer_21": H18 + " --master-arch attn", "hammer_22": H18 + " --n-epochs 10",
        "hammer_23": H18 + " --batch-episodes 8 --n-epochs 10", "hammer_24": H18.replace("0.0003", "0.001"), "hammer_25": H18 + " --master-lr 0.001",
        "hammer_26": H18.replace("0.05", "0.02"), "hammer_27": H18 + " --agent-reward own"}


def now():
    cmm = json.load(open(os.path.join(cl.OUT, "2026-12-26-CMM12.json")))
    a = {m: cmm["arms"][m] for m in ("copa", "central_q")}
    fam = [[["q_both", m] for m in a]]
    for i, n in enumerate((8, 10, 12)):
        write(f"CD{n}", f"DI{n}RW", {"copa": a["copa"], "central_q": a["central_q"] + more.MARGIN}, {"central_q": 20, "copa": 20}, 5800 + 40 * i, fam, double(n))
    copy = json.load(open(os.path.join(cl.OUT, "2026-12-26-IMM12.json")))["arms"]
    write("IM8", "SC8RW", copy, {"imitate": 20}, 5920, [[["q_both", "imitate"]]], {"q_both": old.MAPS_SINGLE[8]})
    # CMM12 without its HAMMER arm: same seeds and shards otherwise
    p = {**cmm, "arms": a, "arm_seeds": {m: cmm["arm_seeds"][m] for m in a}, "families": fam, "alpha_one_sided": 0.0166}
    p["seeds"] = sorted(sum(p["arm_seeds"].values(), []))
    p["sources"] = {k: v for k, v in cmm["sources"].items() if k != "hammer"}
    jobs = [(m, p["arm_seeds"][m][k]) for k in range(20) for m in ("central_q", "copa")]
    p["shards"] = [jobs[i:i + 2] for i in range(0, 40, 2)]
    json.dump(p, open(os.path.join(OUT, "2026-12-29-CMM12.json"), "w"), indent=1)
    qmix = eq.MAIN["qmix"]
    assert qmix == json.load(open(os.path.join(cl.SRC, "2026-12-25-MC12.json")))["arms"]["qmix"]
    write("QT10", "SC10RW", {"qmix_ideal": qmix}, {"qmix_ideal": 40}, 5960, [], {}, **FINAL_ONLY)
    write("QTD10", "DI10RW", {"qmix_ideal": qmix}, {"qmix_ideal": 20}, 6000, [], {}, **FINAL_ONLY)
    for rnd, layout, margin, first in (("CR10", "SC10RW", "", 6020), ("CRD10", "DI10RW", more.MARGIN, 6080)):
        arms = {"copa_real": a["copa"] + rw.WORLD + LATE, "central_q_real": a["central_q"] + margin + rw.WORLD + rw.CHANNEL,
                "imitate_real": copy["imitate"] + margin + rw.WORLD + rw.CHANNEL}
        write(rnd, layout, arms, {m: 20 for m in arms}, first, [], {}, **FINAL_ONLY)
    screen("HMT3", HMT3, r(5940, 4))


def tune4(names):
    arms = {n.split("=", 1)[0]: H18 + " " + n.split("=", 1)[1] if "=" in n else HMT3[n] for n in names}
    screen("HMT4", arms, r(6200, 4))


def hammer(flags):
    fam = [[["q_both", "hammer"]]]
    write("HM12", "SC12RW", {"hammer": flags}, {"hammer": 20}, 6280, fam, {"q_both": cl.MC12}, cpu_pin=MAC, alpha_one_sided=0.0083)
    for rnd, layout, first in (("HR12", "SC12RW", 6300), ("HR10", "SC10RW", 6320), ("HRD10", "DI10RW", 6340)):
        write(rnd, layout, {"hammer_real": flags + rw.WORLD + LATE}, {"hammer_real": 20}, first, [], {}, **FINAL_ONLY)
    if flags != H18:      # the cluster cells already hold this setting otherwise
        write("HC8", "SC8RW", {"hammer": flags}, {"hammer": 20}, 6360, fam, {"q_both": old.MAPS_SINGLE[8]})
        write("HC10", "SC10RW", {"hammer": flags}, {"hammer": 20}, 6380, fam, {"q_both": old.MAPS_SINGLE[10][:1]})
        for i, n in enumerate((8, 10, 12)):
            write(f"HE{n}", f"DI{n}RW", {"hammer": flags}, {"hammer": 20}, 6400 + 20 * i, fam, double(n))


if __name__ == "__main__":
    {"now": now, "tune4": lambda: tune4(sys.argv[2:]), "hammer": lambda: hammer(sys.argv[2])}[sys.argv[1]]()
