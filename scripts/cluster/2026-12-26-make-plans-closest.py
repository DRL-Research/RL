"""Plans of docs/reports/2026-12-26/2026-12-26-preregistration-closest-methods.md.

  python scripts/cluster/2026-12-26-make-plans-closest.py copy     IMM12, copying the scheduler at 12 cars (Mac)
  python scripts/cluster/2026-12-26-make-plans-closest.py tune     HMT2, a second tuning round for HAMMER (Mac)
  python scripts/cluster/2026-12-26-make-plans-closest.py final    CM8, CM10, HD8/10/12 (cluster), CMM12 and CMR12 (Mac), from the choices
                                                                   in results/SS/{HMT,HMT2,CPT,CQT}/*_look.json
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), os.path.join(HERE, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


old, more = load("2026-12-25-make-plans-double-old-fleets"), load("2026-12-26-realistic-more")
eq, r, rw = old.eq, old.r, more.rw
SRC = os.path.join(eq.R, "docs/reports/2026-12-25")
OUT = os.path.join(eq.R, "docs/reports/2026-12-26")
MAC = "Gil's Mac only (all arms); never pooled with cluster runs"
MC12 = [["MC12", "q_both", r(4300, 20)]]        # MC12's first 20 seeds of MAPS, fixed before any of them was read
SCREENS = {"hammer": ("HMT", "HMT2"), "copa": ("CPT",), "central_q": ("CQT",)}


def write(rnd, *a, **kw):
    eq.D = OUT
    old.write(rnd, *a, **kw)
    os.replace(os.path.join(OUT, f"2026-12-25-{rnd}.json"), os.path.join(OUT, f"2026-12-26-{rnd}.json"))


def tune():
    """A second tuning round for HAMMER: more episodes per update at higher learning rates, and the hidden layers of our IPPO."""
    base = "--method hammer --own-obs egof --master-canon --ent-coef 0.05 --msg-dim "
    sets = ["8 --lr 0.001 --batch-episodes 8", "8 --lr 0.003 --batch-episodes 8", "8 --lr 0.01 --batch-episodes 8",
            "8 --lr 0.003 --batch-episodes 16", "1 --lr 0.003 --batch-episodes 8", "8 --lr 0.001 --batch-episodes 8 --master-arch attn",
            "8 --lr 0.0003 --hammer-relu", "8 --lr 0.001 --batch-episodes 8 --hammer-relu"]
    p = json.load(open(os.path.join(SRC, "2026-12-25-HMT.json")))
    arms, seeds = {f"hammer_{12 + i}": base + x for i, x in enumerate(sets)}, [4700, 4701, 4702]
    jobs = [(a, s) for s in seeds for a in arms]
    p.update(round="HMT2", arms=arms, arm_seeds={a: seeds for a in arms}, seeds=seeds, cpu_pin="Gil's Mac",
             shards=[jobs[i:i + 2] for i in range(0, len(jobs), 2)])
    json.dump(p, open(os.path.join(OUT, "2026-12-26-HMT2.json"), "w"), indent=1)
    print("HMT2", len(jobs), "runs", len(p["shards"]), "tasks")


def copy():
    im = json.load(open(os.path.join(SRC, "2026-12-25-IM12.json")))["arms"]
    write("IMM12", "SC12RW", im, {"imitate": 20}, 5060, [[["q_both", "imitate"]]], {"q_both": MC12}, cpu_pin=MAC)


def final():
    arms = {}
    for m, rounds in SCREENS.items():
        rows, flags = [], {}
        for s in rounds:
            rows += json.load(open(os.path.join(eq.R, "results/SS", s, f"{s}_look.json")))["rows"]
            flags |= json.load(open(os.path.join(OUT, "2026-12-26-HMT2.json") if s == "HMT2" else os.path.join(SRC, f"2026-12-25-{s}.json")))["arms"]
        best = max(rows, key=lambda r: (r["final"], r["avg"]))      # best final validation success (amendment of 27 December), not the screens' "chosen"
        arms[m] = flags[best["arm"]]
        print(m, best["arm"], arms[m], f"validation {best['avg']:.3f} average, {best['final']:.3f} final")
    fam = [[["q_both", m] for m in arms]]
    write("CMM12", "SC12RW", arms, {m: 20 for m in arms}, 5000, fam, {"q_both": MC12}, cpu_pin=MAC)
    write("CM8", "SC8RW", arms, {m: 20 for m in arms}, 5200, fam, {"q_both": old.MAPS_SINGLE[8]})
    write("CM10", "SC10RW", arms, {m: 30 for m in arms}, 5300, fam, {"q_both": old.MAPS_SINGLE[10][:1]})
    for i, n in enumerate((8, 10, 12)):
        rnd, s0 = old.DOUBLE[n]
        write(f"HD{n}", f"DI{n}RW", arms, {"hammer": 20}, 5400 + 20 * i, [[["q_both", "hammer"]]],
              {"q_both": [[rnd, "q_both", r(s0, 10)], [f"DD{n}", "q_both", r(2000 + 200 * i, 10)]]})
    channel = {"hammer": rw.CHANNEL.replace(" --label-at-use", ""), "copa": rw.CHANNEL.replace(" --label-at-use", ""), "central_q": rw.CHANNEL}
    write("CMR12", "SC12RW", {f"{m}_real": a + rw.WORLD + channel[m] for m, a in arms.items()}, {f"{m}_real": 20 for m in arms}, 5100, [], {},
          sources={}, cpu_pin=MAC, analyse="scripts/cluster/2026-12-26-realistic-more.py")


if __name__ == "__main__":
    {"copy": copy, "tune": tune, "final": final}[sys.argv[1]]()
