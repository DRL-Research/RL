"""Run plans of docs/reports/2026-12-23/2026-12-23-preregistration-round2.md (deterministic).

  python scripts/cluster/2026-12-23-make-plans-round2.py

Every MAPS-type arm uses arrival-order labels only. Flags come from the C7 plan, never retyped.
"""
import json
import os

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
OUT, DATE = os.path.join(R, "docs/reports/2026-12-23"), "2026-12-23"
C7 = json.load(open(os.path.join(R, "docs/reports/2026-12-04/ss/C7.json")))["arms"]
CPU = "BGU cluster AMD cpu128 only (--constraint=cpu128), no time limit, no --nice, 2 CPUs per 2-job shard"


def sub(flags, old, new):
    assert flags.count(old) == 1, (old, flags)
    return " ".join(flags.replace(old, new).split())


MAPS, QMIX = sub(C7["q_both"], "--aux-target both", "--aux-target order"), C7["qmix"]


def write(rnd, layout, arms, split="id", evals="id,val", analyse="round2", **kw):
    """arms: {name: (flags, seeds)}; seed-major order over arms."""
    n = max(len(s) for _, s in arms.values())
    jobs = [[a, s[i]] for i in range(n) for a, (_, s) in arms.items() if i < len(s)]
    p = {"round": rnd, "layout": layout, "episodes": 12000, "train_split": split, "evals": evals,
         "snapshot_at": [2000, 4000, 8000], "snapshot_evals": [split], "arms": {a: f for a, (f, _) in arms.items()},
         "arm_seeds": {a: list(s) for a, (_, s) in arms.items()}, "seeds": sorted(x for _, s in arms.values() for x in s),
         "alpha_one_sided": 0.025, "cpu_pin": CPU, "analyse": f"scripts/analysis/{DATE}-{analyse}-analyse.py", **kw,
         "shards": [jobs[i:i + 2] for i in range(0, len(jobs), 2)]}
    json.dump(p, open(os.path.join(OUT, f"{DATE}-{rnd}.json"), "w"), indent=1)
    print(rnd, len(jobs), "jobs", len(p["shards"]), "shards")


def to(n):
    return {"manifest": f"SC{n}RW/eval_id.csv", "env": {"MAPS_TRANSFER": "1", "MAPS_N_CTRL": str(n), "MAPS_N_SLOTS": str(n)}}


def main():
    command, qmix_order = MAPS + " --z-discrete 2", QMIX + " --agent-aux 1.0"
    write("V10", "SC10RW", {
        "command": (command, range(630, 650)), "qmix_order": (qmix_order, range(650, 660)),
        "copa_k4": (MAPS + " --z-period 4", range(660, 670)),
        "shared8": (sub(MAPS, "--per-agent-z", "--shared-aux"), range(670, 680)),
        "shuffled": (MAPS + " --z-control shuffled", range(680, 690))}, reference="OL10")
    write("V12", "SC12RW", {"command": (command, range(690, 710)), "qmix_order": (qmix_order, range(710, 720))},
          reference="OL12")
    write("MO", "SC12RW", {f"maps_{k}": (f"{MAPS} --mix-layouts {m}", range(720, 730))
                           for k, m in (("all", "SC8RW,SC10RW,SC12RW"), ("small", "SC8RW,SC10RW"))},
          shift_evals={"t8": to(8), "t10": to(10)})
    for k in range(3):
        write(f"HO{k}", "SC10RW", {"maps_order": (MAPS, range(730 + 5 * k, 735 + 5 * k))}, f"loto_f{k}", f"loto_f{k},all")
    write("TO", "SC8RW", {"maps_order": (MAPS, range(745, 755))}, env={"MAPS_MODEL_SLOTS": "12"},
          shift_evals={"t10": to(10), "t12": to(12)})
    # Mac round: embedding sizes, all four arms trained on the Mac
    seeds, arms = range(760, 769), {f"d{d}": sub(MAPS, "--embedding-size 8", f"--embedding-size {d}") for d in (8, 2, 4, 16)}
    p = {"round": "DS10", "layout": "SC10RW", "episodes": 12000, "train_split": "id", "evals": "id", "snapshot_at": [2000, 4000, 8000],
         "snapshot_evals": ["id"], "seeds": list(seeds), "arms": arms, "endpoints": ["auc_id", "id_12k"], "alpha_one_sided": 0.025,
         "contrasts": [["d8", "d2"], ["d8", "d4"], ["d8", "d16"]], "cpu_pin": "Gil's Mac only (all arms); never pooled with cluster runs",
         "analyse": "scripts/analysis/2026-12-22-mac-analyse.py", "shards": [[[a, s] for a in arms] for s in seeds]}
    json.dump(p, open(os.path.join(OUT, "2026-12-23-DS10.json"), "w"), indent=1)
    print("DS10", len(arms) * len(seeds), "jobs")


if __name__ == "__main__":
    main()
