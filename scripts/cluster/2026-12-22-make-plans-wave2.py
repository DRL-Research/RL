"""Run plans of docs/reports/2026-12-22/2026-12-22-preregistration-wave2.md (deterministic).

  python scripts/cluster/2026-12-22-make-plans-wave2.py

SZ10 one shared proto-plan; MX training on several car counts; AB10 auxiliary-label ablation; RV10 direct commands,
COPA-style coach and full peer observation. Flags are derived from the C7 plan, never retyped.
"""
import json
import os

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
OUT = os.path.join(R, "docs/reports/2026-12-22")
C7 = json.load(open(os.path.join(R, "docs/reports/2026-12-04/ss/C7.json")))
CPU = "BGU cluster AMD cpu128 only (--constraint=cpu128), no time limit, no --nice, 2 CPUs per 2-job shard"
MAPS, QMIX = C7["arms"]["q_both"], C7["arms"]["qmix"]


def sub(flags, *pairs):
    for old, new in pairs:
        assert flags.count(old) == 1, (old, flags)
        flags = flags.replace(old, new)
    return " ".join(flags.split())


def write(rnd, layout, seeds, arms, analyse, **kw):
    jobs = [[a, s] for s in seeds for a in arms]
    p = {"round": rnd, "layout": layout, "episodes": 12000, "train_split": "id", "evals": "id,val",
         "snapshot_at": [2000, 4000, 8000], "snapshot_evals": ["id"], "seeds": list(seeds), "arms": arms,
         "alpha_one_sided": 0.025, "cpu_pin": CPU, "analyse": f"scripts/analysis/2026-12-22-{analyse}-analyse.py",
         **kw, "shards": [jobs[i:i + 2] for i in range(0, len(jobs), 2)]}
    json.dump(p, open(os.path.join(OUT, f"2026-12-22-{rnd}.json"), "w"), indent=1)
    print(rnd, len(jobs), "jobs", len(p["shards"]), "shards")


def main():
    vs_c7 = dict(comparator={"round": "C7", "arm": "q_both", "seeds": C7["seeds"]}, endpoints=["auc_id", "id_12k"])
    aux = "--master-aux 1.0 --aux-target both"
    write("SZ10", "SC10RW", range(500, 510), {
        "shared8": sub(MAPS, ("--per-agent-z", "--shared-aux")),
        "shared8_id": sub(MAPS, ("--per-agent-z", "--shared-aux --agent-id")),
        "shared80_id": sub(MAPS, ("--per-agent-z", "--shared-aux --agent-id"), ("--embedding-size 8", "--embedding-size 80")),
    }, "arms", noninferiority_margin=0.03, **vs_c7)
    t = {f"t{n}": {"manifest": f"SC{n}RW/eval_id.csv", "env": {"MAPS_TRANSFER": "1", "MAPS_N_CTRL": str(n),
                                                             "MAPS_N_SLOTS": str(n)}} for n in (8, 10)}
    write("MX", "SC12RW", range(510, 520), {
        f"{m}_{k}": f"{fl} --mix-layouts {mix}" for k, mix in (("all", "SC8RW,SC10RW,SC12RW"), ("small", "SC8RW,SC10RW"))
        for m, fl in (("maps", MAPS), ("qmix", QMIX))}, "mixed", shift_evals=t,
        native={"8": ["C9", C9_SEEDS], "10": ["C7", C7["seeds"]], "12": ["C8", C8_SEEDS]})
    write("AB10", "SC10RW", range(520, 530), {
        "aux_none": sub(MAPS, (aux, "")),
        "aux_order": sub(MAPS, (aux, "--master-aux 1.0 --aux-target order")),
        "aux_sched": sub(MAPS, (aux, "--master-aux 1.0 --aux-target sched")),
    }, "arms", **vs_c7)
    write("RV10", "SC10RW", range(530, 540), {
        "command": MAPS + " --z-discrete 2",
        "copa_k4": sub(MAPS, (aux, "")) + " --z-period 4",
        "peers_attn": sub(QMIX, ("--lr 0.0005", "--lr 0.001"), ("--target-update-episodes 100", "--target-update-episodes 50"),
                          ("--q-batch 256", "--updates-per-episode 4")) + " --sense-radius inf --worker-arch attn",
    }, "arms", **vs_c7)


SS = os.path.join(R, "docs/reports/2026-12-04/ss")
C8_SEEDS = json.load(open(os.path.join(SS, "C8.json")))["seeds"]
C9_SEEDS = json.load(open(os.path.join(SS, "C9.json")))["seeds"]
if __name__ == "__main__":
    main()
