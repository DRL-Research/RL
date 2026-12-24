"""Run plans RP8 / RP10 / RP12 of docs/reports/2026-12-24/2026-12-24-preregistration-repro.md (deterministic)."""
import json
import os

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
for rnd, src, seed in (("RP8", "C9", 120), ("RP10", "C7", 70), ("RP12", "C8", 100)):
    old = json.load(open(os.path.join(R, f"docs/reports/2026-12-04/ss/{src}.json")))
    arms = {a: old["arms"][a] for a in ("q_both", "qmix")}
    p = {"round": rnd, "layout": old["layout"], "episodes": old["episodes"], "train_split": "id", "evals": "id,val",
         "snapshot_at": old["snapshot_at"], "snapshot_evals": ["id"], "arms": arms, "seeds": [seed], "original": src,
         "cpu_pin": "BGU cluster AMD cpu128 only, as the original runs", "shards": [[[a, seed] for a in arms]],
         "analyse": "scripts/analysis/2026-12-24-repro-analyse.py"}
    json.dump(p, open(os.path.join(R, f"docs/reports/2026-12-24/2026-12-24-{rnd}.json"), "w"), indent=1)
    print(rnd, src, old["layout"], seed)
