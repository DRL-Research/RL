"""Compare a repeated run with its original (docs/reports/2026-12-24/2026-12-24-preregistration-repro.md).

  python scripts/analysis/2026-12-24-repro-analyse.py --plan docs/reports/2026-12-24/2026-12-24-RP10.json

Success of both runs at every checkpoint, held-out (id) and validation configurations. Writes results/SS/<round>/<round>_look.md.
"""
import argparse
import json
import os

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
ap = argparse.ArgumentParser()
ap.add_argument("--plan", required=True)
p = json.load(open(ap.parse_args().plan))
L, same = [f"# {p['round']}: {p['original']} seed {p['seeds'][0]} trained again from the current code", "",
           "| run | checkpoint | original | repeated | identical? |", "|---|---|---:|---:|---|"], []
for arm in p["arms"]:
    old, new = (json.load(open(os.path.join(R, "results/SS", r, arm, f"seed_{p['seeds'][0]}", "sr.json")))
                for r in (p["original"], p["round"]))
    for c in ("id_s2000", "id_s4000", "id_s8000", "id", "val"):
        same.append(old[c] == new[c])
        L.append(f"| {arm} | {c} | {old[c]:.4f} | {new[c]:.4f} | {'yes' if same[-1] else 'no'} |")
L += ["", f"{sum(same)} of {len(same)} success rates identical."]
open(os.path.join(R, "results/SS", p["round"], f"{p['round']}_look.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
