"""Collect the committed per-seed results behind the paper figures into one JSON file.

Reads git refs only (nothing is retrained or re-evaluated), so it runs from any checkout after
`git fetch origin scenario-search claude/tx-car-transfer-results claude/di-results`:

  python docs/figures/paper/2026-12-22-collect-figure-data.py

Writes data/2026-12-22-figure-data.json: per-seed success rates (sr.json), per-seed 12k collision rate and
travel time (eval.csv), and the committed analysis files (H1, C7c, C7z, C8R, C9R, Z1, TX, D10, D12).
"""
import csv
import io
import json
import os
import subprocess
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = {
    "origin/scenario-search": ["C7", "C7f", "C7c", "C8", "C8f", "C9", "H1"],
    "origin/claude/tx-car-transfer-results": ["TX"],
    "origin/claude/di-results": ["D8", "D10", "D12"],
}
ANALYSES = ("h1.json", "c7c_look3.json", "C7z.json", "C8R.json", "C9R.json", "zprobe_analysis.json",
            "analysis_down.json", "analysis_up.json", "d10_look5.json", "d12_look5.json")


def git(*args):
    return subprocess.run(["git", "-C", HERE, *args], check=True, capture_output=True).stdout


def main():
    top = git("rev-parse", "--show-toplevel").decode().strip()
    data = {"commits": {}, "sr": {}, "final": {}, "analysis": {}}
    for ref, rounds in SOURCES.items():
        data["commits"][ref] = git("rev-parse", ref).decode().strip()
        blob = git("-C", top, "archive", ref, "--", *[f"results/SS/{r}" for r in rounds])
        with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
            for m in tar.getmembers():
                p = m.name.split("/")[2:]
                if not m.isfile():
                    continue
                if p[-1] == "sr.json":                       # <round...>/<arm>/seed_N/sr.json
                    rnd, arm, seed = "/".join(p[:-3]), p[-3], p[-2].split("_")[1]
                    data["sr"].setdefault(rnd, {}).setdefault(arm, {})[seed] = json.load(tar.extractfile(m))
                elif p[-1] == "eval.csv" and p[-2] == "eval_id_trained":
                    rnd, arm, seed = "/".join(p[:-4]), p[-4], p[-3].split("_")[1]
                    row = next(csv.DictReader(io.TextIOWrapper(tar.extractfile(m))))
                    data["final"].setdefault(rnd, {}).setdefault(arm, {})[seed] = {
                        k: float(row[k]) for k in ("success_rate", "collision_rate", "timeout_rate",
                                                   "censored_travel_time")}
                elif p[-1] in ANALYSES:
                    data["analysis"]["/".join(p)] = json.load(tar.extractfile(m))
    out = os.path.join(HERE, "data", "2026-12-22-figure-data.json")
    with open(out, "w") as f:
        json.dump(data, f, indent=1, sort_keys=True)
    print(out, {r: {a: len(s) for a, s in arms.items()} for r, arms in data["sr"].items()})
    print(sorted(data["analysis"]))


if __name__ == "__main__":
    main()
