"""Collect per-seed success rates and committed read-outs behind the 2026-12-24 figures into one JSON file.

  python 2026-12-24-collect-figure-data.py [--repo /home/user/RL]

Reads the working tree (C7, C7f, C8, C8f, C9, BL8, CZ8, CZ10, CZ12, D8 q_both seed 140, H1) and, for the double
intersection, the git ref origin/claude/di-results (D8, D10, D12). Read-only on the repo.
"""
import argparse
import glob
import io
import json
import os
import subprocess
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = ["C7", "C7f", "C8", "C8f", "C9", "BL8", "CZ8", "CZ10", "CZ12", "D8"]
REF, REF_ROUNDS = "origin/claude/di-results", ["D8", "D10", "D12"]

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="/home/user/RL")
R = ap.parse_args().repo


def git(*a):
    return subprocess.run(["git", "-C", R, *a], check=True, capture_output=True).stdout


def add(rnd, arm, seed, sr):
    arms = data["sr"].setdefault(rnd, {}).setdefault(arm, {})
    assert arms.get(seed, sr) == sr, f"{rnd}/{arm}/{seed}: two different results"
    arms[seed] = sr


data = {"commits": {"HEAD": git("rev-parse", "HEAD").decode().strip(), REF: git("rev-parse", REF).decode().strip()},
        "sr": {}, "analysis": {}}
blob = git("archive", REF, "--", *[f"results/SS/{r}" for r in REF_ROUNDS])
with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
    for m in tar.getmembers():
        if m.isfile() and m.name.endswith("/sr.json"):
            rnd, arm, seed = m.name.split("/")[2:5]
            add(rnd, arm, seed.split("_")[1], json.load(tar.extractfile(m)))
for rnd in TREE:
    for f in glob.glob(os.path.join(R, "results/SS", rnd, "*", "seed_*", "sr.json")):
        arm, seed = f.split(os.sep)[-3:-1]
        add(rnd, arm, seed.split("_")[1], json.load(open(f)))
for f in ("H1/h1.json", "BL8/BL8_look.json", "CZ8/CZ8_look10.json", "CZ10/CZ10_look20.json", "CZ12/CZ12_look10.json"):
    data["analysis"][f] = json.load(open(os.path.join(R, "results/SS", f)))
out = os.path.join(HERE, "data", "2026-12-24-figure-data.json")
json.dump(data, open(out, "w"), indent=1, sort_keys=True)
for r, arms in sorted(data["sr"].items()):
    print(r, {a: len(s) for a, s in sorted(arms.items())})
