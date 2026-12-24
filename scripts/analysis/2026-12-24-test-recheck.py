"""Re-test the paper's comparisons with Welch's t-test and a permutation test next to the seed bootstrap (post hoc).

  python scripts/analysis/2026-12-24-test-recheck.py --out /tmp/v6/out

Same per-seed scores, seeds, Holm families and alpha as each round's own read-out. A round that stopped at an interim look
is judged at that look's alpha. "Final" columns of the main difference table were secondary endpoints of rounds read at
three seeds; they are judged at 0.025 as in H1, with the look alpha noted. D10, D12 and D8 come from git ref
origin/claude/di-results. Nothing here replaces a pre-registered result.
"""
import argparse
import csv
import importlib.util
import io
import json
import os
import subprocess
import tarfile
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("sim", os.path.join(HERE, "2026-12-24-bootstrap-simulation.py"))
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)
ROOT = {"": sim.SS}
E = ("avg", "final")


def get(rnd, arm, seeds, key, split="id"):
    out = []
    for s in seeds:
        run = os.path.join(ROOT.get(rnd, sim.SS), rnd, arm, f"seed_{s}")
        if key == "final" and split == "id" and not os.path.exists(os.path.join(run, "sr.json")):   # rounds before sr.json
            d = {"id": float(next(csv.DictReader(open(os.path.join(run, "eval_id_trained", "eval.csv"))))["success_rate"])}
        else:
            d = json.load(open(os.path.join(run, "sr.json")))
        out.append(np.mean([d[c.replace("id", split, 1)] for c in sim.CPS]) if key == "avg" else d[split if key == "final" else key])
    return np.array(out, float)


def rng(a, n):
    return list(range(a, a + n))


def families():
    """(family, alpha, folds, [(label, MAPS scores, other scores)])"""
    c7, c8, c9 = ("C7", "q_both", rng(70, 30)), ("C8", "q_both", rng(100, 20)), ("C9", "q_both", rng(120, 10))
    fam, small = [], ("vdn", "mappo", "ippo", "central_ppo")
    for e, al in (("avg", .005), ("final", .025)):
        n = "average" if e == "avg" else "final (secondary)"
        fam += [(f"C9, 8 cars, {n}, 3 seeds", al, 1, [(a, get(*c9, e), get("C9", a, rng(120, 3), e)) for a in ("qmix", "commnet", "tarmac") + small]),
                (f"C7f, 10 cars, {n}, 3 seeds", al, 1, [(a, get(*c7, e), get("C7f", a, rng(70, 3), e)) for a in small]),
                (f"C8f, 12 cars, {n}, 3 seeds", al, 1, [(a, get(*c8, e), get("C8f", a, rng(100, 3), e)) for a in ("commnet", "tarmac") + small]),
                (f"C7, 10 cars, {n}, look 30", .025, 1, [("qmix", get(*c7, e), get("C7", "qmix", rng(70, 30), e))]),
                (f"C7, 10 cars, {n}, look 10", .005, 1, [("qmix", get(*c7, e)[:10], get("C7", "qmix", rng(70, 10), e))]),
                (f"C7 CommNet and TarMAC, {n}", .025, 1, [(a, get(*c7, e), get("C7", a, rng(70, 30), e)) for a in ("commnet", "tarmac")]),
                (f"C8, 12 cars, {n}, look 20", .025, 1, [("qmix", get(*c8, e), get("C8", "qmix", rng(100, 20), e))]),
                (f"C8, 12 cars, {n}, look 10", .005, 1, [("qmix", get(*c8, e)[:10], get("C8", "qmix", rng(100, 10), e))])]
    fam += [("C7c, controls, average, 3 seeds", .005, 1, [(a, get(*c7, "avg"), get("C7c", a, rng(70, 3), "avg")) for a in ("qb_zero", "qb_randproj", "qb_shuffled")]),
            ("CZ8, zero control", .025, 1, [(e, get(*c9, e), get("CZ8", "qb_zero", rng(340, 10), e)) for e in E]),
            ("CZ10, zero control, look 10", .005, 1, [(e, get(*c7, e), get("CZ10", "qb_zero", rng(300, 10), e)) for e in E]),
            ("CZ10, zero control, look 20", .025, 1, [(e, get(*c7, e), get("CZ10", "qb_zero", rng(300, 20), e)) for e in E]),
            ("CZ12, zero control, look 10", .005, 1, [(e, get(*c8, e), get("CZ12", "qb_zero", rng(320, 10), e)) for e in E]),
            ("SZ10, one shared proto-plan", .025, 1, [(f"{a} {e}", get(*c7, e), get("SZ10", a, rng(500, 10), e)) for e in E for a in ("shared8", "shared8_id", "shared80_id")]),
            ("AB10, training targets", .025, 1, [(f"{a} {e}", get(*c7, e), get("AB10", a, rng(520, 10), e)) for e in E for a in ("aux_none", "aux_order", "aux_sched")]),
            ("MR10, reward and intentions", .025, 1, [(f"{a} minus {b} {e}", get("MR10", a, rng(540, 10), e), get("MR10", b, rng(540, 10), e))
                                                      for e in E for a, b in (("maps_ref", "reward_mean"), ("intent", "maps_ref"))]),
            ("MX, several fleet sizes", .025, 1, [(f"{m} at {n}", get("MX", f"maps_{m}", rng(510, 10), k), get("MX", f"qmix_{m}", rng(510, 10), k))
                                                  for m, n, k in (("small", 12, "id"), ("all", 8, "t8"), ("all", 10, "t10"), ("all", 12, "id"))]),
            ("BL8, new baseline seeds, final", .025, 1, [(a, get(*c9, "final"), get("BL8", a, rng(610, 15), "final")) for a in ("qmix", "commnet")]),
            ("HT, unseen templates", .025, 3, [(f"{o} {e}", *(np.concatenate([get(f"HT{k}", a, rng(400 + 5 * k, 5), e, f"loto_f{k}") for k in range(3)])
                                                             for a in ("q_both", o))) for o in ("qmix", "qb_zero") for e in E])]
    for name, c, q in (("C7, 10 cars", c7, rng(70, 30)), ("C8R, 12 cars", c8, rng(100, 20)), ("C9R, 8 cars", c9, rng(120, 5))):
        fam.append((f"{name}, noise and shifts", .025, 1, [(k, get(*c, k), get(c[0], "qmix", q, k)) for k in ("noise2", "noise5", "jit60")]))
    for e in E:                                              # descriptive: every committed baseline seed, not only the three read
        fam += [(f"All seeds, 8 cars, {e} (descriptive)", .025, 1, [(a, get(*c9, e), np.concatenate([get("C9", a, rng(120, 5), e)] + (
                    [get("BL8", a, rng(610, 15), e)] if a in ("qmix", "commnet") else []))) for a in ("qmix", "commnet", "tarmac") + small]),
                (f"All seeds, 10 cars, {e} (descriptive)", .025, 1, [(a, get(*c7, e), get("C7f", a, rng(70, 5), e)) for a in small]),
                (f"All seeds, 12 cars, {e} (descriptive)", .025, 1, [(a, get(*c8, e), get("C8f", a, rng(100, 5), e)) for a in ("commnet", "tarmac") + small])]
    fam.append(("BL8, new baseline seeds, average (descriptive)", .025, 1, [(a, get(*c9, "avg"), get("BL8", a, rng(610, 15), "avg")) for a in ("qmix", "commnet")]))
    p = json.load(open(os.path.join(sim.R, "docs/reports/2026-12-04/ss/TX.json")))["families"]["down"]
    fam.append(("TX, fewer cars", .025, 1, [(f"{t['name']} {a}", get(f"TX/{t['models']['q_both'][0]}", "q_both", t["models"]["q_both"][1], f"{t['target']}_id"),
                                             get(f"TX/{r}", a, s, f"{t['target']}_id")) for t in p for a, (r, s) in t["models"].items() if a != "q_both"]))
    for n in (10, 12):
        pl = json.loads(subprocess.check_output(["git", "-C", sim.R, "show", f"origin/claude/di-results:docs/reports/2026-12-04/ss/D{n}.json"]))
        fam.append((f"D{n}, double intersection, average, 5 seeds", .005, 1, [(a, get(f"D{n}", "q_both", pl["comparator"]["seeds"], "avg"),
                                                                         get(f"D{n}", a, pl["seeds"][:5], "avg")) for a in pl["family"]]))
    # earlier rounds (history table), final success
    for lab, r, a, s, al in (("C1 8 cars", "C1", "maps_sched", rng(10, 10), .025), ("C3b 8 cars", "C3b", "maps_sched_q", rng(40, 10), .025),
                             ("C5 8 cars", "C5", "q_both", rng(60, 5), .005), ("C6x 12 cars", "C6x", "q_both", rng(60, 20), .025)):
        fam.append((f"History, {lab}, final (QMIX test only, Holm not redone)", al, 1, [("qmix", get(r, a, s, "final"), get(r, "qmix", s, "final"))]))
    return fam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    out = ap.parse_args().out
    tmp = tempfile.mkdtemp()
    blob = subprocess.check_output(["git", "-C", sim.R, "archive", "origin/claude/di-results", "results/SS/D10", "results/SS/D12"])
    tarfile.open(fileobj=io.BytesIO(blob)).extractall(tmp, filter="data")
    ROOT.update(D10=os.path.join(tmp, "results/SS"), D12=os.path.join(tmp, "results/SS"))
    res = []
    L = ["| family | alpha | comparison | n | difference (points) | bootstrap p (Holm) | Welch p (Holm) | permutation p (Holm) | significant: bootstrap / Welch / permutation |",
         "|---|---:|---|---|---:|---:|---:|---:|---|"]
    for name, al, folds, tests in families():
        P = [sim.pvalues(a[None], b[None], folds=folds) for _, a, b in tests]
        H = {m: sim.holm_rows(np.array([[p[m][0, 0] for p in P]]))[0] for m in sim.METHODS}
        for i, (lab, a, b) in enumerate(tests):
            sig = {m: bool(H[m][i] < al) for m in sim.METHODS}
            res.append({"family": name, "alpha": al, "test": lab, "n": [len(a), len(b)], "diff": float(a.mean() - b.mean()),
                        "p": {m: float(P[i][m][0, 0]) for m in sim.METHODS}, "p_holm": {m: float(H[m][i]) for m in sim.METHODS}, "sig": sig})
            r = res[-1]
            L.append(f"| {name} | {al:g} | {lab} | {len(a)} / {len(b)} | {100 * r['diff']:+.1f} | " + " | ".join(
                f"{r['p'][m]:.4f} ({r['p_holm'][m]:.4f})" for m in sim.METHODS) + " | " + " / ".join("yes" if sig[m] else "no" for m in sim.METHODS) + " |")
    json.dump(res, open(os.path.join(out, "sim", "recheck.json"), "w"), indent=1)
    open(os.path.join(out, "test-recheck.md"), "w").write(f"# {__doc__.splitlines()[0]}\n\n" + "\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
