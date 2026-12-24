"""How often does the paper's seed bootstrap give a false positive, and how much power does it have?

  python scripts/analysis/2026-12-24-bootstrap-simulation.py --part single --out /tmp/v6/out/sim     # one comparison
  python scripts/analysis/2026-12-24-bootstrap-simulation.py --part family --out /tmp/v6/out/sim     # whole rounds
  python scripts/analysis/2026-12-24-bootstrap-simulation.py --part tables --out /tmp/v6/out/sim     # -> .md and .tex

Test under study: ss_confirm.boot (20 000 seed resamples per arm, p = share of resampled differences <= 0), reproduced
exactly: the same resampling indices (rng seed 0) are used, applied to many simulated datasets at once by matrix product.
Compared with one-sided Welch t and a permutation test on the difference in means (all relabelings when there are at most
20 000, otherwise 9 999 random ones plus the observed one).

Null data: seeds drawn with replacement from real per-seed scores (results/SS/**/sr.json) after centring each arm on its
own mean and rescaling by sqrt(n / (n - 1)), or from normal distributions. "Average" and "final" stay paired within a seed.
Power: the same draws with 3, 5 or 10 points added to MAPS (no ceiling at 100%).
Families replay each round's pre-registered design: comparator seeds, arms, endpoints, looks, alpha per look, Holm over
all tests of the round, a test that passed keeps its p. All nulls are true, so any rejection is a family-wise error.
"""
import argparse
import glob
import json
import math
import os
import sys
import time
from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy import stats

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
sys.path.insert(0, os.path.join(R, "scripts", "nightly"))
SS = os.path.join(R, "results", "SS")
CPS = ("id_s2000", "id_s4000", "id_s8000", "id")
B, NPERM, CHUNK = 20000, 9999, 500
METHODS = ("boot", "welch", "perm")


# ---------- data ----------
def scores(rnd, arm, keys=("avg", "final"), split="id"):
    """(seeds, keys): per-seed success; avg = mean over the four checkpoints of `split`, final = the 12k model."""
    rows = []
    for f in sorted(glob.glob(os.path.join(SS, rnd, arm, "seed_*", "sr.json"))):
        d = json.load(open(f))
        d = {**d, "final": d.get(split), "avg": np.mean([d.get(c.replace("id", split, 1), np.nan) for c in CPS])}
        rows.append([d.get(k) for k in keys])
    x = np.array(rows, float)
    if not len(x) or np.isnan(x).any():
        raise SystemExit(f"{rnd}/{arm}: missing scores for {keys}")
    return x


def resid(groups, keys=("avg", "final")):
    """Centred, variance-corrected residuals pooled over (round, arm[, split]) groups."""
    out = []
    for g in groups:
        x = scores(g[0], g[1], keys, *g[2:])
        out.append((x - x.mean(0)) * math.sqrt(len(x) / (len(x) - 1)))
    return np.vstack(out)


# ---------- tests, vectorised over datasets (rows) ----------
@lru_cache(None)
def boot_w(na, nb, folds):
    """Resampling weights of ss_confirm.boot (folds = 1) or strat_boot of the template round (folds = 3)."""
    rng = np.random.default_rng(0)

    def w(n):
        k = n // folds
        blocks = []
        for _ in range(folds):
            idx = rng.integers(0, k, (B, k))
            m = np.zeros((B, k), np.float32)
            np.add.at(m, (np.arange(B)[:, None], idx), 1)
            blocks.append(m / n)
        return np.hstack(blocks)
    return np.hstack([w(na), -w(nb)]).T


@lru_cache(None)
def perm_w(na, nb, folds):
    n = na + nb
    if folds == 1 and math.comb(n, na) <= 20000:
        lab = np.zeros((math.comb(n, na), n), bool)
        for i, c in enumerate(combinations(range(n), na)):   # the first one is the observed labelling
            lab[i, list(c)] = True
    else:
        rng, ka, kb = np.random.default_rng(1), na // folds, nb // folds
        lab = np.zeros((NPERM + 1, n), bool)
        lab[0, :na] = True
        for f in range(folds):
            cols = np.r_[np.arange(f * ka, (f + 1) * ka), na + np.arange(f * kb, (f + 1) * kb)]
            r = np.argsort(rng.random((NPERM, ka + kb)), 1) < ka
            lab[1:, cols] = r
    return np.where(lab, np.float32(1 / na), np.float32(-1 / nb)).T.astype(np.float32)


def pvalues(a, b, shifts=(0.0,), folds=1, methods=METHODS):
    """a, b: (datasets, seeds). Returns {method: (datasets, shifts)} one-sided p for mean(a) + shift > mean(b)."""
    S, na, nb = len(a), a.shape[1], b.shape[1]
    out = {m: np.empty((S, len(shifts))) for m in methods}
    if "welch" in methods:
        k = folds
        va = a.reshape(S, k, na // k).var(2, ddof=1).mean(1) / na
        vb = b.reshape(S, k, nb // k).var(2, ddof=1).mean(1) / nb
        df = (va + vb) ** 2 / np.maximum(va ** 2 / (na - k) + vb ** 2 / (nb - k), 1e-300)
        d = a.mean(1) - b.mean(1)
        se = np.maximum(np.sqrt(va + vb), 1e-12)
        for j, s in enumerate(shifts):
            out["welch"][:, j] = stats.t.sf((d + s) / se, np.maximum(df, 1))
    X = np.hstack([a, b]).astype(np.float32)
    for i in range(0, S, CHUNK):
        x = X[i:i + CHUNK]
        if "boot" in methods:
            d = x @ boot_w(na, nb, folds)
            for j, s in enumerate(shifts):
                out["boot"][i:i + CHUNK, j] = (d <= -s).mean(1)
        if "perm" in methods:
            W = perm_w(na, nb, folds)
            d = x @ W
            c = W[:na].sum(0)
            for j, s in enumerate(shifts):
                t = d + np.float32(s) * c
                out["perm"][i:i + CHUNK, j] = (t >= t[:, :1] - 1e-6).mean(1)
    return out


# ---------- part 1: one comparison ----------
PAIRS = [(10, 3), (20, 3), (30, 3), (5, 5), (10, 5), (10, 10), (10, 15), (20, 10), (20, 20), (30, 10), (30, 20), (30, 30)]
QM = [("C7", "qmix"), ("C8", "qmix"), ("C9", "qmix"), ("BL8", "qmix")]
MP = [("C7", "q_both"), ("C8", "q_both"), ("C9", "q_both")]
SHIFTS = (0.0, 0.03, 0.05, 0.10)


def populations():
    hm = [(f"HT{k}", "q_both", f"loto_f{k}") for k in range(3)]
    hq = [(f"HT{k}", "qmix", f"loto_f{k}") for k in range(3)]
    lo = [(r, a) for r in ("C7f", "C8f", "C9") for a in ("vdn", "mappo", "ippo")]
    m, q, w = resid(MP), resid(QM), resid(lo)
    return {"Normal, equal spread": (0.04, 0.04), "Normal, unequal spread": (0.03, 0.08),
            "Real, average (MAPS, QMIX)": (m[:, 0], q[:, 0]), "Real, final (MAPS, QMIX)": (m[:, 1], q[:, 1]),
            "Real, average (MAPS, VDN/MAPPO/IPPO)": (m[:, 0], w[:, 0]),
            "Real, final, template round (one collapsed seed)": (resid(hm)[:, 1], resid(hq)[:, 1])}


def draw(rng, pop, S, n):
    return rng.normal(0, pop, (S, n)) if np.isscalar(pop) else rng.choice(pop, (S, n))


def single(S):
    rows = []
    for name, (pa, pb) in populations().items():
        desc = [p if np.isscalar(p) else float(p.std()) for p in (pa, pb)]
        sk = [0.0 if np.isscalar(p) else float(stats.skew(p)) for p in (pa, pb)]
        for na, nb in PAIRS:
            rng = np.random.default_rng([na, nb, len(rows)])
            p = pvalues(draw(rng, pa, S, na), draw(rng, pb, S, nb), SHIFTS)
            for m in METHODS:
                r = {"population": name, "sd": desc, "skew": sk, "n": [na, nb], "method": m, "datasets": S}
                for al in (0.025, 0.005):
                    r[f"rate_{al}"] = [float((p[m][:, j] < al).mean()) for j in range(len(SHIFTS))]
                rows.append(r)
    return {"shifts": SHIFTS, "rows": rows}


# ---------- part 2: families ----------
def families():
    """name -> (arms {name: (residuals (rows, endpoints), [n at each look])}, tests [(a, b, endpoint)], alphas, folds)."""
    E = ("avg", "final")
    small = [(r, a) for r, arms in (("C7f", ("vdn", "mappo", "ippo", "central_ppo")),
                                    ("C8f", ("commnet", "tarmac", "vdn", "mappo", "ippo", "central_ppo")),
                                    ("C9", ("qmix", "commnet", "tarmac", "vdn", "mappo", "ippo", "central_ppo"))) for a in arms]
    z = np.vstack([resid([g])[:, :1] / resid([g])[:, :1].std() for g in small])   # shape of the five-seed arms, unit SD

    def fill(rnd, cmp_, n, looks, al):
        arms = {"m": (resid([(cmp_, "q_both")])[:, :1], [n] * len(looks))}
        names = [a for r, a in small if r == rnd]
        for a in names:
            arms[a] = (z * scores(rnd, a, ("avg",)).std(ddof=1), looks)
        return arms, [("m", a, 0) for a in names], al, 1
    L5, A5 = [3, 5, 7, 9, 10], [.005] * 4 + [.025]
    ctrl = resid([("CZ8", "qb_zero"), ("CZ10", "qb_zero"), ("CZ12", "qb_zero")])
    var = resid([(r, a) for r, aa in (("SZ10", ("shared8", "shared8_id", "shared80_id")),
                                      ("AB10", ("aux_none", "aux_order", "aux_sched"))) for a in aa])
    N = ("noise2", "noise5", "jit60")
    mx = {a: resid([("MX", a)], k) for a, k in (("maps_small", ("id",)), ("qmix_small", ("id",)),
                                                ("maps_all", ("t8", "t10", "id")), ("qmix_all", ("t8", "t10", "id")))}
    ht = {a: resid([(f"HT{k}", a, f"loto_f{k}") for k in range(3)]) for a in ("q_both", "qmix", "qb_zero")}
    M = {r: resid([(r, "q_both")]) for r in ("C7", "C8", "C9")}
    Q = {r: resid([(r, "qmix")]) for r in ("C7", "C8")}
    cz = [("m", "z", 0), ("m", "z", 1)]
    v3 = {f"v{i}": (var, [10]) for i in range(3)}
    return {
        "8 cars, all baselines (C9)": fill("C9", "C9", 10, L5, A5),
        "10 cars, other baselines (C7f)": fill("C7f", "C7", 30, L5, A5),
        "12 cars, other baselines (C8f)": fill("C8f", "C8", 20, L5, A5),
        "Double intersection, 7 baselines (D10, D12)": fill("C9", "C9", 10, [5, 10], [.005, .025]),
        "10 cars, QMIX (C7)": ({"m": (M["C7"], [10, 20, 30]), "q": (Q["C7"], [10, 20, 30])}, [("m", "q", 0)], [.005, .005, .025], 1),
        "12 cars, QMIX (C8)": ({"m": (M["C8"], [10, 20]), "q": (Q["C8"], [10, 20])}, [("m", "q", 0)], [.005, .025], 1),
        "Zero control, 10 cars (CZ10)": ({"m": (M["C7"], [30, 30]), "z": (ctrl, [10, 20])}, cz, [.005, .025], 1),
        "Zero control, 12 cars (CZ12)": ({"m": (M["C8"], [20, 20]), "z": (ctrl, [10, 20])}, cz, [.005, .025], 1),
        "Zero control, 8 cars (CZ8)": ({"m": (M["C9"], [10]), "z": (ctrl, [10])}, cz, [.025], 1),
        "Design variants (SZ10, AB10)": ({"m": (M["C7"], [30]), **v3}, [("m", v, e) for e in (0, 1) for v in v3], [.025], 1),
        "Reward and intentions (MR10)": ({k: (resid([("MR10", a)]), [10]) for k, a in (("r", "maps_ref"), ("w", "reward_mean"), ("i", "intent"))},
                                         [("r", "w", 0), ("i", "r", 0), ("r", "w", 1), ("i", "r", 1)], [.025], 1),
        "8 cars, new baseline seeds (BL8)": ({"m": (M["C9"], [10]), **{a: (resid([("BL8", a)]), [15]) for a in ("qmix", "commnet")}},
                                             [("m", "qmix", 1), ("m", "commnet", 1)], [.025], 1),
        "Several fleet sizes (MX)": ({k: (v, [10]) for k, v in mx.items()},
                                     [("maps_small", "qmix_small", 0)] + [("maps_all", "qmix_all", e) for e in range(3)], [.025], 1),
        "Unseen templates (HT)": ({k: (v, [15]) for k, v in ht.items()},
                                  [("q_both", o, e) for o in ("qmix", "qb_zero") for e in (0, 1)], [.025], 3),
        "Noise and shifts, 10 cars (C7)": ({a: (resid([("C7", a)], N), [30]) for a in ("q_both", "qmix")}, [("q_both", "qmix", e) for e in range(3)], [.025], 1),
        "Noise and shifts, 12 cars (C8R)": ({a: (resid([("C8", a)], N), [20]) for a in ("q_both", "qmix")}, [("q_both", "qmix", e) for e in range(3)], [.025], 1),
        "Noise and shifts, 8 cars (C9R)": ({"q_both": (resid([("C9", "q_both")], N), [10]), "qmix": (resid([(r, "qmix") for r in ("C7", "C8", "C9")], N), [5])},
                                           [("q_both", "qmix", e) for e in range(3)], [.025], 1)}


def holm_rows(p):
    """ss_confirm.holm on every row."""
    o = np.argsort(p, 1, kind="stable")
    k = p.shape[1]
    s = np.maximum.accumulate(np.minimum(np.take_along_axis(p, o, 1) * (k - np.arange(k)), 1), 1)
    out = np.empty_like(p)
    np.put_along_axis(out, o, s, 1)
    return out


def family(spec, S, rng):
    arms, tests, alphas, folds = spec
    data = {a: r[rng.integers(0, len(r), (S, max(n)))] for a, (r, n) in arms.items()}   # (S, seeds, endpoints)
    kept = {m: np.ones((S, len(tests))) for m in METHODS}
    done = {m: np.zeros((S, len(tests)), bool) for m in METHODS}
    first, by_look = {}, {m: [] for m in METHODS}
    for L, al in enumerate(alphas):
        cur = {m: np.empty((S, len(tests))) for m in METHODS}
        for t, (a, b, e) in enumerate(tests):
            p = pvalues(data[a][:, :arms[a][1][L], e], data[b][:, :arms[b][1][L], e], folds=folds)
            for m in METHODS:
                cur[m][:, t] = p[m][:, 0]
        for m in METHODS:
            kept[m] = np.where(done[m], kept[m], cur[m])
            done[m] |= holm_rows(kept[m]) < al
            by_look[m].append(float(done[m].any(1).mean()))
            if L == 0:
                first[m] = float((cur[m] < al).mean())      # average uncorrected rate of a single test at the first look
    return {m: {"fwer": by_look[m][-1], "by_look": by_look[m], "single_first_look": first[m],
                "single_all_looks": float(done[m].mean())} for m in METHODS}


def tables(out):
    """single.json + family.json -> bootstrap-simulation.{md,tex} one level above `out`."""
    S, F = (json.load(open(os.path.join(out, f"{p}.json"))) for p in ("single", "family"))
    get = {(r["population"], tuple(r["n"]), r["method"]): r for r in S["rows"]}
    pops = list(dict.fromkeys(r["population"] for r in S["rows"]))
    nds = S["rows"][0]["datasets"]
    pc = lambda v: f"{100 * v:.1f}"
    md = [f"# Simulation of the seed bootstrap ({nds} datasets per cell, 20 000 resamples)", "",
          "False-positive rate (%) of one comparison: bootstrap / Welch / permutation", "",
          "| scores | SD MAPS / other (points) | seeds | at 0.025 | at 0.005 |", "|---|---|---|---|---|"]
    for q in pops:
        for n in PAIRS:
            r = [get[q, n, m] for m in METHODS]
            md.append(f"| {q} | {100 * r[0]['sd'][0]:.1f} / {100 * r[0]['sd'][1]:.1f} | {n[0]} vs {n[1]} | "
                      + " | ".join(" / ".join(pc(x[f"rate_{al}"][0]) for x in r) for al in (0.025, 0.005)) + " |")
    md += ["", "Power (%) at 0.025 for a true difference of 3 / 5 / 10 points", "", "| scores | seeds | bootstrap | Welch | permutation |", "|---|---|---|---|---|"]
    md += [f"| {q} | {n[0]} vs {n[1]} | " + " | ".join(" / ".join(f"{100 * v:.0f}" for v in get[q, n, m]["rate_0.025"][1:]) for m in METHODS) + " |"
           for q in pops for n in PAIRS]
    md += ["", "Family-wise error (%) of each round's design, all differences zero (target 2.5)", "",
           "| round | tests | looks | bootstrap | Welch | permutation | one test, uncorrected, first look (bootstrap) | one test, Holm, all looks (bootstrap) |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    md += [f"| {k} | {v['tests']} | {v['looks']} | " + " | ".join(pc(v[m]["fwer"]) for m in METHODS)
           + f" | {pc(v['boot']['single_first_look'])} | {pc(v['boot']['single_all_looks'])} |" for k, v in F.items()]
    ra, rf, rw = pops[2], pops[3], pops[4]
    show = [(30, 30), (20, 20), (30, 20), (30, 10), (20, 10), (10, 10), (10, 15), (10, 5), (10, 3), (20, 3), (30, 3)]
    T = [r"\begin{table}[h]", r"\centering\small",
         r"\caption{Simulated false-positive rate (\%) of a single one-sided test at $p<0.025$ when the true difference is zero (nominal: 2.5), and power (\%) of the seed bootstrap for true differences of 5 and 10 points in final success. Seeds: MAPS vs.\ baseline. Scores are drawn from the centred per-seed scores of our runs: MAPS and QMIX, or MAPS and VDN, MAPPO and IPPO (\emph{wide}, average success). B: seed bootstrap. W: Welch's $t$-test. " + f"{nds // 1000}\\,{nds % 1000:03d} simulated data sets per cell." + "}",
         r"\label{tab:simsingle}", r"\setlength{\tabcolsep}{4pt}", r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{Average} & \multicolumn{2}{c}{Final} & \multicolumn{2}{c}{Wide} & \multicolumn{2}{c}{Power} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(l){8-9}", r"\textbf{Seeds} & B & W & B & W & B & W & 5 & 10 \\", r"\midrule"]
    for n in show:
        c = [pc(get[q, n, m]["rate_0.025"][0]) for q in (ra, rf, rw) for m in ("boot", "welch")]
        c += [f"{100 * v:.0f}" for v in get[rf, n, "boot"]["rate_0.025"][2:]]
        T.append(f"{n[0]} vs. {n[1]} & " + " & ".join(c) + r" \\")
    T += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", "", r"\begin{table}[h]", r"\centering\small",
          r"\caption{Simulated probability (\%) of at least one false positive in a whole round (target: 2.5). Each round is replayed with its own seeds, looks, thresholds and Holm correction, with all true differences set to zero. Three-seed rounds start at three baseline seeds and may add more up to ten.}",
          r"\label{tab:simfamily}", r"\setlength{\tabcolsep}{4pt}", r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
          r"\textbf{Round} & Tests & Looks & Bootstrap & Welch & Permutation \\", r"\midrule"]
    T += [f"{k.rsplit(' (', 1)[0]} & {v['tests']} & {v['looks']} & " + " & ".join(pc(v[m]["fwer"]) for m in METHODS) + r" \\" for k, v in F.items()]
    T += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    up = os.path.dirname(os.path.abspath(out))
    open(os.path.join(up, "bootstrap-simulation.md"), "w").write("\n".join(md) + "\n")
    open(os.path.join(up, "bootstrap-simulation.tex"), "w").write("\n".join(T) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("single", "family", "tables"), required=True)
    ap.add_argument("--S", type=int, default=5000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.part == "tables":
        return tables(a.out)
    from ss_confirm import boot                              # check: identical to the paper's function
    rng = np.random.default_rng(5)
    for na, nb in ((10, 3), (30, 20)):
        x, y = rng.normal(.02, .05, na), rng.normal(0, .05, nb)
        assert abs(boot(x, y)[3] - pvalues(x[None], y[None])["boot"][0, 0]) < 1e-3, "bootstrap differs from ss_confirm.boot"
    t0 = time.time()
    if a.part == "single":
        res = single(a.S)
    else:
        res = {}
        for i, (name, spec) in enumerate(families().items()):
            res[name] = {"tests": len(spec[1]), "looks": len(spec[2]), "alphas": spec[2],
                         "n": {k: v[1] for k, v in spec[0].items()}, "datasets": a.S, **family(spec, a.S, np.random.default_rng(100 + i))}
            print(name, {m: round(res[name][m]["fwer"], 4) for m in METHODS}, round(time.time() - t0), "s", flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, f"{a.part}.json"), "w"), indent=1)
    print(f"{a.part}: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
