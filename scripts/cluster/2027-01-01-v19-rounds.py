"""The rounds that answer the professor's comments on v19 (docs/reports/2027-01-01/2027-01-01-preregistration-v19-rounds.md). Gil's Mac only.

  TQ00, TQ05, TQ10, TQ20, TQ40   12 cars, no disturbances, the scheduler wrong in 0 to 40% of the situations: MAPS, copying, central control
  XC10, XCD10                    central control trained by copying the scheduler, realistic conditions
  F14                            14 cars, no disturbances: MAPS, copying, central control, QMIX
  OS10, OSD10                    copying with and without the message when every car also senses the cars within 50 m, realistic conditions

  python scripts/cluster/2027-01-01-v19-rounds.py --plan
  python scripts/cluster/2027-01-01-v19-rounds.py --test ROUND --workers W     every evaluation after training (skips finished ones)
  python scripts/cluster/2027-01-01-v19-rounds.py --missing ROUND
  python scripts/cluster/2027-01-01-v19-rounds.py --read ROUND                 (refuses while anything is missing; TQ = the whole curve)
  python scripts/cluster/2027-01-01-v19-rounds.py --run                        detached: trains all, then tests, reads and pushes each round

Models and tests of earlier rounds: MAPS_IZ (clone with IZ10 and IZD10), MAPS_CR (clone with CR10 and CRD10).
"""
import argparse
import glob
import importlib.util
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
DAY = os.path.join(R, "docs/reports/2027-01-01")
STATE = os.path.join(R, "results/SS/_mac")
spec = importlib.util.spec_from_file_location("realistic_more", os.path.join(R, "scripts/cluster/2026-12-26-realistic-more.py"))
more = importlib.util.module_from_spec(spec)
spec.loader.exec_module(more)
rw = more.rw

RATES = {"TQ00": 0.0, "TQ05": 0.05, "TQ10": 0.1, "TQ20": 0.2, "TQ40": 0.4}
TQ, OLD = range(7100, 7120), range(4800, 4820)      # OLD: round WT12, which has MAPS and copying at 20%
SENSE = " --sense-radius 50"
_iz = lambda r, s: ("imitate_real", (r, "imitate_real", s, "MAPS_IZ"))  # noqa: E731
_cr = lambda r, s: ("central_q_real", (r, "central_q_real", s, "MAPS_CR"))  # noqa: E731
REAL = {
    "XC10": {**more._S, "arms": ("central_copy",), "seeds": range(7120, 7140), "from_": dict([_iz("IZ10", range(7020, 7040)), _cr("CR10", range(6040, 6060))])},
    "XCD10": {**more._D, "arms": ("central_copy",), "seeds": range(7140, 7160), "from_": dict([_iz("IZD10", range(7040, 7060)), _cr("CRD10", range(6100, 6120))])},
    "OS10": {**more._S, "arms": ("sense_message", "sense_only"), "seeds": range(7160, 7180), "from_": dict([_iz("IZ10", range(7020, 7040))])},
    "OSD10": {**more._D, "arms": ("sense_message", "sense_only"), "seeds": range(7180, 7200), "from_": dict([_iz("IZD10", range(7040, 7060))])},
}
TESTS = {"XC10": ("imitate_real", "central_copy"), "XCD10": ("imitate_real", "central_copy"),
         "OS10": ("sense_message", "sense_only"), "OSD10": ("sense_message", "sense_only")}
more.ROUNDS.update(REAL)
more.GAPS.update(REAL)          # evaluates the mix, ideal conditions and new patterns only
ORDER = ["TQ10", "XC10", "XCD10", "TQ20", "TQ00", "F14", "OS10", "OSD10", "TQ40", "TQ05"]


def plans():
    j = lambda day, r: json.load(open(os.path.join(R, f"docs/reports/{day}/{day}-{r}.json")))  # noqa: E731
    main, wt, cmm, iz, izd, cr, crd = j("2026-12-25", "MC12"), j("2026-12-25", "WT12")["arms"], j("2026-12-26", "CMM12")["arms"], *(
        j(d, r)["arms"] for d, r in (("2026-12-30", "IZ10"), ("2026-12-30", "IZD10"), ("2026-12-29", "CR10"), ("2026-12-29", "CRD10")))
    out = {}
    for r, p in RATES.items():
        flaw = f" --aux-corrupt {p:g} --aux-corrupt-mode fixed" if p else ""
        arms = {k: wt[k].replace(" --aux-corrupt 0.2 --aux-corrupt-mode fixed", flaw) for k in ("maps_weak", "copy_weak")}
        arms["central_weak"] = cmm["central_q"].replace("--aux-target both", "--aux-target sched") + flaw
        assert ("corrupt" in arms["maps_weak"]) == bool(p) and "--aux-target sched" in arms["central_weak"]
        out[r] = ("SC12RW", arms if r != "TQ20" else {"central_weak": arms["central_weak"]}, OLD if r == "TQ20" else TQ)
    for r, c in (("XC10", cr), ("XCD10", crd)):
        out[r] = (REAL[r]["layout"], {"central_copy": c["central_q_real"] + " --imitate sched"}, REAL[r]["seeds"])
    for r, c in (("OS10", iz), ("OSD10", izd)):
        out[r] = (REAL[r]["layout"], {"sense_message": c["imitate_real"] + SENSE, "sense_only": c["imitate_zero"] + SENSE}, REAL[r]["seeds"])
    q = main["arms"]
    out["F14"] = ("SC14RW", {"q_both": q["q_both"], "qmix": q["qmix"], "central_q": cmm["central_q"], "imitate": q["q_both"] + " --imitate sched"}, range(7200, 7220))
    for r, (layout, arms, seeds) in out.items():
        seeds = list(seeds)
        jobs = [(a, s) for s in seeds for a in arms]
        p = {**{k: main[k] for k in ("episodes", "train_split", "evals", "snapshot_at", "snapshot_evals")}, "round": r, "layout": layout, "arms": arms,
             "seeds": seeds, "arm_seeds": {a: seeds for a in arms}, "alpha_one_sided": rw.ALPHA, "analyse": "scripts/cluster/2027-01-01-v19-rounds.py",
             "families": [], "sources": {}, "cpu_pin": "Gil's Mac only; never pooled with cluster runs", "shards": [jobs[k:k + 2] for k in range(0, len(jobs), 2)]}
        json.dump(p, open(os.path.join(DAY, f"2027-01-01-{r}.json"), "w"), indent=1)
        print(r, layout, len(jobs), "runs", len(p["shards"]), "shards")


# ── realistic rounds: evaluation, reusing finished evaluations of the earlier rounds ─────────────────────────────

def folder(rnd, m, s, c, d, _f=more.folder):
    src = REAL.get(rnd, {}).get("from_", {}).get(m)
    if src:
        old = os.path.join(os.path.expanduser(os.environ.get(src[3], R)), "results/SS", src[0] + "T", m, f"seed_{s}", f"{c}_{d}")
        if os.path.exists(os.path.join(old, "DONE")):
            return old
    return _f(rnd, m, s, c, d)


more.folder = folder


def test(rnd, workers):
    if rnd in ("TQ", "F14"):
        layout, rates, seeds = ("SC12RW", "0.05,0.1,0.4", TQ) if rnd == "TQ" else ("SC14RW", "0", [0])
        return subprocess.call([sys.executable, os.path.join(R, "scripts/evaluation/2026-12-25-weak-scheduler.py"), "--layout", layout, "--p", rates, "--mode", "fixed",
                                "--draw-list", ",".join(map(str, seeds)), "--workers", str(workers), "--out", os.path.join(R, "results/weak_scheduler_2027")], cwd=R)
    absent = [t[2] for t in more.models(rnd) if t[2] and not os.path.exists(os.path.join(t[2], "model.pt"))
              and any(x[0] == t[0] and x[1] == t[1] for x in more.missing(rnd))]
    if absent:
        sys.exit(f"{len(absent)} models are missing, e.g. {absent[0]}")
    with ThreadPoolExecutor(workers) as ex:
        return max(ex.map(lambda t: more.evaluate(rnd, t), more.missing(rnd)), default=0)


def finish(rnd, res, lines):
    root = os.path.join(R, "results/SS", rnd + "T")
    os.makedirs(root, exist_ok=True)
    json.dump(res, open(os.path.join(root, f"{rnd}T.json"), "w"), indent=1)
    open(os.path.join(root, f"{rnd}T.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def read_real(rnd):
    if more.missing(rnd):
        sys.exit(f"{len(more.missing(rnd))} evaluations are missing; nothing is read")
    c0 = REAL[rnd]
    cond, ms = more.conditions(c0["layout"], c0["new"]), more.models(rnd)
    csv = lambda m, s, c, d: pd.read_csv(os.path.join(folder(rnd, m, s, c, d), "episodes.csv"))  # noqa: E731
    rw.scores = lambda m, c: np.array([np.concatenate([csv(m, s, c, d).success.to_numpy() for d in range(cond[c][3])]) for mm, s, _, cs in ms if mm == m and c in cs], float)
    rw.templates = lambda c: np.tile(pd.factorize(csv("scheduler", 0, c, 0).scenario_id.astype(str).str.split(":").str[1])[0], cond[c][3])
    rng, res, (a, b) = np.random.default_rng(0), {}, TESTS[rnd]
    lines = [f"# {rnd}: realistic conditions, 10 cars, {c0['layout']}", ""]
    for name, c in (("primary", "mix"), ("secondary", "new_patterns_mix")):
        if c in cond:
            r = rw.compare(c, a, b, rng)
            r.update(h_boot=r["p_boot"], h_t=r["p_t"], significant=bool(max(r["p_boot"], r["p_t"]) < rw.ALPHA))
            res[name] = [r]
            lines += [f"## {name} test (one-sided, alpha {rw.ALPHA})", "", *rw.table([r], True), ""]
    used, names = [c for c in ("mix", "ideal", "new_patterns_mix") if c in cond], list(dict.fromkeys(m[0] for m in ms if m[0] != "scheduler"))
    rest = [rw.compare("ideal", a, b, rng)] + [rw.compare(c, m, "scheduler", rng) for c in used for m in names]
    rest += [rw.compare(c, x, y, rng) for c in used for x, y in ((("central_copy", "central_q_real"),) if rnd[0] == "X" else
                                                                 (("sense_message", "imitate_real"), ("sense_only", "imitate_real")))]
    res["described"] = rest
    res["per_seed"] = {c: {m: rw.scores(m, c).mean(1).tolist() for m in ["scheduler", *names]} for c in used}
    finish(rnd, res, lines + ["## Everything else (described, no tests)", "", *rw.table(rest, False)])


# ── rounds scored on the 160 held-out configurations ─────────────────────────────────────────────────────────────

def final(rnd, arm, seeds):
    f = [os.path.join(R, "results/SS", rnd, arm, f"seed_{s}", "sr.json") for s in seeds]
    absent = [x for x in f if not os.path.exists(x)]
    if absent:
        sys.exit(f"{len(absent)} runs are missing, e.g. {absent[0]}; nothing is read")
    return np.array([json.load(open(x))["id"] for x in f])


def contrast(x, y, paired, rng):
    if paired:
        d = x - y
        boot, p_t = d[rng.integers(0, len(d), (100_000, len(d)))].mean(1), stats.ttest_1samp(d, 0, alternative="greater").pvalue
    else:
        boot = x[rng.integers(0, len(x), (100_000, len(x)))].mean(1) - y[rng.integers(0, len(y), (100_000, len(y)))].mean(1)
        p_t = stats.ttest_ind(x, y, equal_var=False, alternative="greater").pvalue
    return dict(a_mean=float(x.mean()), b_mean=float(y.mean()), diff=float(x.mean() - y.mean()), ci=[float(v) for v in np.quantile(boot, [.025, .975])],
                p_boot=float((1 + (boot <= 0).sum()) / 100_001), p_t=float(p_t))


def table(rows, tested):
    head = "| what | first | second | difference [95% CI] |" + (" p Holm bootstrap | p Holm t | significant? |" if tested else "")
    return [head, "|---|---:|---:|---|" + ("---:|---:|---|" if tested else "")] + [
        f"| {r['what']} | {100 * r['a_mean']:.1f} | {100 * r['b_mean']:.1f} | {100 * r['diff']:+.1f} [{100 * r['ci'][0]:+.1f}, {100 * r['ci'][1]:+.1f}] |"
        + (f" {r['h_boot']:.4f} | {r['h_t']:.4f} | {'yes' if r['significant'] else 'no'} |" if tested else "") for r in rows]


def family(rows):
    for r, hb, ht in zip(rows, rw.holm([r["p_boot"] for r in rows]), rw.holm([r["p_t"] for r in rows])):
        r.update(h_boot=hb, h_t=ht, significant=bool(max(hb, ht) < rw.ALPHA))
    return rows


def read_tq():
    rng, arms = np.random.default_rng(0), ("maps_weak", "copy_weak", "central_weak")
    x = {r: {a: final("WT12" if r == "TQ20" and a != "central_weak" else r, a, OLD if r == "TQ20" else TQ) for a in arms} for r in RATES}
    t = json.load(open(os.path.join(R, "results/weak_scheduler_2027/SC12RW/eval_id/summary.json")))
    t20 = json.load(open(os.path.join(R, "results/weak_scheduler/SC12RW/eval_id/summary.json")))
    t = {**t, "clean": t20["clean"], "fixed_h4_p0.2": t20["fixed_h4_p0.2"]}
    for r, p in RATES.items():
        d = t[f"fixed_h4_p{p:g}"]["per_draw"] if p else {}
        x[r]["teacher"] = np.array([d[str(s)] if p else t["clean"]["success"] for s in (OLD if r == "TQ20" else TQ)])
    row = lambda r, a, b: {"what": f"{100 * RATES[r]:g}% wrong: {a} - {b}", **contrast(x[r][a], x[r][b], True, rng)}  # noqa: E731
    primary = family([row("TQ10", "maps_weak", b) for b in ("copy_weak", "central_weak")])
    rest = [row(r, a, b) for r in RATES for a, b in (("maps_weak", "copy_weak"), ("maps_weak", "central_weak"), ("maps_weak", "teacher"),
                                                     ("copy_weak", "teacher"), ("central_weak", "copy_weak"))]
    lines = ["# TQ: how good must the scheduler be? 12 cars, no disturbances, 20 seeds per point, paired by seed (= by table of mistakes)", "",
             "| share of wrong situations | MAPS | copying | central control | scheduler alone |", "|---:|---:|---:|---:|---:|"]
    lines += [f"| {100 * p:g}% | " + " | ".join(f"{100 * x[r][a].mean():.1f} ± {100 * x[r][a].std(ddof=1):.1f}" for a in (*arms, "teacher")) + " |" for r, p in RATES.items()]
    lines += ["", f"## Primary family, 10% (one-sided, alpha {rw.ALPHA}, Holm over 2)", "", *table(primary, True), "", "## Everything else (described, no tests)", "", *table(rest, False)]
    finish("TQ", {"primary": primary, "described": rest, "per_seed": {r: {a: v.tolist() for a, v in d.items()} for r, d in x.items()}}, lines)


def read_f14():
    rng, seeds = np.random.default_rng(0), range(7200, 7220)
    x = {a: final("F14", a, seeds) for a in ("q_both", "imitate", "central_q", "qmix")}
    sched = json.load(open(os.path.join(R, "results/weak_scheduler_2027/SC14RW/eval_id/summary.json")))["clean"]["success"]
    row = lambda a, b: {"what": f"{a} - {b}", **contrast(x[a], x[b], False, rng)}  # noqa: E731
    primary = family([row("q_both", b) for b in ("qmix", "central_q")])
    rest = [row("q_both", "imitate"), row("imitate", "central_q"), row("imitate", "qmix")]
    lines = ["# F14: 14 cars, single intersection, no disturbances, 20 seeds", "", "| method | success |", "|---|---:|"]
    lines += [f"| {a} | {100 * v.mean():.1f} ± {100 * v.std(ddof=1):.1f} |" for a, v in x.items()] + [f"| scheduler | {100 * sched:.1f} |"]
    lines += ["", f"## Primary family (one-sided, alpha {rw.ALPHA}, Holm over 2)", "", *table(primary, True), "", "## Everything else (described, no tests)", "", *table(rest, False)]
    finish("F14", {"primary": primary, "described": rest, "scheduler": sched, "per_seed": {a: v.tolist() for a, v in x.items()}}, lines)


def read(rnd):
    {"TQ": read_tq, "F14": read_f14}.get(rnd, lambda: read_real(rnd))()


# ── the detached run on the Mac ──────────────────────────────────────────────────────────────────────────────────

def specs():
    """Shards of the rounds in ORDER, in the syntax of mac_queue.py."""
    n = {r: len(json.load(open(os.path.join(DAY, f"2027-01-01-{r}.json")))["shards"]) for r in ORDER}
    return [f"docs/reports/2027-01-01/2027-01-01-{r}.json:0-{n[r] - 1}" for r in ORDER]


def trained(rnd):
    rs = list(RATES) if rnd == "TQ" else [rnd]
    jobs = [(r, a, s) for r in rs for a, ss in json.load(open(os.path.join(DAY, f"2027-01-01-{r}.json")))["arm_seeds"].items() for s in ss]
    return all(os.path.exists(os.path.join(R, "results/SS", r, a, f"seed_{s}", "JOB_DONE")) for r, a, s in jobs)


def push(rnd, branch):
    fs = glob.glob(os.path.join(R, "results/SS", rnd + "T", rnd + "T.*")) + glob.glob(os.path.join(R, "results/weak_scheduler_2027/*/*/summary.json"))
    for i in range(12):
        for c in (["add", "-f", *fs], ["commit", "-q", "-m", f"{rnd}: read-out", "--", *fs], ["pull", "-q", "--rebase", "--autostash", "origin", branch]):
            subprocess.run(["git", *c], cwd=R)
        if subprocess.run(["git", "push", "-q", "origin", f"HEAD:{branch}"], cwd=R).returncode == 0:
            return print(rnd, "pushed", flush=True)
        time.sleep(20)
    print(rnd, "PUSH FAILED", flush=True)


def run(workers):
    """Trains everything through mac_queue.py; tests, reads and pushes each round as soon as it is trained."""
    branch = os.environ["BRANCH"]
    env = {**os.environ, "MAPS_PY": sys.executable}
    q = subprocess.Popen([sys.executable, "scripts/nightly/mac_queue.py", "--ncores", "9", *specs()], cwd=R, env=env)
    me, left = os.path.abspath(__file__), ["XC10", "XCD10", "F14", "OS10", "OSD10", "TQ"]
    tries = dict.fromkeys(left, 0)
    while left:
        for r in [r for r in left if trained(r)]:
            print(time.strftime("%d %b %H:%M"), r, "trained, testing", flush=True)
            bad = subprocess.call(["nice", "-n", "5", sys.executable, me, "--test", r, "--workers", str(workers)], cwd=R)
            if not bad and not subprocess.call([sys.executable, me, "--read", r], cwd=R):
                push(r, branch)
                left.remove(r)
            else:
                tries[r] += 1
                print(r, "FAILED, attempt", tries[r], flush=True)
                if tries[r] == 3:
                    left.remove(r)
        if q.poll() is not None and not any(trained(r) for r in left):
            print("queue ended, never trained:", left, flush=True)
            break
        time.sleep(60)
    q.wait()
    print(time.strftime("%d %b %H:%M"), "finished", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for x in ("plan", "run", "detached"):
        ap.add_argument("--" + x, action="store_true")
    for x in ("test", "missing", "read"):
        ap.add_argument("--" + x, choices=("TQ", "F14", *REAL))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.plan:
        plans()
    elif a.test:
        sys.exit(test(a.test, a.workers))
    elif a.missing:
        print(len(more.missing(a.missing)), "of", len(more.evaluations(a.missing)), "missing")
    elif a.read:
        read(a.read)
    elif a.detached:
        run(a.workers)
    elif a.run:
        assert os.environ.get("BRANCH"), "set BRANCH"
        os.makedirs(STATE, exist_ok=True)
        p = subprocess.Popen(["caffeinate", "-dims", sys.executable, os.path.abspath(__file__), "--detached", "--workers", str(a.workers)], cwd=R,
                             stdin=subprocess.DEVNULL, start_new_session=True, stdout=open(os.path.join(STATE, "v19.out"), "a"), stderr=subprocess.STDOUT)
        print("started, pid", p.pid)
