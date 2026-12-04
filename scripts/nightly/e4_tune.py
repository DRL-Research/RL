"""E4: equal-budget tuning (stage T) on SCH-egof; stage F (final comparison) is a stub for the next night.

  P7_VARIANT=egof python scripts/nightly/e4_tune.py --ncores 7 --deadline 2026-12-04T08:30
  P7_VARIANT=egof python scripts/nightly/e4_tune.py --dry-run          # print configs + job count

Rules: docs/reports/2026-12-04/e4/E4_PREREG.md (written and committed before any job).

  T  8 methods x 8 random configs x 2 seeds (200, 201), 3600 ep, tune_train -> eval_val only.
     results/E4/T/<method>/cfg_<k>/seed_<s>/; configs in results/E4/T/configs.json.
  S  selection: best mean eval_val SR over both seeds (ties -> lower index)
     -> results/E4/T/selection.json + docs/reports/2026-12-04/e4/REPORT_E4_T.md
  F  NOT run tonight: needs C_randproj_vm (code). --stages F only prints the planned job list (dry).
"""
from __future__ import annotations

import argparse
import datetime as dt
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
assert os.environ.get("P7_VARIANT") == "egof", "run with P7_VARIANT=egof (P9/P10 arm definitions)"
import pipeline2 as P2  # noqa: E402
import pipeline5 as P5  # noqa: E402
import pipeline7 as P7  # noqa: E402

ROOT = os.path.join(P7.R, "results", "E4")
OUT = os.path.join(ROOT, "T")
REP = os.path.join(P7.R, "docs", "reports", "2026-12-04", "e4")
P7.OUT = OUT
P2.OUT, P2.LOG = ROOT, os.path.join(ROOT, "pipeline.log")
log = P2.log
L = "SCH"
T_SEEDS = [200, 201]
F_SEEDS = list(range(300, 310))
N_CFG = 8
RNG_SEED = 20261204

_SA = P7.screen_arms()
M2 = _SA["M2_plain"]                                   # carries --own-obs egof --master-canon
BASE = {
    "vdn": _SA["vdn"],
    "vdn_full": _SA["vdn_full"],
    "vdn_priv": _SA["vdn_priv"],
    "tarmac": _SA["tarmac"],
    "commnet": _SA["commnet"],
    "M2_plain": M2,
    "C_zero_z": _SA["C_zero_z"],
    "E3_copa_k4": M2 + " --master-arch attn --per-agent-z --z-period 4",   # = e23_screen.py
}
METHODS = list(BASE)

COMMON = {"--lr": ["0.0003", "0.001", "0.003"],
          "--eps-decay-episodes": ["300", "450", "900"],
          "--hidden": ["64,64", "128,128", "256,256"],
          "--target-update-episodes": ["25", "50", "100"]}
EXTRA = {"maps": {"--master-lr": ["3e-05", "0.0001", "0.0003"], "--z-noise": ["0.0", "0.1", "0.2"]},
         "comm": {"--msg-dim": ["2", "4", "8"], "--comm-rounds": ["1", "2"]}}
EXTRA_STREAM = {"maps": 1, "comm": 2}
SPACE = {"vdn": None, "vdn_full": None, "vdn_priv": None, "tarmac": "comm", "commnet": "comm",
         "M2_plain": "maps", "C_zero_z": None, "E3_copa_k4": "maps"}
DEFAULT = {"--lr": "0.001", "--eps-decay-episodes": "450", "--hidden": "128,128", "--target-update-episodes": "50",
           "--master-lr": "0.0001", "--z-noise": "0.1", "--msg-dim": "4", "--comm-rounds": "1"}


def set_flags(base: str, params: dict) -> str:
    """Replace each flag's value in the base string (or append it)."""
    tok = base.split()
    for f, v in params.items():
        if f in tok:
            tok[tok.index(f) + 1] = v
        else:
            tok += [f, v]
    return " ".join(tok)


def sample_configs():
    """configs[method] = list of N_CFG param dicts; cfg 0 = P10 default (see prereg §1 Sampling)."""
    rng = np.random.default_rng(RNG_SEED)
    grid = list(itertools.product(*COMMON.values()))
    d0 = tuple(DEFAULT[k] for k in COMMON)
    pool = [g for g in grid if g != d0]
    common = [d0] + [pool[i] for i in rng.choice(len(pool), N_CFG - 1, replace=False)]
    extras = {}
    for name, dims in EXTRA.items():
        r = np.random.default_rng([RNG_SEED, EXTRA_STREAM[name]])
        ex = [{k: DEFAULT[k] for k in dims}]
        for _ in range(N_CFG - 1):
            ex.append({k: vals[int(r.integers(len(vals)))] for k, vals in dims.items()})
        extras[name] = ex
    cfgs = {}
    for m in METHODS:
        sp = SPACE[m]
        cfgs[m] = [{**dict(zip(COMMON, common[k])), **(extras[sp][k] if sp else {})} for k in range(N_CFG)]
    return cfgs


def run_dir(m, k, s):
    return os.path.join(OUT, m, f"cfg_{k}", f"seed_{s}")


def flags(m, params):
    return set_flags(BASE[m], params)


def stage_t(a, cfgs):
    os.makedirs(OUT, exist_ok=True)
    rec = {m: [{"params": p, "flags": flags(m, p)} for p in cfgs[m]] for m in METHODS}
    if not a.dry_run:
        json.dump({"rng_seed": RNG_SEED, "seeds": T_SEEDS, "configs": rec}, open(os.path.join(OUT, "configs.json"), "w"),
                  indent=2)
    # config-major: every method's cfg 0 first, so a deadline cut removes the same configs from every method
    jobs = [(run_dir(m, k, s), s, P7.EPISODES, "tune", "val", flags(m, cfgs[m][k]), L)
            for k in range(N_CFG) for m in METHODS for s in T_SEEDS]
    log(f"E4 T start: {len(jobs)} jobs ({len(METHODS)} methods x {N_CFG} configs x {len(T_SEEDS)} seeds)")
    P7.pmap(P7.run_job, jobs, a.dry_run)


def select(cfgs):
    out = {}
    for m in METHODS:
        rows = []
        for k, p in enumerate(cfgs[m]):
            per = {s: P5.sr(os.path.join(run_dir(m, k, s), "eval_val_trained")) for s in T_SEEDS}
            vals = [v for v in per.values() if v is not None]
            rows.append({"cfg": k, "params": p, "flags": flags(m, p), "per_seed": per,
                         "mean": float(np.mean(vals)) if vals else None,
                         "eligible": len(vals) == len(T_SEEDS)})
        el = [r for r in rows if r["eligible"]]
        best = min(el, key=lambda r: (-r["mean"], r["cfg"])) if el else None
        out[m] = {"rows": rows, "selected": best["cfg"] if best else None,
                  "selected_flags": best["flags"] if best else flags(m, cfgs[m][0]),
                  "fallback_default": best is None}
    return out


def stage_s(a, cfgs):
    if a.dry_run:
        return
    sel = select(cfgs)
    json.dump(sel, open(os.path.join(OUT, "selection.json"), "w"), indent=2)
    os.makedirs(REP, exist_ok=True)
    L_ = ["# E4 stage T: equal-budget tuning on SCH-egof (auto-report)", "",
          "Rules: `E4_PREREG.md`. SCH was selected post hoc (after P9 failed G3); every E4 result carries that label. "
          f"8 configs × seeds {T_SEEDS}, 3600 ep, tune_train → eval_val (selection split only). "
          "Score = mean eval_val SR over both seeds; best eligible config selected, ties → lower index. "
          "Selection data only: no inferential claim.", "",
          "| method | selected cfg | val SR | flags |", "|---|---:|---:|---|"]
    for m in METHODS:
        s = sel[m]
        if s["selected"] is None:
            L_.append(f"| {m} | none (fallback cfg 0) | – | `{s['selected_flags']}` |")
        else:
            r = s["rows"][s["selected"]]
            L_.append(f"| {m} | {s['selected']} | {r['mean']:.3f} | `{s['selected_flags']}` |")
    L_ += [""]
    pk = list(COMMON) + [k for d in EXTRA.values() for k in d]
    for m in METHODS:
        s = sel[m]
        L_ += [f"## {m}", "", "| cfg | " + " | ".join(k.lstrip("-") for k in pk) + " | " +
               " | ".join(f"SR s{x}" for x in T_SEEDS) + " | mean | selected |",
               "|---:|" + "---|" * len(pk) + "---:|" * len(T_SEEDS) + "---:|---|"]
        for r in s["rows"]:
            ps = " | ".join(r["params"].get(k, "–") for k in pk)
            sv = " | ".join("–" if r["per_seed"][x] is None else f"{r['per_seed'][x]:.3f}" for x in T_SEEDS)
            mean = "–" if r["mean"] is None else f"{r['mean']:.3f}" + ("" if r["eligible"] else " (inelig.)")
            L_.append(f"| {r['cfg']} | {ps} | {sv} | {mean} | {'**yes**' if r['cfg'] == s['selected'] else ''} |")
        L_.append("")
    if os.path.exists(P2.LOG):
        bad = [x.strip() for x in open(P2.LOG) if ("FAIL" in x or "skip (deadline)" in x)]
        L_ += ["## Failures / deadline skips", ""] + ([f"- `{b}`" for b in bad] or ["none"]) + [""]
    open(os.path.join(REP, "REPORT_E4_T.md"), "w").write("\n".join(L_) + "\n")
    log("E4 S done")


def stage_f(a, cfgs):
    """Stage F (prereg §2) is for the NEXT night and needs C_randproj_vm (not implemented). Plan only."""
    if not a.dry_run:
        log("E4 F refused: stage F is not run tonight (C_randproj_vm not implemented); use --dry-run to list it")
        return
    p = os.path.join(OUT, "selection.json")
    sel = json.load(open(p)) if os.path.exists(p) else {}
    arms = {m: (sel.get(m, {}).get("selected_flags") or flags(m, cfgs[m][0])) for m in METHODS}
    arms["C_randproj_vm"] = "<M2_plain selected flags> --z-control randproj_vm  (NOT IMPLEMENTED)"
    jobs = [(os.path.join(ROOT, "F", arm, f"seed_{s}"), s, P7.EPISODES, "id", "id,all", fl, L)
            for s in F_SEEDS for arm, fl in arms.items()]
    print(f"stage F plan (not run): {len(jobs)} jobs; arms:")
    for arm, fl in arms.items():
        print(f"  {arm}: {fl}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ncores", type=int, default=7)
    p.add_argument("--deadline", default="")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--stages", default="T,S", help="T,S tonight; F is a dry-run-only stub")
    a = p.parse_args()
    P7.NCORES = a.ncores
    P7.DEADLINE = dt.datetime.fromisoformat(a.deadline) if a.deadline else None
    os.makedirs(ROOT, exist_ok=True)
    cfgs = sample_configs()
    if a.dry_run:
        for m in METHODS:
            print(f"[{m}]")
            for k, c in enumerate(cfgs[m]):
                print(f"  cfg_{k}: {flags(m, c)}")
    log(f"e4 start stages={a.stages} dry={a.dry_run} deadline={a.deadline} ncores={a.ncores}")
    for name, fn in (("T", stage_t), ("S", stage_s), ("F", stage_f)):
        if name in a.stages.split(","):
            try:
                fn(a, cfgs)
            except Exception as e:  # keep the night going
                log(f"stage {name} crashed: {e!r}")
    if not a.dry_run and "S" in a.stages.split(","):
        open(os.path.join(OUT, "STAGE_T_DONE"), "w").write(dt.datetime.now().isoformat() + "\n")
    log("e4 finished")


if __name__ == "__main__":
    sys.exit(main())
