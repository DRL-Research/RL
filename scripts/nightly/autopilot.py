"""
Unattended overnight autopilot (night of 2026-11-27 → 2026-11-28).

Runs phases in priority order until --deadline, makes every decision from the
pre-registered rules below, and writes a morning report. Nothing here needs a
human or an LLM in the loop; every choice is logged to decisions.json.

PRE-REGISTERED DECISION RULES (written before any phase-B result existed)
  R-B  From the WP0 sweep (2 seeds × 16 configs, eval_all), keep the TOP_B configs by
       mean seed success rate (tie-break: higher min-over-seeds SR).
  R-C  From phase B (8 seeds each, budgets 1800 and 3600), the canonical budget is 1800
       unless the best 3600 arm beats the best 1800 arm by > 0.05 mean SR. The canonical
       hyper-parameters are the best arm at the canonical budget.
  R-M  From phase C (objective × worker-reward grid at canonical hyper-parameters,
       8 seeds), MAPS* = the arm with the highest mean SR; ties within 0.01 are broken
       by the order return_min, step_min, mean, softmin, cvar and then team, own.
  R-G  No gate stops the night: if MAPS* mean SR < 0.5 the remaining phases still run,
       and the report flags the result as "below reproduction threshold".
Phases (priority order): B stability → C objective → G robustness (eval-only, also
WP-S0 shipped-checkpoint re-eval) → D generalisation → E controls + d-sweep → H filler.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
PY = sys.executable
RES = os.path.join(_REPO, "results")
AP = os.path.join(RES, "autopilot")
TOP_B = 4
SEEDS8 = list(range(8))
OBJ_ORDER = ["return_min", "step_min", "mean", "softmin", "cvar"]
WR_ORDER = ["team", "own"]
EXPECTED_H = {1800: 0.25, 3600: 0.5, 7200: 1.0}


def log(msg: str) -> None:
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(os.path.join(AP, "autopilot.log"), "a") as f:
        f.write(line + "\n")


class Decisions:
    def __init__(self):
        self.path = os.path.join(AP, "decisions.json")
        self.d = json.load(open(self.path)) if os.path.exists(self.path) else {}

    def set(self, k, v):
        self.d[k] = v
        json.dump(self.d, open(self.path, "w"), indent=2, default=str)
        log(f"DECISION {k} = {json.dumps(v, default=str)}")


def hours_left(deadline: datetime) -> float:
    return (deadline - datetime.now()).total_seconds() / 3600


def run_phase(name: str, jobs: list[dict], deadline: datetime, ncores: int, defaults: dict) -> None:
    left = hours_left(deadline)
    if left < 0.3:
        log(f"phase {name}: skipped, {left:.2f} h left")
        return
    q = {"protocol_version": "v1", "defaults": defaults, "jobs": jobs}
    qpath = os.path.join(AP, f"queue_{name}.yaml")
    yaml.safe_dump(q, open(qpath, "w"), sort_keys=False)
    # scheduler launches while now + expected <= window_end + 1 h → put window_end at deadline − 1 h
    window = max(0.05, left - 1.0)
    n = sum(len(j.get("seeds", [0])) for j in jobs)
    log(f"phase {name}: {n} jobs, window {window:.2f} h")
    rc = subprocess.call([PY, os.path.join(_REPO, "scripts/nightly/scheduler.py"), "--queue", qpath,
                          "--ncores", str(ncores), "--window-hours", f"{window:.3f}"],
                         stdout=open(os.path.join(AP, f"scheduler_{name}.log"), "a"), stderr=subprocess.STDOUT)
    log(f"phase {name}: scheduler rc={rc}")


def seed_sr(run_glob: str, eval_name: str) -> pd.DataFrame:
    rows = []
    for p in glob.glob(os.path.join(run_glob, "seed_*", eval_name, "eval.csv")):
        run = os.path.dirname(os.path.dirname(p))
        e = pd.read_csv(p).iloc[0]
        rows.append({"arm": os.path.basename(os.path.dirname(run)), "seed": os.path.basename(run),
                     "sr": float(e.success_rate)})
    return pd.DataFrame(rows)


def arm_table(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return df.groupby("arm").sr.agg(mean="mean", min="min", n="count", std="std").reset_index()


# ── phase builders ────────────────────────────────────────────────────────────

def sweep_args(name: str) -> str:
    # lr3e-3_ent0.05_g0.90_return_min → CLI args (matches results/WP0_reproduce/jobs.txt)
    lr, ent, g, mr = name.split("_", 3)
    return f"--agent-lr {lr[2:]} --ent-coef {ent[3:]} --gamma {g[1:]} --gae-lambda 0.95 --master-reward {mr}"


def phase_B(sweep_dir: str, dec: Decisions) -> list[dict]:
    t = arm_table(seed_sr(os.path.join(sweep_dir, "*"), "eval_all"))
    t = t.sort_values(["mean", "min"], ascending=False)
    t.to_csv(os.path.join(AP, "B_input_sweep_ranking.csv"), index=False)
    top = t.head(TOP_B).arm.tolist()
    dec.set("R-B_top_configs", {"configs": top, "table": t.round(3).to_dict("records")})
    jobs = []
    for i, c in enumerate(top):
        for ep in (1800, 3600):
            jobs.append({"id": f"{c}__ep{ep}", "exp": "B_stability", "priority": 10 + i,
                         "seeds": SEEDS8, "episodes": ep, "expected_hours": EXPECTED_H[ep],
                         "args": sweep_args(c), "eval": "all,id", "eval_arms": "trained,zero,random"})
    return jobs


def decide_C(dec: Decisions) -> dict:
    t = arm_table(seed_sr(os.path.join(RES, "B_stability", "*"), "eval_all_trained"))
    t["budget"] = t.arm.str.extract(r"__ep(\d+)").astype(int)
    t["cfg"] = t.arm.str.replace(r"__ep\d+", "", regex=True)
    t.to_csv(os.path.join(AP, "B_result.csv"), index=False)
    b18 = t[t.budget == 1800].sort_values("mean", ascending=False)
    b36 = t[t.budget == 3600].sort_values("mean", ascending=False)
    if b18.empty and b36.empty:
        choice = {"cfg": dec.d["R-B_top_configs"]["configs"][0], "budget": 1800, "why": "no phase-B results"}
    elif not b36.empty and (b18.empty or b36.iloc[0]["mean"] - b18.iloc[0]["mean"] > 0.05):
        r = b36.iloc[0]
        choice = {"cfg": r.cfg, "budget": 3600, "mean_sr": r["mean"], "n": int(r.n),
                  "why": "3600 beats 1800 by > 0.05"}
    else:
        r = b18.iloc[0]
        choice = {"cfg": r.cfg, "budget": 1800, "mean_sr": r["mean"], "n": int(r.n),
                  "why": "1800 within 0.05 of best 3600"}
    choice["table"] = t.round(3).to_dict("records")
    dec.set("R-C_canonical", choice)
    return choice


def base_hparams(cfg: str) -> str:
    lr, ent, g, _ = cfg.split("_", 3)
    return f"--agent-lr {lr[2:]} --ent-coef {ent[3:]} --gamma {g[1:]} --gae-lambda 0.95"


def phase_C(canon: dict) -> list[dict]:
    hp, ep = base_hparams(canon["cfg"]), int(canon["budget"])
    jobs = []
    for i, mr in enumerate(OBJ_ORDER):
        for j, wr in enumerate(WR_ORDER):
            jobs.append({"id": f"{mr}__{wr}", "exp": "C_objective", "priority": 20 + i + 5 * j,
                         "seeds": SEEDS8, "episodes": ep, "expected_hours": EXPECTED_H[ep],
                         "args": f"{hp} --master-reward {mr} --worker-reward {wr}",
                         "eval": "all,id", "eval_arms": "trained,zero,random"})
    return jobs


def decide_M(canon: dict, dec: Decisions) -> dict:
    t = arm_table(seed_sr(os.path.join(RES, "C_objective", "*"), "eval_all_trained"))
    t.to_csv(os.path.join(AP, "C_result.csv"), index=False)
    if t.empty:
        mr = canon["cfg"].split("_", 3)[3]
        m = {"arm": f"{mr}__team", "why": "no phase-C results; fall back to canonical objective"}
    else:
        best = t["mean"].max()
        cands = t[t["mean"] >= best - 0.01].copy()
        cands["rank"] = cands.arm.map(lambda a: OBJ_ORDER.index(a.split("__")[0]) * 2
                                      + WR_ORDER.index(a.split("__")[1]))
        r = cands.sort_values("rank").iloc[0]
        m = {"arm": r.arm, "mean_sr": float(r["mean"]), "n": int(r.n)}
    mr, wr = m["arm"].split("__")
    m["args"] = f"{base_hparams(canon['cfg'])} --master-reward {mr} --worker-reward {wr}"
    m["budget"] = int(canon["budget"])
    m["below_reproduction_threshold"] = bool(m.get("mean_sr", 0) < 0.5)
    m["table"] = t.round(3).to_dict("records") if not t.empty else []
    dec.set("R-M_maps_star", m)
    return m


def phase_D(ms: dict) -> list[dict]:
    ep, jobs = ms["budget"], []
    for k in range(6):
        jobs.append({"id": f"lobo_f{k}", "exp": "D_generalisation", "priority": 40 + k, "seeds": SEEDS8,
                     "episodes": ep, "expected_hours": EXPECTED_H[ep], "args": ms["args"],
                     "train_split": f"lobo_f{k}", "eval": f"lobo_f{k},all", "eval_arms": "trained"})
    for k in range(4):
        jobs.append({"id": f"loto_f{k}", "exp": "D_generalisation", "priority": 50 + k, "seeds": SEEDS8,
                     "episodes": ep, "expected_hours": EXPECTED_H[ep], "args": ms["args"],
                     "train_split": f"loto_f{k}", "eval": f"loto_f{k},all", "eval_arms": "trained"})
    for r in range(4):
        jobs.append({"id": f"loro_r{r}", "exp": "D_generalisation", "priority": 60 + r, "seeds": SEEDS8[:5],
                     "episodes": ep, "expected_hours": EXPECTED_H[ep], "args": ms["args"],
                     "train_split": f"loro_r{r}", "eval": f"loro_r{r},all", "eval_arms": "trained"})
    return jobs


def phase_E(ms: dict) -> list[dict]:
    ep, a, jobs = ms["budget"], ms["args"], []
    arms = [("train_zero_z", "--proto-plan zero"), ("train_random_z", "--proto-plan random"),
            ("master_hides_background", "--master-hides-background")]
    for i, (name, extra) in enumerate(arms):
        jobs.append({"id": name, "exp": "E_controls", "priority": 70 + i, "seeds": SEEDS8, "episodes": ep,
                     "expected_hours": EXPECTED_H[ep], "args": f"{a} {extra}", "eval": "all,id",
                     "eval_arms": "trained"})
    for i, d in enumerate((1, 2, 8, 16, 32)):
        jobs.append({"id": f"d{d}", "exp": "E_dsweep", "priority": 75 + i, "seeds": SEEDS8, "episodes": ep,
                     "expected_hours": EXPECTED_H[ep], "args": f"{a} --embedding-size {d}", "eval": "all",
                     "eval_arms": "trained,zero"})
    return jobs


def phase_H(ms: dict) -> list[dict]:
    ep, a = ms["budget"], ms["args"]
    long_ep = 3600 if ep == 1800 else 7200
    return [
        {"id": "maps_star_seeds8_9", "exp": "H_filler", "priority": 90, "seeds": [8, 9], "episodes": ep,
         "expected_hours": EXPECTED_H[ep], "args": a, "eval": "all,id", "eval_arms": "trained,zero,random"},
        {"id": f"maps_star_ep{long_ep}", "exp": "H_filler", "priority": 91, "seeds": SEEDS8, "episodes": long_ep,
         "expected_hours": EXPECTED_H[long_ep], "args": a, "eval": "all", "eval_arms": "trained"},
        {"id": "maps_star_update1", "exp": "H_filler", "priority": 92, "seeds": SEEDS8, "episodes": ep,
         "expected_hours": EXPECTED_H[ep], "args": f"{a} --episodes-per-update 1", "eval": "all",
         "eval_arms": "trained"},
        {"id": "maps_star_update5", "exp": "H_filler", "priority": 93, "seeds": SEEDS8, "episodes": ep,
         "expected_hours": EXPECTED_H[ep], "args": f"{a} --episodes-per-update 5", "eval": "all",
         "eval_arms": "trained"},
    ]


ROBUST_GRID = ([("pos", {"--obs-noise-pos": v}) for v in (1, 2, 4, 8)]
               + [("vel", {"--obs-noise-vel": v}) for v in (0.5, 1, 2)]
               + [("lat", {"--z-latency": v}) for v in (1, 2, 3, 5)]
               + [("loss", {"--z-loss-p": v}) for v in (0.1, 0.3, 0.5, 0.7, 0.9)])


def phase_G(ms: dict, deadline: datetime, ncores: int) -> None:
    runs = sorted(glob.glob(os.path.join(RES, "C_objective", ms["arm"], "seed_*")))
    runs = [r for r in runs if os.path.exists(os.path.join(r, "JOB_DONE"))]
    tasks = []
    for r in runs:
        for kind, kv in ROBUST_GRID:
            tag = f"rob_{kind}_" + "_".join(str(v) for v in kv.values())
            cmd = [PY, os.path.join(_REPO, "scripts/eval_job.py"), "--run", r,
                   "--manifest", os.path.join(_REPO, "eval_manifests/S/eval_all.csv"),
                   "--out", os.path.join(r, tag)]
            for k, v in kv.items():
                cmd += [k, str(v)]
            tasks.append(cmd)
    # WP-S0: shipped scalability-suite checkpoints, now with Workers actually loaded.
    tasks.append([PY, os.path.join(_REPO, "scripts/evaluation/run_full_evaluation.py"), "--no-scenarios",
                  "--agent", os.path.join(_REPO, "models/agent/agent.pth"),
                  "--master", os.path.join(_REPO, "models/master/master.pth"),
                  "--output-root", os.path.join(RES, "S0_shipped_checkpoints")])
    log(f"phase G: {len(tasks)} eval tasks on {len(runs)} MAPS* runs")

    def go(cmd):
        if hours_left(deadline) < 0.2:
            return "skipped"
        try:
            return subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=_REPO,
                                   env=dict(os.environ, OMP_NUM_THREADS="1"), timeout=5400)
        except subprocess.TimeoutExpired:
            return "timeout"

    with ThreadPoolExecutor(ncores) as ex:
        rcs = list(ex.map(go, tasks))
    log(f"phase G: done, rc counts {pd.Series([str(x) for x in rcs]).value_counts().to_dict()}")


# ── report ───────────────────────────────────────────────────────────────────

def ci_str(x) -> str:
    x = np.asarray(x, float)
    if len(x) < 2:
        return f"{x.mean():.3f}" if len(x) else "–"
    rng = np.random.default_rng(0)
    lo, hi = np.percentile(rng.choice(x, (10_000, len(x))).mean(1), [2.5, 97.5])
    return f"{x.mean():.3f} [{lo:.3f}, {hi:.3f}]"


def table_md(exp: str, eval_name: str) -> str:
    df = seed_sr(os.path.join(RES, exp, "*"), eval_name)
    if df.empty:
        return f"_no `{eval_name}` results in {exp}_\n"
    lines = [f"| arm | n | SR mean [95% CI over seeds] |", "|---|---:|---|"]
    for arm, g in df.groupby("arm"):
        lines.append(f"| {arm} | {len(g)} | {ci_str(g.sr)} |")
    return "\n".join(lines) + "\n"


def generalisation_md(ms: dict) -> str:
    """Gap = SR on held-out configs (trained without them) − SR on the same configs for MAPS* trained on all."""
    ref_files = glob.glob(os.path.join(RES, "C_objective", ms["arm"], "seed_*", "eval_all_trained", "episodes.csv"))
    if not ref_files:
        return "_no in-distribution reference_\n"
    ref = pd.concat([pd.read_csv(f) for f in ref_files])
    lines = ["| split | n seeds | held-out SR | same configs, trained on all | gap |", "|---|---:|---|---|---:|"]
    for split_dir in sorted(glob.glob(os.path.join(RES, "D_generalisation", "*"))):
        split = os.path.basename(split_dir)
        files = glob.glob(os.path.join(split_dir, "seed_*", f"eval_{split}_trained", "episodes.csv"))
        if not files:
            continue
        held = [pd.read_csv(f) for f in files]
        ids = set(held[0].scenario_id)
        h = [d.success.mean() for d in held]
        r = ref[ref.scenario_id.isin(ids)].groupby("train_seed").success.mean().to_numpy()
        lines.append(f"| {split} | {len(h)} | {ci_str(h)} | {ci_str(r)} | {np.mean(h) - np.mean(r):+.3f} |")
    return "\n".join(lines) + "\n"


def robustness_md(ms: dict) -> str:
    rows = []
    for p in glob.glob(os.path.join(RES, "C_objective", ms["arm"], "seed_*", "rob_*", "eval.csv")):
        e = pd.read_csv(p).iloc[0]
        rows.append({"cond": os.path.basename(os.path.dirname(p)), "sr": e.success_rate,
                     "col": e.collision_rate})
    base = seed_sr(os.path.join(RES, "C_objective", ms["arm"]), "eval_all_trained")
    if not rows:
        return "_no robustness results_\n"
    df = pd.DataFrame(rows)
    lines = ["| condition | n seeds | SR [95% CI] | collision |", "|---|---:|---|---:|",
             f"| clean | {len(base)} | {ci_str(base.sr)} | – |"]
    for cond, g in sorted(df.groupby("cond"), key=lambda t: t[0]):
        lines.append(f"| {cond} | {len(g)} | {ci_str(g.sr)} | {g.col.mean():.3f} |")
    return "\n".join(lines) + "\n"


def write_report(dec: Decisions, out_dirs: list[str]) -> None:
    ms = dec.d.get("R-M_maps_star", {})
    md = [f"# Overnight autopilot report — {datetime.now():%Y-%m-%d %H:%M}", "",
          "Unattended run; every decision below follows the pre-registered rules in "
          "`scripts/nightly/autopilot.py` (R-B, R-C, R-M, R-G). Seeds are the unit; CIs are percentile "
          "bootstrap over seeds.", "",
          "## Decisions", "", "```json",
          json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "table"} if isinstance(v, dict) else v
                      for k, v in dec.d.items()}, indent=2, default=str), "```", ""]
    if ms.get("below_reproduction_threshold"):
        md += ["> **MAPS\\* is below the 0.5 reproduction threshold**: later phases ran anyway (R-G) but "
               "their conclusions are about a weak policy.", ""]
    md += ["## B — stability (top sweep configs × 8 seeds × {1800, 3600})", "",
           "eval_all, trained z:", "", table_md("B_stability", "eval_all_trained"),
           "eval_all, zero z (eval-time channel intervention):", "", table_md("B_stability", "eval_all_zero"),
           "eval_all, random z:", "", table_md("B_stability", "eval_all_random"),
           "## C — objective × worker reward (canonical hyper-parameters, 8 seeds)", "",
           table_md("C_objective", "eval_all_trained"), "zero z:", "", table_md("C_objective", "eval_all_zero"),
           "## G — robustness of MAPS\\* (eval-time)", "", robustness_md(ms) if ms else "",
           "## D — generalisation (held-out configs)", "", generalisation_md(ms) if ms else "",
           "## E — controls", "", table_md("E_controls", "eval_all_trained"),
           "## E — embedding dimension d (MAPS* uses 4)", "", table_md("E_dsweep", "eval_all_trained"),
           "zero z:", "", table_md("E_dsweep", "eval_all_zero"),
           "## H — filler", "", table_md("H_filler", "eval_all_trained"), "",
           "## Shipped checkpoints (WP-S0, Workers now actually loaded)", "",
           "See `results/S0_shipped_checkpoints/SUMMARY.md` in the night worktree.", ""]
    st = [json.load(open(p)) for p in glob.glob(os.path.join(RES, "**", "status.json"), recursive=True)]
    if st:
        c = pd.Series([s.get("status") for s in st]).value_counts().to_dict()
        fails = [s for s in st if str(s.get("status", "")).startswith("failed")]
        md += ["## Job status", "", f"{c}", ""] + [f"- `{s['key']}` rc={s.get('rc')}: {s.get('last_line','')}"
                                                  for s in fails[:30]]
    text = "\n".join(md) + "\n"
    for d in out_dirs:
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, "autopilot_report.md"), "w").write(text)
    log("report written to " + ", ".join(out_dirs))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep-dir", required=True)
    ap.add_argument("--deadline", required=True, help="YYYY-mm-ddTHH:MM — no job may run past this")
    ap.add_argument("--ncores", type=int, default=8)
    ap.add_argument("--report-dirs", default="")
    ap.add_argument("--wait-sweep", type=int, default=32, help="wait until this many sweep evals exist")
    ap.add_argument("--sweep-log", default="", help="xargs log with one OK/FAIL line per finished sweep job")
    ap.add_argument("--dry", action="store_true", help="tiny budgets for testing the pipeline")
    a = ap.parse_args()
    os.makedirs(AP, exist_ok=True)
    deadline = datetime.fromisoformat(a.deadline)
    dec = Decisions()
    report_dirs = [AP] + [d for d in a.report_dirs.split(",") if d]
    defaults = {"retries": 1, "layout": "S"}
    log(f"autopilot start, deadline {deadline}, ncores {a.ncores}, dry={a.dry}")

    def sweep_finished() -> bool:
        if len(glob.glob(os.path.join(a.sweep_dir, "*", "seed_*", "eval_all", "DONE"))) >= a.wait_sweep:
            return True
        if a.sweep_log and os.path.exists(a.sweep_log):
            ends = [l for l in open(a.sweep_log) if l.startswith(("OK ", "FAIL "))]
            return len(ends) >= a.wait_sweep     # every job ended, some may have failed
        return False

    while not sweep_finished():
        if hours_left(deadline) < 1:
            break
        time.sleep(60)
    log(f"sweep evals present: {len(glob.glob(os.path.join(a.sweep_dir, '*', 'seed_*', 'eval_all', 'DONE')))}")

    def shrink(jobs):
        if a.dry:
            for j in jobs:
                j["episodes"], j["seeds"], j["expected_hours"] = 3, j["seeds"][:2], 0.05
        return jobs

    if "R-C_canonical" not in dec.d:
        run_phase("B", shrink(phase_B(a.sweep_dir, dec)), deadline, a.ncores, defaults)
        decide_C(dec)
    canon = dec.d["R-C_canonical"]
    if a.dry:
        canon = {**canon, "budget": 1800}
    write_report(dec, report_dirs)

    if "R-M_maps_star" not in dec.d:
        run_phase("C", shrink(phase_C(canon)), deadline, a.ncores, defaults)
        decide_M(canon, dec)
    ms = dec.d["R-M_maps_star"]
    if a.dry:
        ms = {**ms, "budget": 1800}
    write_report(dec, report_dirs)

    if a.dry:
        global ROBUST_GRID
        ROBUST_GRID = ROBUST_GRID[:2]
    phase_G(ms, deadline, a.ncores)
    write_report(dec, report_dirs)
    for name, builder in (("D", phase_D), ("E", phase_E), ("H", phase_H)):
        run_phase(name, shrink(builder(ms)), deadline, a.ncores, defaults)
        write_report(dec, report_dirs)
    log("autopilot finished")


if __name__ == "__main__":
    main()
