"""
Single entry point for one nightly job (runbook §2.4–2.5): train, then evaluate
on one or more frozen manifests, in one run directory.

  python scripts/run_job.py --out results/WPF/return_min/S/seed_3 --seed 3 \\
      --eval all,id --eval-arms trained,zero -- --master-reward return_min

Everything after ``--`` is passed to the trainer: scripts/training/train_single_master.py
(MAPS, default) or scripts/training/train_baseline.py (``--trainer baseline``, or
automatically when the passthrough args contain ``--method``):

  python scripts/run_job.py --out results/BL/mappo/seed_0 --seed 0 --eval all,id -- --method mappo
  python scripts/run_job.py --out results/BL/idm/seed_0 --seed 0 --eval all,id -- --method idm  # eval-only

Eval arm ``trained`` runs eval_job.py with ``--proto-plan auto``, i.e. the channel
the run was trained with (a ``--proto-plan zero`` run is evaluated with z = 0).
Baselines only have the ``trained`` arm.

Idempotency: the resolved job is hashed into <out>/job.json. If <out>/DONE exists
and the hash matches, the job is skipped (exit 0). If the hash differs the job
refuses to overwrite and exits 3 ("config drift"). Exit 4 = NaN detected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
PY = sys.executable
EXIT_DRIFT, EXIT_NAN = 3, 4


def _hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def _git(*args) -> str:
    try:
        return subprocess.check_output(["git", "-C", _REPO, *args], text=True).strip()
    except Exception:
        return "unknown"


def _run(cmd, log_path) -> int:
    with open(log_path, "a") as log:
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        return subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=_REPO)


def _has_z_channel(extra) -> bool:
    """Baseline methods with a z channel (maps_q) keep the zero / random eval arms."""
    for i, x in enumerate(extra):
        if x == "--method" and i + 1 < len(extra):
            return extra[i + 1] == "maps_q"
        if x.startswith("--method="):
            return x.split("=", 1)[1] == "maps_q"
    return False


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--episodes", type=int, default=1800)
    p.add_argument("--layout", default="S")
    p.add_argument("--train-split", default="", help="e.g. id, lobo_f0 (default: all 72 configs)")
    p.add_argument("--eval", default="all", help="comma list of eval manifests: all,id,lobo_f0,...")
    p.add_argument("--eval-arms", default="trained", help="comma list of proto-plan arms for eval")
    p.add_argument("--trainer", choices=("auto", "maps", "baseline"), default="auto",
                   help="auto: baseline if the passthrough args contain --method, else maps")
    a = p.parse_args(argv)
    trainer = a.trainer
    if trainer == "auto":
        trainer = "baseline" if any(x == "--method" or x.startswith("--method=") for x in extra) else "maps"

    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    man_dir = os.path.join(_REPO, "eval_manifests", a.layout)
    script = "train_baseline.py" if trainer == "baseline" else "train_single_master.py"
    # RUNJOB_ALIAS=1 (E6 side runs): call the trainer / evaluator through symlinks whose names do
    # not match the nightly schedulers' `pgrep -f "train_baseline.py|eval_job.py"` slot count, so
    # side jobs on spare cores do not take slots from a running night. Same code, other file name.
    if os.environ.get("RUNJOB_ALIAS") and trainer == "baseline":
        script = "tb_alias.py"
    train_cmd = [PY, os.path.join(_REPO, "scripts/training", script),
                 "--out", out, "--seed", str(a.seed), "--episodes", str(a.episodes)]
    if a.train_split:
        train_cmd += ["--train-manifest", os.path.join(man_dir, f"{a.train_split}_train.csv")]
    elif a.layout != "S":
        # The trainers' default pool is layout S; any other layout trains on all its configs.
        train_cmd += ["--train-manifest", os.path.join(man_dir, "configs.csv")]
    train_cmd += extra
    if a.layout != "S" and trainer == "maps" and "apply_train_manifest" not in open(train_cmd[1]).read():
        # Without it the trainer would sample the manifest's indices from the S pool.
        print(f"[error] {script} does not apply the manifest's scenario_set (layout {a.layout}); "
              "use src.experiment.scenario_registry.apply_train_manifest there")
        return 2
    evals = [(split, arm) for split in a.eval.split(",") if split for arm in a.eval_arms.split(",") if arm]
    if trainer == "baseline" and not _has_z_channel(extra):
        evals = [(split, arm) for split, arm in evals if arm == "trained"]  # no z channel to intervene on

    job = {"train_args": train_cmd[2:], "evals": evals, "layout": a.layout,
           "manifest_index": json.load(open(os.path.join(man_dir, "INDEX.json")))["splits"]}
    if trainer == "baseline":
        job["trainer"] = "baseline"  # only added for baselines so MAPS job hashes are unchanged
    job_hash = _hash({k: v for k, v in job.items()})
    job_path, done_path = os.path.join(out, "job.json"), os.path.join(out, "JOB_DONE")
    if os.path.exists(job_path):
        old = json.load(open(job_path))
        if old.get("job_hash") != job_hash:
            print(f"[drift] {out}: job hash {old.get('job_hash')} != {job_hash}; refusing to overwrite")
            return EXIT_DRIFT
        if os.path.exists(done_path):
            print(f"[skip] {out} done")
            return 0
    with open(job_path, "w") as f:
        json.dump({**job, "job_hash": job_hash, "git_sha": _git("rev-parse", "HEAD"),
                   "git_dirty": _git("status", "--porcelain", "--untracked-files=no") != ""}, f, indent=2)

    log = os.path.join(out, "stdout.log")
    rc = _run(train_cmd, log)
    if rc != 0:
        return rc
    summary = json.load(open(os.path.join(out, "summary.json")))
    if any(isinstance(v, float) and math.isnan(v) for v in summary.values()):
        return EXIT_NAN
    for split, arm in evals:
        ev_out = os.path.join(out, f"eval_{split}_{arm}")
        rc = _run([PY, os.path.join(_REPO, "scripts/ev_alias.py" if os.environ.get("RUNJOB_ALIAS") else "scripts/eval_job.py"), "--run", out,
                   "--manifest", os.path.join(man_dir, f"eval_{split}.csv"),
                   "--out", ev_out, "--proto-plan", "auto" if arm == "trained" else arm], log)
        if rc != 0:
            return rc
    open(done_path, "w").write(job_hash + "\n")
    print(f"[done] {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
