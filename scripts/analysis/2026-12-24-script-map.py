"""Which script produces which result of the paper: checks that every path exists, then writes script-map.{md,tex}.

  python scripts/analysis/2026-12-24-script-map.py --out /tmp/v6/out

Paths are checked in the working tree, or with `git cat-file` when prefixed by a branch key (fig: / di:). "??" = no
committed script or file was found.
"""
import argparse
import os
import subprocess

R = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
REF = {"fig": "origin/claude/project-thread-hd97gy", "di": "origin/claude/di-results"}
A, S, P, F = "scripts/analysis/", "results/SS/", "docs/reports/", "fig:docs/figures/paper/"
PLAN = P + "2026-12-04/ss/SS_PLAN.md"
W, E1, E2 = P + "2026-12-22/2026-12-22-preregistration", P + "2026-12-22/2026-12-22-preregistration-evals.md", P + "2026-12-23/2026-12-23-preregistration-bl8.md"
W1, W2, WM = W + ".md", W + "-wave2.md", W + "-mac.md"
ZC, SEQ, C7A, HC, ROB = (A + x for x in ("2026-12-22-zero-control-analyse.py", "seq_fill_analyse.py", "c7_analyse.py", "hier_confirm.py", "robust_analyse.py"))
EV = "scripts/cluster/2026-12-22-evals.py"
MF, MT = F + "2026-12-22-make-paper-figures.py", F + "2026-12-22-make-results-table.py"
rs = lambda *x: [S + r for r in x]
di = lambda *x: ["di:" + S + r for r in x]
MAIN = rs("C7", "C7f", "C8", "C8f", "C9")
Q = "??"
# (kind, label in the draft, short title, rounds, pre-registration, analysis, figure or table script, note)
ROWS = [
    ("Table", "tab:related", "Coordination mechanisms compared", [], [], [], [], "from the literature"),
    ("Table", "tab:information", "Information per method", [], [], [], [], "from the method definitions in src/baseline"),
    ("Table", "tab:main", "Success of all methods", MAIN, [PLAN], [C7A, SEQ], [MT, MF], "Avg: values of the car-trend figure. Final and Time: results-table script. No script prints the table in this layout"),
    ("Table", "tab:diff", "MAPS minus baselines", MAIN + rs("H1"), [PLAN], [HC], [], "per-episode files only on the cluster"),
    ("Table", "tab:cost", "Parameters and time", rs("C7", "C7f"), [], [A + "2026-12-22-timing.py", Q], [], "Decision time: timing script, output results/SS/TIMING not committed. Parameters and hours: config.json (param_counts) and summary.json (wallclock_min) of each run, no script"),
    ("Table", "tab:holdout", "Unseen templates", rs("HT0", "HT1", "HT2", "HT"), [W1], [A + "2026-12-22-template-holdout-analyse.py"], [], ""),
    ("Table", "tab:mixed", "Training on several fleet sizes", rs("MX", "C7", "C8", "C9"), [W2], [A + "2026-12-22-mixed-analyse.py"], [], ""),
    ("Table", "tab:transfer", "Zero-shot transfer", rs("TX", "TXp"), [PLAN], [A + "transfer_eval.py"], [], ""),
    ("Table", "tab:controls", "Matched controls", rs("CZ8", "CZ10", "CZ12", "C7c"), [W1, PLAN], [ZC, SEQ, Q], [], "?? = final differences of the two three-seed rows: reproduced here with ss_confirm.boot on the sr.json files, but no committed script prints them"),
    ("Table", "tab:probes", "Linear probes", rs("C7", "C8", "C9"), [PLAN], [A + "zprobe.py"], [], ""),
    ("Table", "tab:design", "Design choices", rs("SZ10", "AB10", "C7"), [W2], [A + "2026-12-22-arms-analyse.py"], [], ""),
    ("Table", "tab:robust", "Test-time shifts", rs("C7", "C8", "C9", "ER"), [PLAN, E1], [C7A, ROB, EV], [], "10 vehicles: C7 look 30, whose output file is not committed. Dynamics row: ER"),
    ("Table", "tab:double", "Double intersection", di("D10", "D12"), ["di:" + P + "2026-12-04/ss/D10.json", "di:" + P + "2026-12-04/ss/D12.json"], [SEQ], [], "rounds and plans on branch claude/di-results"),
    ("Table", "tab:hyperparameters", "MAPS training settings", [], [P + "2026-12-04/ss/C7.json"], ["scripts/training/train_baseline.py"], [], "flags in the plan, defaults in the training script"),
    ("Table", "tab:basehyper", "Baseline settings", rs("R12sym", "R10cm"), [P + "2026-12-04/ss/C7.json", P + "2026-12-04/ss/C7f.json"], [A + "r12_pick.py", A + "r10cm_screen.py"], [], "scripts chose the QMIX, CommNet and TarMAC settings; the others are flags in the plans"),
    ("Table", "tab:history", "Earlier rounds against QMIX", rs("C1", "C3b", "C5", "C2", "C3a", "C4", "C4x", "C6", "C6x"), [PLAN], ["scripts/nightly/ss_confirm.py"], [], "rows in this order; C4x and C6x have no committed read-out, their numbers were reproduced here from sr.json"),
    ("Figure", "fig:arch", "Architecture", [], [], [], [MF], "drawing"),
    ("Figure", "fig:scenarios", "Scenarios", [], [], ["scripts/build_conflict_pool_n.py", Q], [MF], "scene-*.json files in the figure data folder; the script that wrote them is not committed"),
    ("Figure", "fig:results", "Learning curves", MAIN, [PLAN], [], [MF], ""),
    ("Figure", "fig:fleet", "Success against fleet size", MAIN, [PLAN], [], [MF], ""),
    ("Figure", "fig:transfer", "Transfer", rs("TX"), [PLAN], [A + "transfer_eval.py"], [MF], ""),
    ("Figure", "fig:interventions", "Role of the proto-plan", rs("C7c", "C7"), [PLAN], [SEQ, ROB], [MF], ""),
    ("Figure", "fig:final", "Final success per seed", MAIN, [PLAN], [], [MF], ""),
    ("Figure", "fig:effects", "Effect sizes", rs("H1"), [PLAN], [HC], [MF], ""),
    ("Figure", "fig:robust", "Robustness", rs("C7", "C8", "C9"), [PLAN], [C7A, ROB], [MF], ""),
    ("Figure", "fig:probes", "Probes", rs("C7", "C8", "C9"), [PLAN], [A + "zprobe.py"], [MF], ""),
    ("Figure", "fig:double", "Double intersection", di("D8", "D10", "D12"), ["di:" + P + f"2026-12-04/ss/D{n}.json" for n in (8, 10, 12)], [SEQ], [MF], "8-vehicle panel drawn before MAPS seed 140 was finished; D8 has since been read (results/SS/D8/d8_look5.md)"),
    ("Text", "sec:main_results", "Scheduler and IDM references", rs("rules"), [], ["scripts/evaluation/eval_rules.py"], [], ""),
    ("Text", "sec:analysis", "Worst-vehicle reward, turning intentions", rs("MR10"), [WM], [A + "2026-12-22-mac-analyse.py"], [], ""),
    ("Text", "sec:analysis", "Delay and loss; collision types", rs("C7", "ER"), [PLAN, E1], [ROB, EV], [], ""),
    ("Text", "app:disclosures", "Random tuning, 12 settings", rs("R13hp"), [PLAN], [A + "r13hp_analyse.py"], [], "output not committed"),
]
FILES = [F + "2026-12-22-collect-figure-data.py", F + "data/2026-12-22-figure-data.json"]


def ok(p):
    if p == Q:
        return True
    key, _, q = p.rpartition(":")
    if key:
        return subprocess.run(["git", "-C", R, "cat-file", "-e", f"{REF[key]}:{q}"], capture_output=True).returncode == 0
    return os.path.exists(os.path.join(R, p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--draft", default="/tmp/v6/src/2026-12-23-maps-paper-draft-v5.tex")
    a = ap.parse_args()
    bad = sorted({p for r in ROWS for c in r[3:7] for p in c if not ok(p)} | {p for p in FILES if not ok(p)})
    if bad:
        raise SystemExit("missing: " + ", ".join(bad))
    tex = open(a.draft).read()
    labels = {l for l in __import__("re").findall(r"\\label\{((?:tab|fig):[^}]+)\}", tex)}
    listed = {r[1] for r in ROWS if r[0] != "Text"}
    if labels != listed:
        raise SystemExit(f"labels differ from the draft: {labels ^ listed}")
    md = ["# Which script produces which result (draft v5)", "", "Every path below was checked. `fig:` = branch " + REF["fig"] + ", `di:` = branch " + REF["di"]
          + ". All plotted data are collected by `" + FILES[0] + "`.", "", "| result | rounds | pre-registration | analysis script | figure or table script | note |", "|---|---|---|---|---|---|"]
    cell = lambda c: "<br>".join(x if x == Q else f"`{x}`" for x in c) or "–"
    md += [f"| {k} `{l}`: {t} | {cell(r)} | {cell(p)} | {cell(s)} | {cell(f)} | {n} |" for k, l, t, r, p, s, f, n in ROWS]
    md += ["", "Open cells (??):", ""] + [f"- {k} `{l}`: {n}" for k, l, t, r, p, s, f, n in ROWS if Q in r + p + s + f]
    open(os.path.join(a.out, "script-map.md"), "w").write("\n".join(md) + "\n")

    base = lambda c: r"\newline ".join("??" if x == Q else r"\path{" + os.path.basename(x) + "}" for x in c) or "--"
    T = [r"% Needs booktabs and url.", r"\begin{table*}[p]", r"\centering\scriptsize",
         r"\caption{Which script produces which result. Rounds are folders of \protect\path{results/SS}. Plans are in \protect\path{docs/reports}, the double-intersection rounds and plans on branch \protect\path{claude/di-results}. Scripts are under \protect\path{scripts}, most of them in \protect\path{scripts/analysis}. "
         r"All figures are drawn by \protect\path{2026-12-22-make-paper-figures.py} from data collected by \protect\path{2026-12-22-collect-figure-data.py}, both in \protect\path{docs/figures/paper}. ??: no committed script.}",
         r"\label{tab:scripts}", r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}p{0.23\textwidth}p{0.19\textwidth}p{0.26\textwidth}p{0.26\textwidth}@{}}", r"\toprule",
         r"\textbf{Result} & \textbf{Rounds} & \textbf{Pre-registration} & \textbf{Analysis script} \\", r"\midrule"]
    last = None
    for k, l, t, r, p, s, f, n in ROWS:
        if last and k != last:
            T.append(r"\midrule")
        last = k
        name = rf"{k}~\ref{{{l}}}: {t}" if k != "Text" else rf"Section~\ref{{{l}}}: {t}"
        T.append(f"{name} & {', '.join(os.path.basename(x) for x in r) or '--'} & {base(p)} & {base(s)} \\\\")
    T += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(os.path.join(a.out, "script-map.tex"), "w").write("\n".join(T) + "\n")
    print(f"{len(ROWS)} rows, {len({p for r in ROWS for c in r[3:7] for p in c if p != Q})} distinct paths, all found")


if __name__ == "__main__":
    main()
