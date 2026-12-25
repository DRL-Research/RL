"""Figures that changed in paper draft v9: final success as the main measure, all 45 and 30 MAPS seeds at 10 and 12 cars, and the
travel-time and reward curves next to the success curves.

  python scripts/figures/2026-12-25-make-paper-figures-v9.py --data <2026-12-24-figure-data.json> --out <figures folder>

Success, travel time and reward come from results/SS/CURVES/checkpoints.csv (2026-12-25-collect-curves.py). The JSON is only
used for the test-time disturbances of the message. Style and helpers are those of 2026-12-25-make-paper-figures.py.
Travel time counts vehicles that never arrive at the episode limit. Intervals: 95% bootstrap over seeds.
"""
import argparse
import importlib.util
import os
import shutil
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

# the older script reads its data file from a folder next to itself, so it is loaded from a temporary copy
tmp = tempfile.mkdtemp()
os.makedirs(os.path.join(tmp, "data"))
shutil.copy(args.data, os.path.join(tmp, "data", "2026-12-24-figure-data.json"))
shutil.copy(os.path.join(HERE, "2026-12-25-make-paper-figures.py"), os.path.join(tmp, "base.py"))
spec = importlib.util.spec_from_file_location("base", os.path.join(tmp, "base.py"))
P = importlib.util.module_from_spec(spec)
spec.loader.exec_module(P)
shutil.rmtree(tmp)
M, ORDER, FULL, INK, MUTED = P.M, P.ORDER, P.FULL, P.INK, P.MUTED

C = pd.read_csv(os.path.join(HERE, os.pardir, os.pardir, "results/SS/CURVES/checkpoints.csv"))
C = C[~(C["round"].isin(["DS10C", "DS12C"]) & (C.method != "d8"))].copy()
C["method"] = C.method.replace({"d8": "q_both"})
EP = [2, 4, 8, 12]
CARS = [8, 10, 12]


def vals(road, cars, method, col, k=12):
    c = C[(C.road == road) & (C.cars == cars) & (C.method == method) & (C.episode == 1000 * k)]
    return c[col].dropna().to_numpy()


def save(fig, name):
    fig.savefig(os.path.join(args.out, f"2026-12-25-fig-{name}-v9.pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def dynamics(road, name, height):
    """Three rows (success, travel time, reward) by three car counts."""
    rows = [("success", "Success rate"), ("travel_time_all", "Travel time (steps)"), ("reward", "Episode reward")]
    fig, axs = plt.subplots(3, 3, figsize=(FULL, height), sharex=True, sharey="row")
    for i, (col, lab) in enumerate(rows):
        for ax, n in zip(axs[i], CARS):
            for a in reversed(ORDER):
                c = np.array([P.ci(vals(road, n, a, col, k)) for k in EP])
                ours = a == "q_both"
                ax.fill_between(EP, c[:, 1], c[:, 2], color=M[a][1], alpha=0.22 if ours else 0.10, lw=0)
                ax.plot(EP, c[:, 0], color=M[a][1], marker=M[a][2], ls=M[a][3], lw=1.8 if ours else 1.1,
                        ms=(4.2 if a != "central_ppo" else 5.5), mec="white", mew=0.4, zorder=5 if ours else 3)
            ax.set(xticks=EP, xlim=(1.4, 12.6))
            P.grid(ax)
            if i == 0:
                ax.set_title(f"{n} vehicles")
                ax.set(ylim=(0, 1), yticks=np.arange(0, 1.01, 0.2))
            if i == 2:
                ax.set_xlabel("Training episodes (thousands)")
        axs[i, 0].set_ylabel(lab)
    fig.align_ylabels(axs[:, 0])
    fig.legend(handles=P.handles(ORDER), loc="outside upper center", ncol=8, columnspacing=1.0, handlelength=2.0, handletextpad=0.4)
    save(fig, name)


def fleet():
    """Final success against the number of vehicles, on both roads."""
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.35), sharey=True)
    for ax, road, t in zip(axs, ("single", "double"), ("(a) Single intersection", "(b) Double intersection")):
        for j, a in enumerate(reversed(ORDER)):
            c = np.array([P.ci(vals(road, n, a, "success")) for n in CARS])
            x = np.array(CARS) + (j - 3.5) * 0.06
            for xi, row in zip(x, c):
                P.whisk(ax, xi, row[1], row[2], color=M[a][1], lw=1.0)
            ax.plot(x, c[:, 0], color=M[a][1], marker=M[a][2], ls=M[a][3], lw=1.8 if a == "q_both" else 1.1,
                    ms=4.5 if a != "central_ppo" else 6, mec="white", mew=0.4, zorder=5)
        ax.set(xticks=CARS, xlim=(7.6, 12.4), ylim=(0, 1), yticks=np.arange(0, 1.01, 0.2), xlabel="Number of controlled vehicles")
        ax.set_title(t)
        P.grid(ax)
    axs[0].set_ylabel("Final success rate")
    fig.legend(handles=P.handles(ORDER), loc="outside upper center", ncol=8, columnspacing=1.0, handlelength=2.0, handletextpad=0.4)
    save(fig, "fleet")


def final_success():
    fig, axs = plt.subplots(2, 3, figsize=(FULL, 4.3), sharey=True, sharex=True)
    rng = np.random.default_rng(1)
    for i, road in enumerate(("single", "double")):
        for ax, n in zip(axs[i], CARS):
            for k, a in enumerate(ORDER):
                v = vals(road, n, a, "success")
                m, lo, hi = P.ci(v)
                ax.bar(k, m, 0.72, color=M[a][1], alpha=1 if a == "q_both" else 0.55, lw=0)
                ax.scatter(k + rng.uniform(-0.2, 0.2, len(v)), v, s=4, color=INK, alpha=0.45, lw=0, zorder=3)
                P.whisk(ax, k, lo, hi, lw=1.3)
                ax.text(k, 1.03, f"{len(v)}", ha="center", va="bottom", fontsize=6.5, color=MUTED)
            ax.text(-0.75, 1.03, "n", ha="center", va="bottom", fontsize=6.5, color=MUTED, style="italic")
            ax.set_title(f"{road.capitalize()} intersection, {n} vehicles", pad=11, fontsize=8)
            ax.set(ylim=(0, 1.02), yticks=np.arange(0, 1.01, 0.2), xlim=(-1, 7.6))
            ax.set_xticks(range(8), [M[a][0].replace(" (ours)", "") for a in ORDER], rotation=40, ha="right", rotation_mode="anchor")
            P.grid(ax)
            ax.tick_params(axis="x", length=0)
        axs[i, 0].set_ylabel("Final success rate")
    save(fig, "final-success")


def message():
    fig = plt.figure(figsize=(FULL, 2.45))
    left, right = fig.subfigures(1, 2, width_ratios=[1.42, 1])
    axs = left.subplots(1, 3, sharey=True)
    for ax, n in zip(axs, CARS):
        k = []
        for lab, a, colr, mk, ls in [("no proto-plan", "qb_zero", "#666666", "s", "--"), ("MAPS", "q_both", "#257de0", "o", "-")]:
            c = np.array([P.ci(vals("single", n, a, "success", e)) for e in EP])
            k.append(len(vals("single", n, a, "success")))
            ax.fill_between(EP, c[:, 1], c[:, 2], color=colr, alpha=0.18, lw=0)
            ax.plot(EP, c[:, 0], color=colr, marker=mk, ls=ls, lw=1.8 if a == "q_both" else 1.2, ms=4.5, mec="white", mew=0.4, label=lab)
        ax.set(xticks=EP, xlim=(1.2, 12.8), ylim=(0.5, 1), yticks=np.arange(0.5, 1.01, 0.1))
        ax.set_title(f"{n} vehicles", fontsize=8)
        ax.text(0.96, 0.04, f"seeds: {k[1]} / {k[0]}", transform=ax.transAxes, ha="right", fontsize=7)
        P.grid(ax)
    axs[0].set_ylabel("Success rate (held-out)")
    axs[1].set_xlabel("Training episodes (thousands)")
    h, l = axs[0].get_legend_handles_labels()
    left.suptitle("(a) Trained with and without the proto-plan", fontsize=8.5)
    axs[1].legend(h[::-1], l[::-1], loc="lower center", bbox_to_anchor=(0.5, 0.12), handlelength=2.2, fontsize=7, borderpad=0)
    a2 = right.subplots()
    bars = [("intact", "id"), ("25% lost", "loss25"), ("50% lost", "loss50"), ("1 step late", "lat1"), ("2 steps late", "lat2"),
            ("4 steps late", "lat4"), ("zeroed", "zzero"), ("random", "zrand")]
    for i, (_, k) in enumerate(bars):
        m, lo, hi = P.ci(P.seeds(["C7"], "q_both", k))
        a2.bar(i, m, 0.7, color="#257de0" if k == "id" else "#84b9f3", lw=0)
        P.whisk(a2, i, lo, hi, lw=1.2)
        a2.text(i, hi + 0.02, f"{100 * m:.0f}", ha="center", fontsize=7)
    a2.set_xticks(range(len(bars)), [b[0] for b in bars], rotation=30, ha="right", rotation_mode="anchor")
    a2.set(ylim=(0, 1.05), yticks=np.arange(0, 1.01, 0.2))
    right.suptitle("(b) Proto-plan disturbed at test time, 10 vehicles", fontsize=8.5)
    P.grid(a2)
    a2.tick_params(axis="x", length=0)
    save(fig, "message")


dynamics("single", "dynamics-single", 3.9)
dynamics("double", "dynamics-double", 5.2)
fleet()
final_success()
message()
