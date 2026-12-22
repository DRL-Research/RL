"""Build every results and method figure of the resubmission from data/2026-12-22-figure-data.json.

  python docs/figures/paper/2026-12-22-make-paper-figures.py [--only learning-curves ...]

Writes 2026-12-22-fig-<name>.pdf (vector, embedded TrueType) and .png (300 dpi) next to this script, plus
data/2026-12-22-plotted-values.json with every plotted mean and interval.

Conventions: success rate on the held-out eval_id configurations; the seed is the unit; intervals are 95%
percentile bootstraps over seeds (20,000 resamples); one fixed colour + marker + dash per method everywhere.
Widths: 3.33 in = one column, 7.0 in = both columns of a two-column letter page.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATE = "2026-12-22"
D = json.load(open(os.path.join(HERE, "data", f"{DATE}-figure-data.json")))
COL, FULL = 3.33, 7.0
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"

# method -> label, colour, marker, dash (fixed across all figures)
M = {
    "q_both": ("MAPS (ours)", "#257de0", "o", "-"),
    "qmix": ("QMIX", "#f47230", "s", "--"),
    "commnet": ("CommNet", "#00b894", "^", "-."),
    "tarmac": ("TarMAC", "#f2a600", "D", ":"),
    "vdn": ("VDN", "#ee7fac", "v", "--"),
    "mappo": ("MAPPO", "#008a17", "P", "-."),
    "ippo": ("IPPO", "#6a4ce2", "X", ":"),
    "central_ppo": ("Central PPO", "#ec4647", "*", "-"),
}
ORDER = list(M)
CPS = ["id_s2000", "id_s4000", "id_s8000", "id"]
EP = [2, 4, 8, 12]
SIZES = [("8 cars", ["C9"]), ("10 cars", ["C7", "C7f"]), ("12 cars", ["C8", "C8f"])]
PLOTTED = {}

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "xtick.color": INK, "ytick.color": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "text.color": INK, "axes.labelcolor": INK, "axes.axisbelow": True, "legend.frameon": False,
    "figure.constrained_layout.use": True, "savefig.dpi": 300,
})


def seeds(rounds, arm, key):
    """Per-seed values of one split (or 'auc' = mean over the four checkpoints), in seed order."""
    for r in rounds:
        if arm in D["sr"].get(r, {}):
            runs = [D["sr"][r][arm][s] for s in sorted(D["sr"][r][arm], key=int)]
            return np.array([np.mean([x[c] for c in CPS]) if key == "auc" else x[key] for x in runs])
    raise KeyError((rounds, arm))


def ci(v, B=20000):
    v = np.asarray(v, float)
    m = np.random.default_rng(0).choice(v, (B, len(v))).mean(1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def note(fig, *key, val):
    PLOTTED.setdefault(fig, {})["/".join(map(str, key))] = [round(x, 4) for x in val]


def whisk(ax, x, lo, hi, horizontal=False, **k):
    k = {"color": INK, "lw": 0.9, "zorder": 4, **k}
    ax.plot(*(([lo, hi], [x, x]) if horizontal else ([x, x], [lo, hi])), solid_capstyle="butt", **k)


def grid(ax, axis="y"):
    ax.grid(True, axis=axis, color=GRID, lw=0.5)
    ax.tick_params(length=0 if axis == "both" else 2.5)


def handles(arms, line=True):
    return [Line2D([], [], color=M[a][1], marker=M[a][2], ls=M[a][3] if line else "", ms=4.5 if a != "central_ppo" else 6,
                   lw=1.8 if a == "q_both" else 1.1, label=M[a][0]) for a in arms]


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"{DATE}-fig-{name}.{ext}"),
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


def curves(ax, rounds, fig, tag):
    for a in reversed(ORDER):
        c = np.array([ci(seeds(rounds, a, k)) for k in CPS])
        ours = a == "q_both"
        ax.fill_between(EP, c[:, 1], c[:, 2], color=M[a][1], alpha=0.22 if ours else 0.10, lw=0)
        ax.plot(EP, c[:, 0], color=M[a][1], marker=M[a][2], ls=M[a][3], lw=1.8 if ours else 1.1,
                ms=(4.5 if a != "central_ppo" else 6), mec="white", mew=0.4, zorder=5 if ours else 3)
        for e, row in zip(EP, c):
            note(fig, tag, a, f"{e}k", val=row)
    ax.set(xticks=EP, xlim=(1.4, 12.6), ylim=(0, 1), yticks=np.arange(0, 1.01, 0.2))
    grid(ax)


def curve_row(name, panels):
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.45), sharey=True)
    for ax, (title, rounds) in zip(axs, panels):
        curves(ax, rounds, name, title)
        ax.set_title(title)
        ax.set_xlabel("Training episodes (thousands)")
    axs[0].set_ylabel("Success rate (held-out)")
    fig.legend(handles=handles(ORDER), loc="outside upper center", ncol=8, columnspacing=1.0, handlelength=2.0,
               handletextpad=0.4)
    save(fig, name)


def learning_curves():
    curve_row("learning-curves", SIZES)


def double_intersection():
    curve_row("double-intersection", [("8 cars (partial: 9 of 10 MAPS seeds, untested)", ["D8"]),
                                      ("10 cars (interim, look 5)", ["D10"]), ("12 cars (interim, look 5)", ["D12"])])


def final_success():
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.3), sharey=True)
    rng = np.random.default_rng(1)
    for ax, (title, rounds) in zip(axs, SIZES):
        for i, a in enumerate(ORDER):
            v = seeds(rounds, a, "id")
            m, lo, hi = ci(v)
            note("final-success", title, a, f"n={len(v)}", val=(m, lo, hi))
            ax.bar(i, m, 0.72, color=M[a][1], alpha=1 if a == "q_both" else 0.55, lw=0)
            ax.scatter(i + rng.uniform(-0.2, 0.2, len(v)), v, s=4, color=INK, alpha=0.45, lw=0, zorder=3)
            whisk(ax, i, lo, hi, lw=1.3)
            ax.text(i, 1.04, f"{m:.2f}".lstrip("0") if m < 1 else "1", ha="center", va="bottom", fontsize=7,
                    fontweight="bold" if a == "q_both" else "normal")
            ax.text(i, -0.03, f"{len(v)}", ha="center", va="top", fontsize=6.5, color=MUTED)
        ax.text(-0.75, -0.03, "n", ha="center", va="top", fontsize=6.5, color=MUTED, style="italic")
        ax.set_title(title, pad=11)
        ax.set(ylim=(0, 1.02), yticks=np.arange(0, 1.01, 0.2), xlim=(-0.6, 7.6))
        ax.set_xticks(range(8), [M[a][0].replace(" (ours)", "") for a in ORDER], rotation=40, ha="right",
                      rotation_mode="anchor")
        ax.tick_params(axis="x", length=0, pad=9)
        grid(ax)
    axs[0].set_ylabel("Success rate at 12k episodes")
    save(fig, "final-success")


def car_trend():
    fig, ax = plt.subplots(figsize=(COL, 2.65))
    for j, a in enumerate(reversed(ORDER)):
        c = np.array([ci(seeds(r, a, "auc")) for _, r in SIZES])
        x = np.array([8, 10, 12]) + (j - 3.5) * 0.045
        for xi, row, (t, _) in zip(x, c, SIZES):
            whisk(ax, xi, row[1], row[2], color=M[a][1], lw=1.0)
            note("car-trend", t, a, val=row)
        ax.plot(x, c[:, 0], color=M[a][1], marker=M[a][2], ls=M[a][3], lw=1.8 if a == "q_both" else 1.1,
                ms=4.5 if a != "central_ppo" else 6, mec="white", mew=0.4, zorder=5)
    ax.set(xticks=[8, 10, 12], xlim=(7.6, 12.4), ylim=(0, 1), yticks=np.arange(0, 1.01, 0.2),
           xlabel="Number of controlled cars", ylabel="Success, mean over checkpoints")
    grid(ax)
    fig.legend(handles=handles(ORDER), loc="outside upper center", ncol=4, columnspacing=0.9, handlelength=1.9,
               handletextpad=0.4)
    save(fig, "car-trend")


CTRL = [("full message", "C7", "q_both", "#257de0", "o", "-"), ("no message ($z=0$)", "C7c", "qb_zero", "#666666", "s", "--"),
        ("another episode's message", "C7c", "qb_shuffled", "#f47230", "^", "-."),
        ("random Master", "C7c", "qb_randproj", "#00b894", "D", ":")]


def message_ablation():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.35), width_ratios=[1, 1.25])
    for lab, r, arm, colr, mk, ls in reversed(CTRL):
        v = [seeds([r], arm, k) for k in CPS]
        c = np.array([ci(x) for x in v])
        a1.fill_between(EP, c[:, 1], c[:, 2], color=colr, alpha=0.15, lw=0)
        a1.plot(EP, c[:, 0], color=colr, marker=mk, ls=ls, lw=1.8 if arm == "q_both" else 1.2, ms=4.5, mec="white",
                mew=0.4, label=f"{lab}, n={len(v[0])}")
        for e, row in zip(EP, c):
            note("message-ablation", "train", arm, f"{e}k", val=row)
    h, l = a1.get_legend_handles_labels()
    a1.legend(h[::-1], l[::-1], loc="lower right", handlelength=2.2, fontsize=7)
    a1.set(xticks=EP, xlim=(1.4, 12.6), ylim=(0.4, 1), xlabel="Training episodes (thousands)",
           ylabel="Success rate (held-out)")
    a1.set_title("(a) Retrained with the message replaced")
    grid(a1)
    bars = [("intact", "id"), ("25% lost", "loss25"), ("50% lost", "loss50"), ("1 step late", "lat1"),
            ("2 steps late", "lat2"), ("4 steps late", "lat4"), ("zeroed", "zzero"), ("random", "zrand")]
    for i, (lab, k) in enumerate(bars):
        m, lo, hi = ci(seeds(["C7"], "q_both", k))
        note("message-ablation", "eval", k, val=(m, lo, hi))
        a2.bar(i, m, 0.7, color="#257de0" if k == "id" else "#84b9f3", lw=0)
        whisk(a2, i, lo, hi, lw=1.2)
        a2.text(i, hi + 0.02, f"{m:.2f}".lstrip("0"), ha="center", fontsize=7)
    a2.set_xticks(range(len(bars)), [b[0] for b in bars], rotation=30, ha="right", rotation_mode="anchor")
    a2.tick_params(axis="x", length=0)
    a2.set(ylim=(0, 1.05), yticks=np.arange(0, 1.01, 0.2))
    a2.set_title("(b) Trained MAPS, message disturbed at test time")
    grid(a2)
    a2.tick_params(axis="x", length=0)
    save(fig, "message-ablation")


def robustness():
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.2), sharey=True)
    shifts = [("none", "id"), ("noise\n2 m, 1 m/s", "noise2"), ("noise\n5 m, 2 m/s", "noise5"), ("wider\narrivals", "jit60")]
    for ax, (title, rounds) in zip(axs, SIZES):
        arms = ["q_both", "qmix"] + (["commnet", "tarmac"] if rounds[0] == "C7" else [])
        for j, a in enumerate(arms):
            off = (j - (len(arms) - 1) / 2) * 0.17
            for i, (_, k) in enumerate(shifts):
                m, lo, hi = ci(seeds(rounds[:1], a, k))
                note("robustness", title, a, k, val=(m, lo, hi))
                whisk(ax, i + off, lo, hi, color=M[a][1], lw=1.2)
                ax.plot(i + off, m, marker=M[a][2], color=M[a][1], ms=4.2, mec="white", mew=0.3, zorder=5)
        ax.set_xticks(range(4), [s[0] for s in shifts])
        ax.tick_params(axis="x", length=0)
        n = " / ".join(f"{len(seeds(rounds[:1], a, 'id'))}" for a in arms[:2])
        ax.set_title(f"{title} (seeds: MAPS / QMIX {n})")
        ax.set(xlim=(-0.5, 3.5), ylim=(0.5, 1), yticks=np.arange(0.5, 1.01, 0.1))
        grid(ax)
        ax.tick_params(axis="x", length=0)
    axs[0].set_ylabel("Success rate at 12k episodes")
    fig.legend(handles=handles(["q_both", "qmix", "commnet", "tarmac"], line=False), loc="outside upper center", ncol=4)
    save(fig, "robustness")


def transfer():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FULL, 2.4), sharey=True, width_ratios=[3, 2])
    arms = [a for a in ORDER if a != "central_ppo"]
    dirs = {a1: [("12 → 10", ["TX/C8", "TX/C8f"], "SC10RW_id", "C7"), ("12 → 8", ["TX/C8", "TX/C8f"], "SC8RW_id", "C9"),
                 ("10 → 8", ["TX/C7", "TX/C7f"], "SC8RW_id", "C9")],
            a2: [("8 → 10", ["TX/TXp", "TX/C9"], "SC10RW_id", "C7"), ("8 → 12", ["TX/TXp", "TX/C9"], "SC12RW_id", "C8")]}
    for ax, rows in dirs.items():
        for i, (lab, rounds, key, native) in enumerate(rows):
            nat = float(seeds([native], "q_both", "id").mean())
            note("transfer", lab, "native MAPS", val=[nat])
            ax.plot([i - 0.42, i + 0.42], [nat, nat], color=INK, lw=0.9, ls=(0, (4, 2)), zorder=2)
            for j, a in enumerate(arms):
                v = seeds(rounds, a, key)
                m, lo, hi = ci(v)
                note("transfer", lab, a, f"n={len(v)}", val=(m, lo, hi))
                x = i + (j - 3) * 0.115
                whisk(ax, x, lo, hi, color=M[a][1], lw=1.2)
                ax.plot(x, m, marker=M[a][2], color=M[a][1], ms=4.2, mec="white", mew=0.3, zorder=5)
        ax.set_xticks(range(len(rows)), [r[0] for r in rows])
        ax.set(xlim=(-0.5, len(rows) - 0.5), ylim=(0, 1), yticks=np.arange(0, 1.01, 0.2),
               xlabel="Cars in training → cars at test time")
        grid(ax)
        ax.tick_params(axis="x", length=0)
    a1.set_title("(a) To fewer cars: MAPS keeps its lead")
    a2.set_title("(b) To more cars: MAPS loses its lead")
    a1.set_ylabel("Success rate, no retraining")
    fig.legend(handles=handles(arms, line=False) + [Line2D([], [], color=INK, lw=0.9, ls=(0, (4, 2)),
               label="MAPS trained at the test size")], loc="outside upper center", ncol=8, columnspacing=0.9,
               handletextpad=0.35)
    save(fig, "transfer")


def message_probes():
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 1.95), sharey=True)
    bars = [("own", "own observation", "#c4c4c4"), ("z", "message only", "#84b9f3"), ("own+z", "both", "#257de0")]
    for ax, (t, title, yl) in zip(axs, [("rank", "Arrival rank ($R^2$)", 0), ("gap", "Time gap to previous car ($R^2$)", 0),
                                      ("go", "Scheduler's go / yield (bal. accuracy)", .5)]):
        for i, r in enumerate(["C9", "C7", "C8"]):
            z = D["analysis"][f"{r}/zprobe_analysis.json"]["arms"]["q_both"][t]
            for j, (k, _, colr) in enumerate(bars):
                note("message-probes", r, t, k, val=[z[k]])
                x = i + (j - 1) * 0.27
                ax.bar(x, z[k], 0.24, color=colr, lw=0)
                ax.text(x, z[k] + 0.015, f"{z[k]:.2f}".lstrip("0"), ha="center", fontsize=6.5)
        if yl:
            ax.axhline(yl, color=MUTED, lw=0.8, ls=(0, (3, 2)))
            ax.text(2.46, yl + 0.015, "chance", ha="right", fontsize=6.5, color=INK, zorder=6,
                    bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
        ax.set_xticks(range(3), ["8 cars", "10 cars", "12 cars"])
        ax.set_title(title)
        ax.set(ylim=(0, 1.08), yticks=np.arange(0, 1.01, 0.2))
        grid(ax)
        ax.tick_params(axis="x", length=0)
    fig.legend(handles=[Rectangle((0, 0), 1, 1, color=c, label=l) for _, l, c in bars], loc="outside upper center", ncol=3)
    axs[0].set_ylabel("Probe score")
    save(fig, "message-probes")


def effect_sizes():
    fam = D["analysis"]["H1/h1.json"]["families"]
    look = {}
    for f, arms in fam.items():
        for a, v in arms.items():
            look[(f.split()[0].rstrip("f"), a)] = v
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 3.75), sharey=True)
    y, ticks = 0, []
    for title, r in [("8 cars", "C9"), ("10 cars", "C7"), ("12 cars", "C8")]:
        axs[0].text(-0.155, y, title, fontweight="bold", va="center", fontsize=8)
        y += 1
        for a in ORDER[1:]:
            v = look[(r, a)]
            ticks.append((y, f"{M[a][0]}  ({v['auc_id']['n']})"))
            for ax, k in zip(axs, ("auc_id", "id_12k")):
                e = v[k]
                note("effect-sizes", title, a, k, val=(e["diff"], e["lo"], e["hi"], e["p_holm"]))
                whisk(ax, y, e["lo"], e["hi"], horizontal=True, color=M[a][1], lw=1.4)
                ax.plot(e["diff"], y, marker=M[a][2], ms=5 if a != "central_ppo" else 6.5, color=M[a][1], mew=1.0,
                        mfc=M[a][1] if e["sig"] else "white", zorder=5)
                if not e["sig"]:
                    ax.text(e["hi"] + 0.015, y, f"n.s. ($p$ = {e['p_holm']:.3f})", va="center", fontsize=7)
            y += 1
        y += 0.4
    for ax, t in zip(axs, ("(a) Primary: mean over the 2k–12k checkpoints", "(b) Secondary: final model at 12k")):
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_title(t)
        ax.set(xlim=(-0.16, 0.95), xlabel="MAPS − baseline (success rate)")
        grid(ax, "x")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axs[0].set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
    axs[0].set_ylim(y - 0.6, -0.7)
    save(fig, "effect-sizes")


TURN = {"L": ("#257de0", "left"), "S": ("#8a8a8a", "straight"), "R": ("#f47230", "right")}


def scene(ax, layout, xlim, ylim, k=1.0):
    s = json.load(open(os.path.join(HERE, "data", f"{DATE}-scene-{layout}.json")))
    for l in s["lanes"]:                                     # approach/exit arms run on to the panel edge: cars
        p = np.array(l["pts"], float)                        # may spawn beyond the simulator's 100 m arm
        for i, j in ((0, 1), (1, 0)):
            if len(p) == 2 and "o" in (l["a"], l["b"])[i].split("_")[-1]:
                p[i] += (p[i] - p[j]) / np.linalg.norm(p[i] - p[j]) * 100
        l["pts"] = p
    for l in s["lanes"]:                                     # each lane as a filled ribbon of its true width
        p = np.array(l["pts"])
        t = np.gradient(p, axis=0)
        nrm = np.stack([-t[:, 1], t[:, 0]], 1) / np.linalg.norm(t, axis=1, keepdims=True) * l["width"] / 2 * 1.02
        ax.add_patch(Polygon(np.vstack([p + nrm, (p - nrm)[::-1]]), closed=True, fc="#dcdcdc", ec="none"))
    for l in s["lanes"]:                                     # centre line between the two directions
        p = np.array(l["pts"])
        if len(p) == 2 and np.linalg.norm(p[1] - p[0]) > 50:
            t = (p[1] - p[0]) / np.linalg.norm(p[1] - p[0])
            c = p + np.array([t[1], -t[0]]) * l["width"] / 2
            ax.plot(c[:, 0], c[:, 1], color="white", lw=0.6, ls=(0, (4, 3)))
    for c, t in zip(s["cars"], s["turns"]):                  # cars enlarged so they stay visible in print
        h = c["heading"]
        L, W = 9 * k, 6 * k
        body = np.array([[L / 2 + 2.2 * k, 0], [L / 2, W / 2], [-L / 2, W / 2], [-L / 2, -W / 2], [L / 2, -W / 2]])
        R = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])
        ax.add_patch(Polygon(body @ R.T + [c["x"], c["y"]], closed=True, fc=TURN[t][0], ec="white", lw=0.4, zorder=4))
    ax.set(xlim=xlim, ylim=ylim[::-1], aspect="equal")       # simulator y axis points down
    ax.axis("off")


def scenarios():
    fig, axs = plt.subplots(1, 4, figsize=(FULL, 2.0), width_ratios=[1.04, 1.04, 1.04, 1.29])
    for ax, (l, t) in zip(axs, [("SC8RW", "(a) 8 cars"), ("SC10RW", "(b) 10 cars"), ("SC12RW", "(c) 12 cars")]):
        scene(ax, l, (-158, 158), (-152, 152))
        ax.set_title(t)
    scene(axs[3], "DI10RW", (-196, 196), (-152, 152))
    axs[3].set_title("(d) Double intersection, 10 cars")
    axs[0].plot([-145, -95], [140, 140], color=INK, lw=1.2)
    axs[0].text(-120, 134, "50 m", ha="center", fontsize=7)
    fig.legend(handles=[Rectangle((0, 0), 1, 1, fc=c, label=f"turns {n}" if n != "straight" else "goes straight")
                        for c, n in TURN.values()], loc="outside lower center", ncol=3, handlelength=1.4, handleheight=0.7)
    save(fig, "scenarios")


def architecture():
    fig = plt.figure(figsize=(FULL, 2.75))
    fig.set_layout_engine("none")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 70), ylim=(0, 27.5))
    ax.axis("off")
    blue, soft, grey, orange, osoft = "#257de0", "#e4effb", "#f3f3f3", "#c4551a", "#fdeee5"

    def box(x, y, w, h, text, fc=grey, ec=MUTED, ls="-", size=8, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.6", fc=fc, ec=ec, lw=0.9, ls=ls))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, linespacing=1.25,
                fontweight="bold" if bold else "normal")

    def arrow(a, b, color=INK, ls="-", style="arc3", lw=1.0):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, color=color, lw=lw, ls=ls,
                                     connectionstyle=style, shrinkA=0, shrinkB=0))

    ax.add_patch(Rectangle((0.6, 10.4), 68.8, 16.6, fc="white", ec=GRID, lw=0.8))
    ax.text(1.4, 25.7, "Training and execution", fontsize=8, fontweight="bold", va="center")
    ax.add_patch(Rectangle((0.6, 0.5), 68.8, 9.0, fc="#fafafa", ec=GRID, lw=0.8))
    ax.text(1.4, 8.3, "Training only", fontsize=8, fontweight="bold", va="center")

    box(1.8, 14.2, 11.4, 8.6, "Global state $s_t$\n$N$ cars $\\times$\n$[x, y, v_x, v_y, \\mathrm{flag}]$")
    box(17.4, 14.2, 13.2, 8.6, "Master\ntransformer over cars\n(2 layers, 4 heads)", fc=soft, ec=blue)
    arrow((13.2, 18.5), (17.4, 18.5))
    ys = [21.6, 17.0, 12.0]
    for y, i in zip(ys, ("1", "2", "N")):
        box(35.6, y, 7.6, 3.0, f"$z_{i}\\in\\mathbb{{R}}^8$", fc=soft, ec=blue)
        arrow((30.6, 18.5), (35.6, y + 1.5), color=blue, lw=1.2)
        box(47.8, y, 11.6, 3.0, f"Worker $Q(o_{i}, z_{i})$")
        arrow((43.2, y + 1.5), (47.8, y + 1.5), color=blue, lw=1.2)
        box(62.8, y, 5.4, 3.0, "go /\nyield", size=7)
        arrow((59.4, y + 1.5), (62.8, y + 1.5))
    for x in (39.4, 53.6, 65.5):
        ax.text(x, 16.0, "⋮", ha="center", va="center", fontsize=9)
    ax.text(39.4, 25.7, "proto-plan, one per car", ha="center", va="center", fontsize=7.5, color=blue)
    ax.text(53.6, 25.7, "shared weights, own state $o_i$", ha="center", va="center", fontsize=7.5)

    box(17.4, 1.5, 13.2, 5.6, "Hand-built scheduler\n(go / yield labels)", fc=osoft, ec=orange, ls="--")
    box(34.2, 1.5, 11.4, 5.6, "Auxiliary heads on $z_i$\narrival order, time gap,\ngo / yield", fc=osoft, ec=orange, ls="--", size=7.3)
    box(49.2, 1.5, 9.4, 5.6, "QMIX mixer\n$Q_{\\mathrm{tot}}(s_t)$", ls="--")
    box(61.2, 1.5, 7.6, 5.6, "TD loss\n(team reward)", ls="--", size=7.3)
    arrow((30.6, 4.3), (34.2, 4.3), color=orange, ls="--")
    arrow((39.4, 12.0), (39.4, 7.1), color=orange, ls="--")
    arrow((53.6, 12.0), (53.6, 7.1), ls="--")
    arrow((58.6, 4.3), (61.2, 4.3), ls="--")
    save(fig, "architecture")


FIGS = {"architecture": architecture, "scenarios": scenarios, "learning-curves": learning_curves,
        "final-success": final_success, "car-trend": car_trend, "message-ablation": message_ablation,
        "robustness": robustness, "transfer": transfer, "double-intersection": double_intersection,
        "message-probes": message_probes, "effect-sizes": effect_sizes}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", choices=list(FIGS))
    only = ap.parse_args().only
    for name in only or FIGS:
        FIGS[name]()
        print("built", name)
    if not only:
        json.dump(PLOTTED, open(os.path.join(HERE, "data", f"{DATE}-plotted-values.json"), "w"), indent=1)
