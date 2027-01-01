"""Figure 1 of draft v20: the architecture, with the Master's four input columns (no type flag) and "vehicles" instead of "cars".

  python scripts/figures/2027-01-01-fig-architecture-v20.py <out.pdf>
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

FULL, INK, MUTED, GRID = 7.0, "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "pdf.fonttype": 42, "text.color": INK, "savefig.dpi": 300})


def architecture(out):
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

    box(1.8, 14.2, 11.4, 8.6, "Kinematic state $s_t$\n$N$ vehicles $\\times$\n$[x, y, v_x, v_y]$")
    box(17.4, 14.2, 13.2, 8.6, "Master\ntransformer over vehicles\n(2 layers, 4 heads)", fc=soft, ec=blue)
    arrow((13.2, 18.5), (17.4, 18.5))
    ys = [21.6, 17.0, 12.0]
    for y, i in zip(ys, ("1", "2", "N")):
        box(35.6, y, 7.6, 3.0, f"$z_{i}\\in\\mathbb{{R}}^8$", fc=soft, ec=blue)
        arrow((30.6, 18.5), (35.6, y + 1.5), color=blue, lw=1.2)
        box(47.8, y, 11.6, 3.0, f"Worker $Q(o_{i}, z_{i})$")
        arrow((43.2, y + 1.5), (47.8, y + 1.5), color=blue, lw=1.2)
        box(62.4, y, 6.4, 3.0, "accelerate /\ndecelerate", size=6.5)
        arrow((59.4, y + 1.5), (62.4, y + 1.5))
    for x in (39.4, 53.6, 65.5):
        ax.text(x, 16.0, "⋮", ha="center", va="center", fontsize=9)
    ax.text(39.4, 25.7, "proto-plan, one per vehicle", ha="center", va="center", fontsize=7.5, color=blue)
    ax.text(53.6, 25.7, "shared weights, own state $o_i$", ha="center", va="center", fontsize=7.5)

    box(3.6, 1.5, 27.0, 5.6, "Training labels\narrival order, time gap: from positions and velocities\n"
        "go / yield: from a hand-built traffic scheduler", fc=osoft, ec=orange, ls="--", size=7.3)
    box(34.2, 1.5, 11.4, 5.6, "Auxiliary heads on $z_i$\narrival order, time gap,\ngo / yield", fc=osoft, ec=orange, ls="--", size=7.3)
    box(49.2, 1.5, 9.4, 5.6, "QMIX mixer\n$Q_{\\mathrm{tot}}(s_t)$", ls="--")
    box(61.2, 1.5, 7.6, 5.6, "TD loss\n(team reward)", ls="--", size=7.3)
    arrow((30.6, 4.3), (34.2, 4.3), color=orange, ls="--")
    arrow((39.4, 12.0), (39.4, 7.1), color=orange, ls="--")
    arrow((53.6, 12.0), (53.6, 7.1), ls="--")
    arrow((58.6, 4.3), (61.2, 4.3), ls="--")
    fig.savefig(out)

if __name__ == "__main__":
    architecture(sys.argv[1])
