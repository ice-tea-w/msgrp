"""Flowchart + method-detail overview for MSGRP / BOIS.

Top: a real flowchart with start/end terminals, process boxes, a budget
decision diamond, and a loop back to evaluation.
Bottom: three method panels (TCP coupling, block order/orientation, exact
assignment + seam).

Usage::

    python scripts/plot_method_flowchart.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402
import numpy as np  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = _REPO_ROOT / "results" / "paper"

W, H = 13.2, 8.8
INK = "#222222"
MUTED = "#555555"
ARR = "#333333"

PURPLE = "#E9E3F5"
PURPLE_D = "#6A5A93"
BLUE = "#E2EEF8"
BLUE_D = "#2D6D9E"
ORANGE = "#FBEAD9"
ORANGE_D = "#C47725"
GREEN = "#E4F2E7"
GREEN_D = "#3D7C4F"
WHITE = "#FFFFFF"

STAGE_FILL = {"A": PURPLE, "B": BLUE, "C": ORANGE}
STAGE_EDGE = {"A": PURPLE_D, "B": BLUE_D, "C": ORANGE_D}


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.linewidth": 0.6,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def text(ax, x, y, s, fs=7.2, color=INK, weight="normal", ha="left", va="center", **kw):
    kw.setdefault("zorder", 12)
    ax.text(x, y, s, fontsize=fs, color=color, fontweight=weight, ha=ha, va=va, **kw)


def box(ax, x, y, w, h, fc, ec, lw=0.9, ls="-", z=3, radius=0.06, alpha=1.0):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=z,
        alpha=alpha,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, start, end, color=ARR, lw=1.1, z=8, style="-|>"):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=9,
        linewidth=lw,
        color=color,
        shrinkA=0,
        shrinkB=0,
        zorder=z,
    )
    ax.add_patch(patch)
    return patch


def elbow(ax, pts: Sequence[tuple[float, float]], color=ARR, lw=1.1, z=8):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, linewidth=lw, zorder=z)
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw, z=z)


def terminal(ax, x, y, w, h, s, fc, ec, fs=7.0):
    box(ax, x, y, w, h, fc=fc, ec=ec, lw=1.0, z=4, radius=0.18)
    text(ax, x + w / 2, y + h / 2, s, fs=fs, ha="center", weight="bold")


def process(ax, x, y, w, h, s, ec, fc=WHITE, fs=7.0, weight="normal"):
    box(ax, x, y, w, h, fc=fc, ec=ec, lw=1.0, z=4, radius=0.05)
    text(ax, x + w / 2, y + h / 2, s, fs=fs, ha="center", weight=weight)


def diamond(ax, cx, cy, w, h, s, ec, fc=WHITE, fs=6.6):
    pts = [(cx - w / 2, cy), (cx, cy + h / 2), (cx + w / 2, cy), (cx, cy - h / 2)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=1.0, zorder=4))
    text(ax, cx, cy, s, fs=fs, ha="center", weight="bold")


def header(ax, x, y, w, h, num, title, sub, key):
    box(ax, x, y, w, h, fc=WHITE, ec=STAGE_EDGE[key], lw=1.1, z=4)
    text(ax, x + 0.16, y + h / 2, str(num), fs=14, weight="bold", color=STAGE_EDGE[key])
    text(ax, x + 0.55, y + h / 2 + 0.11, title, fs=9.2, weight="bold", color=STAGE_EDGE[key])
    text(ax, x + 0.55, y + h / 2 - 0.16, sub, fs=6.2, color=MUTED)


def lane(ax, x, y, w, h, key):
    box(
        ax,
        x,
        y,
        w,
        h,
        fc=STAGE_FILL[key],
        ec=STAGE_EDGE[key],
        lw=0.8,
        ls=(0, (4, 3)),
        z=1,
        radius=0.10,
        alpha=0.55,
    )


def strip(ax, x, y, w, h, labels, colors, fs=5.2):
    n = len(labels)
    gap = 0.015
    bw = (w - gap * (n - 1)) / n
    for i, (lab, col) in enumerate(zip(labels, colors)):
        box(ax, x + i * (bw + gap), y, bw, h, fc=col, ec="#444444", lw=0.45, z=5, radius=0.02)
        text(ax, x + i * (bw + gap) + bw / 2, y + h / 2, lab, fs=fs, ha="center")


def matrix(ax, x, y, w, h):
    rows, cols = 4, 4
    rng = np.random.default_rng(5)
    vals = rng.random((rows, cols))
    for r in range(rows):
        for c in range(cols):
            ax.add_patch(
                Rectangle(
                    (x + c * w / cols, y + (rows - 1 - r) * h / rows),
                    w / cols,
                    h / rows,
                    facecolor=plt.cm.Blues(0.22 + 0.7 * vals[r, c]),
                    edgecolor="white",
                    linewidth=0.45,
                    zorder=5,
                )
            )
    text(ax, x + w / 2, y - 0.12, "parts × cups", fs=5.2, color=MUTED, ha="center", va="top")


def curve(ax, x, y, w, h):
    xs = np.linspace(0, 1, 80)
    ys = 0.9 - 0.5 * (1 - np.exp(-3.0 * xs)) + 0.03 * np.sin(7 * xs)
    ax.plot(x + xs * w, y + ys * h, color=BLUE_D, lw=1.1, zorder=5)
    ax.plot([x, x], [y, y + h], color="#AAAAAA", lw=0.4, zorder=4)
    ax.plot([x, x + w], [y, y], color="#AAAAAA", lw=0.4, zorder=4)


def tcp_frames(ax, x, y):
    # part / tool frame
    ax.annotate("", xy=(x + 1.0, y), xytext=(x, y), arrowprops=dict(arrowstyle="->", lw=0.8, color=INK))
    ax.annotate("", xy=(x, y + 0.8), xytext=(x, y), arrowprops=dict(arrowstyle="->", lw=0.8, color=INK))
    text(ax, x + 0.88, y - 0.15, "x", fs=6.0)
    text(ax, x - 0.13, y + 0.72, "y", fs=6.0)
    ax.add_patch(Circle((x + 0.50, y + 0.34), 0.06, facecolor="#B8D8F0", edgecolor=BLUE_D, lw=0.8, zorder=6))
    text(ax, x + 0.50, y + 0.34, r"$T_i$", fs=5.2, ha="center", va="center")

    # cup / object frame
    gx, gy = x + 1.55, y
    ax.annotate("", xy=(gx + 0.9, gy + 0.18), xytext=(gx, gy), arrowprops=dict(arrowstyle="->", lw=0.8, color=INK))
    ax.annotate("", xy=(gx - 0.15, gy + 0.8), xytext=(gx, gy), arrowprops=dict(arrowstyle="->", lw=0.8, color=INK))
    text(ax, gx + 0.75, gy + 0.05, "u", fs=6.0)
    text(ax, gx - 0.28, gy + 0.72, "v", fs=6.0)
    ax.add_patch(Circle((gx + 0.28, gy + 0.28), 0.06, facecolor="#F6C9A8", edgecolor=ORANGE_D, lw=0.8, zorder=6))
    text(ax, gx + 0.28, gy + 0.28, r"$O_j$", fs=5.2, ha="center", va="center")


def main() -> int:
    style()
    fig = plt.figure(figsize=(13.2, 8.8))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    text(ax, 0.35, 8.55, "MSGRP / BOIS: method and search flow", fs=13.5, weight="bold")
    text(
        ax,
        0.35,
        8.27,
        "flowchart on top; method details below. one-pass: K segments ↔ K cup groups, no home return",
        fs=6.8,
        color=MUTED,
    )

    # --------------------------------------------------------------- lanes
    lane(ax, 0.25, 4.50, 3.85, 3.55, "A")
    lane(ax, 4.25, 4.50, 4.30, 3.55, "B")
    lane(ax, 8.70, 4.50, 4.25, 3.55, "C")

    header(ax, 0.35, 7.58, 3.65, 0.40, "1", "Input & decomposition", "parts, cups, TCP, segments", "A")
    header(ax, 4.35, 7.58, 4.10, 0.40, "2", "BOIS search loop", "islands over π; budget-controlled", "B")
    header(ax, 8.80, 7.58, 4.05, 0.40, "3", "Exact assignment", "stage 3 + seam + verify", "C")

    # --------------------------------------------------------------- A flow
    terminal(ax, 0.55, 7.05, 3.20, 0.34, "Instance: P parts, C cups, TCP", WHITE, PURPLE_D, fs=6.7)
    process(ax, 0.55, 6.28, 3.20, 0.42, "cluster_blocks → K segments", PURPLE_D, fs=6.7)
    process(ax, 0.55, 5.50, 3.20, 0.42, "[M1] block order π; inner orders o_k", PURPLE_D, fs=6.6)
    text(ax, 2.15, 5.30, "K segments ↔ K cup groups", fs=5.8, color=MUTED, ha="center")

    arrow(ax, (2.15, 7.05), (2.15, 6.70))
    arrow(ax, (2.15, 6.28), (2.15, 5.92))

    # --------------------------------------------------------------- B flow
    process(ax, 4.45, 6.95, 3.90, 0.42, "initialise M islands: {π⁽¹⁾, …, π⁽ᴹ⁾}", BLUE_D, fs=6.6)
    process(ax, 4.45, 6.15, 3.90, 0.42, "[M2] evaluate π: inner order + orientation DP", BLUE_D, fs=6.5)
    diamond(ax, 6.40, 5.48, 1.55, 0.62, "budget\nexhausted?", BLUE_D, fs=6.0)
    process(ax, 4.45, 4.68, 3.90, 0.42, "select / OX / mutate / local search", BLUE_D, fs=6.6)

    # A -> B
    elbow(ax, [(3.75, 5.71), (4.08, 5.71), (4.08, 7.16), (4.45, 7.16)])
    text(ax, 3.98, 5.86, "π", fs=6.4, color=MUTED, ha="center")

    # init -> eval -> decision
    arrow(ax, (6.40, 6.95), (6.40, 6.57))
    arrow(ax, (6.40, 6.15), (6.40, 5.79))
    # decision: no -> mutate
    arrow(ax, (6.40, 5.17), (6.40, 5.10))
    text(ax, 6.50, 5.22, "no", fs=5.8, color=MUTED)
    # loop: mutate -> eval (left side, avoids the "yes" branch)
    elbow(ax, [(4.45, 4.89), (4.30, 4.89), (4.30, 6.36), (4.45, 6.36)])

    # decision: yes -> C
    elbow(ax, [(7.175, 5.48), (8.92, 5.48), (8.92, 6.75), (9.10, 6.75)])
    text(ax, 7.35, 5.58, "yes", fs=5.8, color=MUTED)

    # --------------------------------------------------------------- C flow
    process(ax, 9.10, 6.55, 3.60, 0.42, "[M3] stage 3: exact assignment (DP + HU)", ORANGE_D, fs=6.2)
    process(ax, 9.10, 5.78, 3.60, 0.42, "seam accounting: Z = Σ internal + Σ connection", ORANGE_D, fs=6.3)
    process(ax, 9.10, 5.01, 3.60, 0.42, "verify: feasibility / exact cost / LB", ORANGE_D, fs=6.5)
    terminal(ax, 9.10, 4.55, 3.60, 0.30, "output: sequence + assignment + Z", WHITE, ORANGE_D, fs=6.3)

    arrow(ax, (10.90, 6.55), (10.90, 6.20))
    arrow(ax, (10.90, 5.78), (10.90, 5.43))
    arrow(ax, (10.90, 5.01), (10.90, 4.85))

    # ------------------------------------------------------------ method panels
    # P1 TCP coupling
    lane(ax, 0.25, 0.25, 3.85, 3.95, "A")
    text(ax, 0.45, 3.98, "M1  TCP coupling", fs=9.0, weight="bold", color=PURPLE_D)
    text(ax, 0.45, 3.75, "part frame T_i, cup frame O_j; planar pose", fs=5.8, color=MUTED)
    tcp_frames(ax, 0.75, 2.55)
    text(ax, 1.60, 2.92, r"$X_{ij}=T_i\circ O_j^{-1}$", fs=7.6, weight="bold")
    text(ax, 0.50, 1.95, r"$x=p_i-R(\theta_i-\phi_j)c_j$", fs=6.2)
    text(ax, 0.50, 1.72, r"$\mathrm{yaw}=\theta_i-\phi_j$", fs=6.2)
    text(ax, 0.50, 1.42, "exact pose for every candidate;\nno surrogate collision model", fs=5.8, color=MUTED)

    # P2 block order + orientation
    lane(ax, 4.25, 0.25, 4.30, 3.95, "B")
    text(ax, 4.45, 3.98, "M2  Block order + orientation", fs=9.0, weight="bold", color=BLUE_D)
    text(ax, 4.45, 3.75, "global island = π; local decode = o_k, s_k", fs=5.8, color=MUTED)
    strip(ax, 4.50, 3.20, 3.75, 0.28, ["π₁", "π₂", "π₃", "π₄", "π₅"], ["#B8D8F0", "#F6C9A8", "#CBE6C9", "#E7D3F1", "#F5E6A8"])
    text(ax, 4.50, 3.06, "block order (island)", fs=5.6, color=MUTED)
    strip(ax, 4.50, 2.52, 3.75, 0.25, ["o₁", "o₂", "o₃", "o₄", "o₅"], ["#DCEEF9", "#FBE3D2", "#DFF0DF", "#F0E2F7", "#FBF1C7"])
    text(ax, 4.50, 2.38, "inner order per block", fs=5.6, color=MUTED)
    text(ax, 4.50, 1.98, r"$s_k\in\{\mathrm{fwd},\mathrm{rev}\}$", fs=6.6, weight="bold")
    text(ax, 4.50, 1.72, "orientation DP; UCB / racing / halving", fs=6.0, color=MUTED)
    text(ax, 4.50, 1.38, "one exact objective: TCP path + seam", fs=5.8, color=MUTED)
    curve(ax, 6.45, 1.30, 1.70, 0.55)

    # P3 exact + seam
    lane(ax, 8.70, 0.25, 4.25, 3.95, "C")
    text(ax, 8.90, 3.98, "M3  Exact stage 3 + seam", fs=9.0, weight="bold", color=ORANGE_D)
    text(ax, 8.90, 3.75, "given segment → cup-group mapping, assignment is exact", fs=5.6, color=MUTED)
    matrix(ax, 9.05, 2.80, 1.05, 0.62)
    text(ax, 10.25, 3.10, "bitmask DP", fs=6.2, weight="bold")
    text(ax, 10.25, 2.88, r"$O(nm2^m)$", fs=6.0, color=MUTED)
    text(ax, 10.25, 2.62, "+ Hungarian", fs=6.2, weight="bold")
    text(ax, 10.25, 2.40, r"$O(K^3)$", fs=6.0, color=MUTED)
    text(ax, 9.05, 2.28, "internal cost is exact for fixed mapping", fs=5.6, color=MUTED)
    # seam bar
    box(ax, 9.05, 1.62, 2.55, 0.18, fc="#9DC3E6", ec="#2D6D9E", lw=0.5, z=5, radius=0.02)
    box(ax, 11.60, 1.62, 1.05, 0.18, fc="#F4B183", ec="#C47725", lw=0.5, z=5, radius=0.02)
    text(ax, 10.30, 1.71, "internal", fs=5.2, ha="center")
    text(ax, 12.12, 1.71, "seam", fs=5.0, ha="center")
    text(ax, 9.05, 1.98, r"$Z=\sum \mathrm{internal}+\sum \mathrm{connection}$", fs=6.8, weight="bold")
    text(ax, 9.05, 1.30, "stage 3 minimises internal only;\nthe gap to Z is exactly the seam sum", fs=5.8, color=MUTED)
    text(ax, 9.05, 0.78, "verify feasibility, exact cost, lower bound", fs=5.8, color=MUTED)

    text(
        ax,
        0.35,
        0.02,
        "The flowchart is the algorithm; the three bottom panels expand the method at the points marked M1–M3.",
        fs=6.2,
        color=MUTED,
    )

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_method_flowchart.pdf")
    fig.savefig(OUT / "fig_method_flowchart.png", dpi=300)
    plt.close(fig)
    print(f"written: {OUT / 'fig_method_flowchart.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
