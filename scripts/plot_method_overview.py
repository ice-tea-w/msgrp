"""Method / pipeline overview for MSGRP + BOIS.

Designed to look like a paper architecture figure (three stage panels, a main
data flow, and three mechanism zoom-ins) rather than a plain flowchart.

Usage::

    python scripts/plot_method_overview.py
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle, Circle  # noqa: E402
import numpy as np  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = _REPO_ROOT / "results" / "paper"

# Canvas in "layout units"; 13.2 x 8.8 keeps 3 columns + 3 zoom panels.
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
GREY = "#F5F5F5"
GREY_D = "#777777"
WHITE = "#FFFFFF"

STAGE_FILL = {"A": PURPLE, "B": BLUE, "C": ORANGE}
STAGE_EDGE = {"A": PURPLE_D, "B": BLUE_D, "C": ORANGE_D}


def ieee_style() -> None:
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


def rounded(ax, x, y, w, h, fc, ec, lw=1.0, ls="-", alpha=1.0, z=2, radius=0.08):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        alpha=alpha,
        zorder=z,
    )
    ax.add_patch(patch)
    return patch


def label(ax, x, y, text, fs=8, color=INK, weight="normal", ha="left", va="center", **kw):
    kw.setdefault("zorder", 8)
    ax.text(x, y, text, fontsize=fs, color=color, fontweight=weight, ha=ha, va=va, **kw)


def card(ax, x, y, w, h, title, body, fc, ec, title_fs=8.2, body_fs=6.7, ls="-", z=3):
    rounded(ax, x, y, w, h, fc=fc, ec=ec, lw=0.9, ls=ls, z=z)
    label(ax, x + 0.12, y + h - 0.22, title, fs=title_fs, weight="bold", color=INK)
    if body:
        ax.text(
            x + 0.12,
            y + h - 0.47,
            body,
            fontsize=body_fs,
            color=MUTED,
            ha="left",
            va="top",
            linespacing=1.28,
            zorder=7,
        )


def arrow(ax, start, end, color=ARR, lw=1.1, style="-|>", rad=0.0, z=6):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle=style,
        mutation_scale=10,
        linewidth=lw,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=0,
        shrinkB=0,
        zorder=z,
    )
    ax.add_patch(patch)
    return patch


def elbow(ax, pts: Sequence[tuple[float, float]], color=ARR, lw=1.1):
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, linewidth=lw, zorder=6)
    # last segment with arrow head
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw)


def header(ax, x, y, w, h, idx, title, subtitle, key):
    rounded(ax, x, y, w, h, fc=WHITE, ec=STAGE_EDGE[key], lw=1.2, z=4)
    label(ax, x + 0.18, y + h / 2, f"{idx}", fs=15, weight="bold", color=STAGE_EDGE[key])
    label(ax, x + 0.62, y + h / 2 + 0.13, title, fs=10, weight="bold", color=STAGE_EDGE[key])
    label(ax, x + 0.62, y + h / 2 - 0.19, subtitle, fs=6.6, color=MUTED)


def group(ax, x, y, w, h, key):
    rounded(
        ax,
        x,
        y,
        w,
        h,
        fc=STAGE_FILL[key],
        ec=STAGE_EDGE[key],
        lw=0.9,
        ls=(0, (4, 3)),
        alpha=0.55,
        z=1,
        radius=0.12,
    )


def pcb_mini(ax, x, y, w, h):
    rounded(ax, x, y, w, h, fc="#CFE8D8", ec="#2F6B45", lw=0.7, z=4, radius=0.04)
    # copper traces
    for offset in (0.16, 0.30, 0.44):
        ax.plot([x + 0.06, x + w - 0.06], [y + offset, y + offset + 0.04], color="#6AAE86", lw=0.6, zorder=5)
    rng = np.random.default_rng(3)
    for _ in range(16):
        cx = x + 0.08 + rng.random() * (w - 0.16)
        cy = y + 0.08 + rng.random() * (h - 0.16)
        ax.add_patch(Circle((cx, cy), 0.018, facecolor="#1F4E33", edgecolor="none", zorder=6))
    label(ax, x + w / 2, y - 0.12, "PCB + parts", fs=5.8, color=MUTED, ha="center", va="top")


def cup_mini(ax, x, y, w, h):
    rows, cols = 3, 4
    for r in range(rows):
        for c in range(cols):
            cx = x + (c + 0.5) * w / cols
            cy = y + (r + 0.5) * h / rows
            ax.add_patch(Circle((cx, cy), 0.045, facecolor="#FFFFFF", edgecolor="#2D6D9E", lw=0.7, zorder=5))
    label(ax, x + w / 2, y - 0.12, "cup grid", fs=5.8, color=MUTED, ha="center", va="top")


def block_strip(ax, x, y, w, h, labels, colors, fs=5.4):
    n = len(labels)
    gap = 0.02
    bw = (w - gap * (n - 1)) / n
    for i, (lab, col) in enumerate(zip(labels, colors)):
        bx = x + i * (bw + gap)
        rounded(ax, bx, y, bw, h, fc=col, ec="#444444", lw=0.5, z=4, radius=0.03)
        label(ax, bx + bw / 2, y + h / 2, lab, fs=fs, ha="center", color=INK)


def matrix_mini(ax, x, y, w, h):
    rows, cols = 4, 4
    rng = np.random.default_rng(7)
    vals = rng.random((rows, cols))
    for r in range(rows):
        for c in range(cols):
            v = vals[r, c]
            color = plt.cm.Blues(0.25 + 0.65 * v)
            ax.add_patch(
                Rectangle(
                    (x + c * w / cols, y + (rows - 1 - r) * h / rows),
                    w / cols,
                    h / rows,
                    facecolor=color,
                    edgecolor="white",
                    linewidth=0.5,
                    zorder=4,
                )
            )
    label(ax, x + w / 2, y - 0.13, "parts × cups", fs=5.6, color=MUTED, ha="center", va="top")


def curve_mini(ax, x, y, w, h):
    xs = np.linspace(0, 1, 80)
    ys = 0.9 - 0.55 * (1 - np.exp(-3.2 * xs)) + 0.035 * np.sin(8 * xs)
    ax.plot(x + xs * w, y + ys * h, color=BLUE_D, lw=1.1, zorder=5)
    ax.plot([x, x + w], [y, y], color="#AAAAAA", lw=0.4, zorder=4)
    ax.plot([x, x], [y, y + h], color="#AAAAAA", lw=0.4, zorder=4)
    label(ax, x + w / 2, y - 0.13, "anytime best", fs=5.6, color=MUTED, ha="center", va="top")


def bar_mini(ax, x, y, w, h):
    internal = 0.72
    seam = 0.28
    rounded(ax, x, y, w * internal, h, fc="#9DC3E6", ec="#2D6D9E", lw=0.5, z=4, radius=0.02)
    rounded(ax, x + w * internal, y, w * seam, h, fc="#F4B183", ec="#C47725", lw=0.5, z=4, radius=0.02)
    label(ax, x + w * internal / 2, y + h / 2, "internal", fs=5.2, ha="center")
    label(ax, x + w * (internal + seam / 2), y + h / 2, "seam", fs=5.0, ha="center")
    label(ax, x + w / 2, y - 0.13, "Z decomposition", fs=5.6, color=MUTED, ha="center", va="top")


def main() -> int:
    ieee_style()
    fig = plt.figure(figsize=(13.2, 8.8))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # ------------------------------------------------------------------ title
    label(ax, 0.35, 8.55, "MSGRP / BOIS: method and data flow", fs=13.5, weight="bold")
    label(
        ax,
        0.35,
        8.27,
        "one-pass regime: K segments ↔ K cup groups, no home return; every candidate is scored by the exact evaluator",
        fs=7.0,
        color=MUTED,
    )

    # ------------------------------------------------------- three stage groups
    # A
    group(ax, 0.25, 4.45, 3.85, 3.65, "A")
    header(ax, 0.35, 7.58, 3.65, 0.44, "1", "Instance & decomposition", "parts, cups, TCP, segments", "A")
    card(
        ax,
        0.40,
        6.28,
        3.55,
        1.12,
        "Input",
        "parts P, cups C\nforbidden pairs, TCP frames",
        WHITE,
        STAGE_EDGE["A"],
    )
    pcb_mini(ax, 2.30, 6.55, 0.68, 0.52)
    cup_mini(ax, 3.16, 6.55, 0.50, 0.52)
    card(
        ax,
        0.40,
        4.68,
        3.55,
        1.42,
        "Cluster → segments → block order",
        "cluster_blocks (spatial) gives K segments\nπ = (π₁, …, π_K): order of segments\no_k: inner order inside segment k",
        WHITE,
        STAGE_EDGE["A"],
    )
    block_strip(
        ax,
        0.55,
        4.86,
        3.25,
        0.30,
        ["π₁", "π₂", "π₃", "π₄", "π₅"],
        ["#B8D8F0", "#F6C9A8", "#CBE6C9", "#E7D3F1", "#F5E6A8"],
    )

    # B
    group(ax, 4.25, 4.45, 4.30, 3.65, "B")
    header(ax, 4.35, 7.58, 4.10, 0.44, "2", "BOIS: block-order island search", "island = π; individual = inner orders", "B")
    card(
        ax,
        4.40,
        6.28,
        4.00,
        1.12,
        "Islands over π",
        "one island = one block order π\nUCB / racing / successive halving\ncrossover & mutation on π",
        WHITE,
        STAGE_EDGE["B"],
    )
    curve_mini(ax, 6.55, 6.45, 1.65, 0.66)
    card(
        ax,
        4.40,
        4.68,
        4.00,
        1.42,
        "Decode: inner orders + orientation",
        "orientation DP: $s_k \\in \\{\\mathrm{fwd},\\mathrm{rev}\\}$\ninner order o_k per segment\nseam-aware objective, exact evaluation",
        WHITE,
        STAGE_EDGE["B"],
    )
    block_strip(
        ax,
        4.55,
        4.86,
        3.65,
        0.30,
        ["o₁", "o₂", "o₃", "o₄", "o₅"],
        ["#B8D8F0", "#F6C9A8", "#CBE6C9", "#E7D3F1", "#F5E6A8"],
    )

    # C
    group(ax, 8.70, 4.45, 4.25, 3.65, "C")
    header(ax, 8.80, 7.58, 4.05, 0.44, "3", "Exact assignment & accounting", "stage 3 exact; seam identity", "C")
    card(
        ax,
        8.85,
        6.28,
        3.95,
        1.12,
        "Stage 3: exact assignment",
        "bitmask DP: O(n m 2^m)\nHungarian: O(K³)\ninternal cost exact for fixed segments",
        WHITE,
        STAGE_EDGE["C"],
    )
    matrix_mini(ax, 11.55, 6.42, 0.90, 0.58)
    card(
        ax,
        8.85,
        4.68,
        3.95,
        1.42,
        "Seam + verification",
        "Z = Σ internal + Σ connection\nexact cost / feasibility / lower bound\noutput: Z, sequence, assignment",
        WHITE,
        STAGE_EDGE["C"],
    )
    bar_mini(ax, 9.05, 4.88, 3.50, 0.18)

    # -------------------------------------------------------------- main flow
    # A1 -> A2
    arrow(ax, (2.17, 6.28), (2.17, 6.10))
    # A2 -> B1 (elbow through the gap)
    elbow(ax, [(3.95, 5.39), (4.15, 5.39), (4.15, 6.84), (4.40, 6.84)])
    # B1 -> B2
    arrow(ax, (6.40, 6.28), (6.40, 6.10))
    # B2 -> C1
    elbow(ax, [(8.40, 5.39), (8.60, 5.39), (8.60, 6.84), (8.85, 6.84)])
    # C1 -> C2
    arrow(ax, (10.82, 6.28), (10.82, 6.10))

    # arrows are self-explanatory; keep the gaps clean

    # ------------------------------------------------------------ zoom panels
    # P1: TCP coupling
    group(ax, 0.25, 0.25, 3.85, 3.95, "A")
    label(ax, 0.45, 3.98, "A.  TCP coupling", fs=9.5, weight="bold", color=PURPLE_D)
    label(ax, 0.45, 3.74, "each part has a tool frame; each cup has an object frame", fs=6.2, color=MUTED)

    # two frames + transform
    fx, fy = 0.75, 2.30
    ax.annotate("", xy=(fx + 1.10, fy), xytext=(fx, fy), arrowprops=dict(arrowstyle="->", lw=0.8, color=INK))
    ax.annotate("", xy=(fx, fy + 0.85), xytext=(fx, fy), arrowprops=dict(arrowstyle="->", lw=0.8, color=INK))
    label(ax, fx + 0.95, fy - 0.15, "x", fs=6.5)
    label(ax, fx - 0.12, fy + 0.78, "y", fs=6.5)
    ax.add_patch(Circle((fx + 0.55, fy + 0.35), 0.06, facecolor="#B8D8F0", edgecolor=BLUE_D, lw=0.8, zorder=5))
    label(ax, fx + 0.55, fy + 0.35, "Tᵢ", fs=5.6, ha="center", va="center")

    gx, gy = 2.35, 2.30
    ax.annotate("", xy=(gx + 0.95, gy + 0.20), xytext=(gx, gy), arrowprops=dict(arrowstyle="->", lw=0.8, color=INK))
    ax.annotate("", xy=(gx - 0.15, gy + 0.85), xytext=(gx, gy), arrowprops=dict(arrowstyle="->", lw=0.8, color=INK))
    label(ax, gx + 0.80, gy + 0.05, "u", fs=6.5)
    label(ax, gx - 0.30, gy + 0.75, "v", fs=6.5)
    ax.add_patch(Circle((gx + 0.30, gy + 0.30), 0.06, facecolor="#F6C9A8", edgecolor=ORANGE_D, lw=0.8, zorder=5))
    label(ax, gx + 0.30, gy + 0.30, "Oⱼ", fs=5.6, ha="center", va="center")

    arrow(ax, (1.95, 2.65), (2.22, 2.65), color=ORANGE_D, lw=1.0)
    label(ax, 1.70, 2.78, r"$X_{ij}=T_i\circ O_j^{-1}$", fs=8.0, weight="bold")
    label(ax, 0.50, 1.65, r"$x=p_i-R(\theta_i-\phi_j)c_j$", fs=6.6)
    label(ax, 0.50, 1.40, r"$\mathrm{yaw}=\theta_i-\phi_j$", fs=6.6)
    label(ax, 0.50, 1.00, "TCP pose is computed exactly;\nno surrogate collision model.", fs=6.0, color=MUTED)
    for i, (name, value) in enumerate((("x", "p_x"), ("y", "p_y"), ("yaw", "θ"))):
        bx = 0.55 + i * 0.72
        rounded(ax, bx, 0.42, 0.62, 0.30, fc=WHITE, ec=PURPLE_D, lw=0.6, z=4, radius=0.03)
        label(ax, bx + 0.31, 0.57, name, fs=5.8, ha="center", weight="bold")
        label(ax, bx + 0.31, 0.43, value, fs=5.2, ha="center", color=MUTED)
    label(ax, 2.72, 0.57, "planar pose", fs=5.8, color=MUTED)

    # P2: BOIS mechanics
    group(ax, 4.25, 0.25, 4.30, 3.95, "B")
    label(ax, 4.45, 3.98, "B.  Island search", fs=9.5, weight="bold", color=BLUE_D)
    label(ax, 4.45, 3.74, "global layer: block order; local layer: inner orders", fs=6.2, color=MUTED)
    block_strip(
        ax,
        4.50,
        2.95,
        3.75,
        0.34,
        ["π₁", "π₂", "π₃", "π₄", "π₅"],
        ["#B8D8F0", "#F6C9A8", "#CBE6C9", "#E7D3F1", "#F5E6A8"],
    )
    label(ax, 4.50, 2.78, "island = one π; population explores different π", fs=6.0, color=MUTED)
    block_strip(
        ax,
        4.50,
        2.05,
        3.75,
        0.30,
        ["o₁", "o₂", "o₃", "o₄", "o₅"],
        ["#DCEEF9", "#FBE3D2", "#DFF0DF", "#F0E2F7", "#FBF1C7"],
    )
    label(ax, 4.50, 1.88, "individual = inner orders o_k + orientation s_k", fs=6.0, color=MUTED)
    label(ax, 4.50, 1.45, "UCB → racing → halving", fs=6.4, weight="bold", color=BLUE_D)
    label(ax, 4.50, 1.18, "promising π get more children;\ncheap π are pruned early.", fs=6.0, color=MUTED)
    label(ax, 4.50, 0.72, "one exact objective: TCP path + seam", fs=6.0, color=MUTED)

    # P3: stage 3 + seam
    group(ax, 8.70, 0.25, 4.25, 3.95, "C")
    label(ax, 8.90, 3.98, "C.  Stage-3 exact + seam", fs=9.5, weight="bold", color=ORANGE_D)
    label(ax, 8.90, 3.74, "given segments and cup groups, assignment is exact", fs=6.2, color=MUTED)
    matrix_mini(ax, 9.05, 2.70, 1.05, 0.66)
    label(ax, 10.30, 2.98, "bitmask DP", fs=6.4, weight="bold")
    label(ax, 10.30, 2.74, "O(n m 2^m)", fs=6.2, color=MUTED)
    label(ax, 10.30, 2.48, "+ Hungarian", fs=6.4, weight="bold")
    label(ax, 10.30, 2.24, "O(K³)", fs=6.2, color=MUTED)
    label(ax, 9.05, 2.12, "internal cost is exact for a fixed mapping", fs=6.0, color=MUTED)

    bar_mini(ax, 9.05, 1.48, 3.65, 0.20)
    label(ax, 9.05, 1.85, "Z = Σ internal + Σ connection", fs=7.2, weight="bold")
    label(ax, 9.05, 1.10, "stage 3 minimizes internal only;\nthe gap to Z is exactly the seam sum.", fs=6.0, color=MUTED)
    label(ax, 9.05, 0.62, "verify: feasibility, exact cost, lower bound", fs=6.0, color=MUTED)

    # footer
    label(
        ax,
        0.35,
        0.02,
        "All candidates are scored by the same exact evaluator; no learned surrogate, no post-hoc repair.",
        fs=6.4,
        color=MUTED,
    )

    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "fig_method_overview.pdf")
    fig.savefig(OUT / "fig_method_overview.png", dpi=300)
    plt.close(fig)
    print(f"written: {OUT / 'fig_method_overview.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
