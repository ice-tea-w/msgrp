"""叙事图：问题/TCP 耦合、BOIS 搜索空间。

这两张图不依赖新实验，直接用几何/示意图画出来；风格与
``scripts/paper_figures.py`` 一致（Times + STIX、8 pt、Type 42）。

用法::

    python scripts/paper_narrative_figures.py
    python scripts/paper_narrative_figures.py --fig problem search
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.transforms import Affine2D  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = _REPO_ROOT / "results" / "paper"

#: 与论文其它图一致的 Okabe–Ito 配色。
BLOCK_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]


def use_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.linewidth": 0.6,
            "grid.linewidth": 0.4,
            "lines.linewidth": 1.2,
            "lines.markersize": 3.5,
            "legend.frameon": False,
            "legend.handlelength": 2.2,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save(fig, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"  written: {OUT / (stem + '.pdf')}")


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    fc: str = "#f2f2f2",
    ec: str = "black",
    fontsize: float = 7.0,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=0.6,
        edgecolor=ec,
        facecolor=fc,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, zorder=3)
    return patch


def _arrow(ax, start, end, *, style="-|>", lw=0.8, color="black", ls="-", zorder=4):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=8,
            linewidth=lw,
            color=color,
            linestyle=ls,
            shrinkA=2,
            shrinkB=2,
            zorder=zorder,
        )
    )


def _part(ax, x, y, yaw_deg, *, color="#E69F00", w=0.62, h=0.34, zorder=3, alpha=1.0):
    """一个带朝向的零件（圆角矩形 + 朝向箭头）。"""
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.06",
        linewidth=0.7,
        edgecolor="black",
        facecolor=color,
        alpha=alpha,
        zorder=zorder,
    )
    patch.set_transform(Affine2D().rotate_deg_around(x, y, yaw_deg) + ax.transData)
    ax.add_patch(patch)
    rad = math.radians(yaw_deg)
    ax.annotate(
        "",
        xy=(x + 0.30 * math.cos(rad), y + 0.30 * math.sin(rad)),
        xytext=(x, y),
        arrowprops=dict(arrowstyle="-|>", lw=0.7, color="black", shrinkA=0, shrinkB=0),
        zorder=zorder + 1,
    )
    return patch


def _tool(ax, cx, cy, yaw_deg, *, alpha=1.0, highlight_cup=None, label=True):
    """多吸盘工具：横杆 + 3 个吸盘；TCP 在横杆中心。"""
    rad = math.radians(yaw_deg)
    ux, uy = math.cos(rad), math.sin(rad)
    vx, vy = -math.sin(rad), math.cos(rad)
    half = 1.55
    p1 = (cx - half * ux, cy - half * uy)
    p2 = (cx + half * ux, cy + half * uy)
    ax.plot(
        [p1[0], p2[0]],
        [p1[1], p2[1]],
        color="black",
        linewidth=4.0,
        solid_capstyle="round",
        alpha=alpha,
        zorder=2,
    )
    ax.plot(
        [p1[0], p2[0]],
        [p1[1], p2[1]],
        color="#bdbdbd",
        linewidth=2.4,
        solid_capstyle="round",
        alpha=alpha,
        zorder=3,
    )
    for index, offset in enumerate((-1.25, 0.0, 1.25)):
        px = cx + offset * ux
        py = cy + offset * uy
        is_hi = highlight_cup == index
        ax.add_patch(
            Circle(
                (px, py),
                0.17,
                facecolor="#0072B2" if is_hi else "white",
                edgecolor="black",
                linewidth=0.7,
                alpha=alpha,
                zorder=4,
            )
        )
        ax.add_patch(
            Circle(
                (px, py),
                0.17,
                facecolor="none",
                edgecolor="black",
                linewidth=0.7,
                alpha=alpha,
                zorder=5,
            )
        )
        if label:
            ax.text(
                px + 0.20 * vx,
                py + 0.20 * vy,
                f"$O_{index + 1}$",
                fontsize=6.5,
                ha="center",
                va="center",
                alpha=alpha,
                zorder=6,
            )
    # TCP 坐标轴
    ax.annotate(
        "",
        xy=(cx + 0.55, cy),
        xytext=(cx, cy),
        arrowprops=dict(arrowstyle="-|>", lw=0.7, color="black", shrinkA=0, shrinkB=0),
        alpha=alpha,
        zorder=6,
    )
    ax.annotate(
        "",
        xy=(cx, cy + 0.55),
        xytext=(cx, cy),
        arrowprops=dict(arrowstyle="-|>", lw=0.7, color="black", shrinkA=0, shrinkB=0),
        alpha=alpha,
        zorder=6,
    )
    ax.text(cx + 0.58, cy - 0.16, "$x_t$", fontsize=6, alpha=alpha)
    ax.text(cx + 0.10, cy + 0.56, "$y_t$", fontsize=6, alpha=alpha)
    ax.add_patch(Circle((cx, cy), 0.035, color="black", alpha=alpha, zorder=7))


def fig_problem() -> None:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.16, 3.05))

    # ---------------- (a) 物理场景 ----------------
    ax_a.set_xlim(0, 10)
    ax_a.set_ylim(0, 6)
    ax_a.set_aspect("equal")
    ax_a.axis("off")
    ax_a.add_patch(
        Rectangle((0.2, 0.2), 9.6, 5.6, facecolor="#fafafa", edgecolor="#d0d0d0", linewidth=0.6)
    )
    ax_a.text(0.35, 5.55, "(a) physical scene", fontsize=8, ha="left", va="top")

    positions = [
        (2.0, 2.0, 15),
        (1.4, 4.2, -25),
        (3.3, 1.4, 40),
        (5.0, 2.0, 25),
        (7.8, 4.0, -15),
        (7.4, 1.6, 70),
    ]
    for index, (x, y, yaw) in enumerate(positions):
        _part(ax_a, x, y, yaw, color="#E69F00" if index == 3 else "#d9d9d9")
    ax_a.text(5.0, 1.30, "$T_i=(p_i,\\theta_i)$", fontsize=6.5, ha="center")

    # 工具在 highlight part 上方；TCP 中心在 (5.0, 4.7)
    _tool(ax_a, 5.0, 4.7, 0, label=False)
    ax_a.text(5.0, 5.55, "multi-suction tool (TCP frame)", fontsize=6.8, ha="center")
    for index, (x, dx) in enumerate(((3.60, -0.28), (5.00, 0.30), (6.40, 0.28))):
        ax_a.text(
            x + dx,
            4.38,
            f"$O_{index + 1}$",
            fontsize=6.2,
            ha="left" if index == 1 else "center",
            va="top",
        )
    _arrow(ax_a, (5.0, 4.42), (5.0, 2.30), ls="--", lw=0.8)
    ax_a.text(5.55, 3.40, "grasp with cup $j$", fontsize=6.5, ha="left")

    # ---------------- (b) TCP 耦合 ----------------
    ax_b.set_xlim(0, 10)
    ax_b.set_ylim(0, 6)
    ax_b.set_aspect("equal")
    ax_b.axis("off")
    ax_b.text(0.35, 5.75, "(b) same part, two cups $\\rightarrow$ two TCP poses", fontsize=8, ha="left")

    p = (5.0, 3.1)
    yaw = 20.0
    _part(ax_b, p[0], p[1], yaw, color="#E69F00", w=0.72, h=0.38)
    ax_b.text(p[0], p[1] + 0.52, "$T_i$", fontsize=7, ha="center")

    # 零件上的同一个抓取点；O_j 是吸盘在工具坐标系中的偏移。
    ax_b.add_patch(
        Circle(p, 0.15, facecolor="#444444", edgecolor="black", linewidth=0.5, zorder=7)
    )
    rad = math.radians(yaw)
    ux, uy = math.cos(rad), math.sin(rad)
    for cup_index, offset, color, name in (
        (0, -1.25, "#0072B2", "$X_{i1}$"),
        (2, 1.25, "#CC79A7", "$X_{i3}$"),
    ):
        tx = p[0] - offset * ux
        ty = p[1] - offset * uy
        ax_b.plot([p[0], tx], [p[1], ty], ":", color=color, linewidth=1.0, zorder=1)
        ax_b.add_patch(Circle((tx, ty), 0.065, color=color, zorder=8))
        # TCP 坐标轴（只画箭头，避免小字拥挤）
        for dx, dy in ((0.38, 0.0), (0.0, 0.38)):
            ax_b.annotate(
                "",
                xy=(tx + dx, ty + dy),
                xytext=(tx, ty),
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color="black", shrinkA=0, shrinkB=0),
                zorder=7,
            )
        sign = 1.0 if cup_index == 0 else -1.0
        if cup_index == 0:
            label_xy = (tx + 0.38, ty + 0.40)
            ha = "left"
        else:
            label_xy = (tx - 0.55, ty - 0.05)
            ha = "right"
        ax_b.annotate(
            name,
            xy=(tx, ty),
            xytext=label_xy,
            fontsize=6.8,
            color=color,
            ha=ha,
            va="center",
            arrowprops=dict(arrowstyle="-", lw=0.5, color=color, shrinkA=0, shrinkB=2),
        )
        ax_b.text(
            (p[0] + tx) / 2 + (0.12 if cup_index == 0 else -0.08),
            (p[1] + ty) / 2 + (0.22 if cup_index == 0 else -0.45),
            f"$O_{cup_index + 1}$",
            fontsize=6.0,
            ha="center",
            color=color,
        )

    ax_b.annotate(
        "",
        xy=(p[0] - 1.25 * ux, p[1] - 1.25 * uy),
        xytext=(p[0] + 1.25 * ux, p[1] + 1.25 * uy),
        arrowprops=dict(arrowstyle="<->", lw=0.7, color="black", shrinkA=0, shrinkB=0),
        zorder=1,
    )
    ax_b.text(5.0, 1.45, "same part, different cup $\\Rightarrow$ different TCP", fontsize=6.5, ha="center")
    ax_b.text(
        5.0,
        0.65,
        "$X_{ij}=T_i\\circ O_j^{-1}$",
        fontsize=9,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#d0d0d0", linewidth=0.5),
    )

    fig.tight_layout()
    _save(fig, "fig_problem_coupling")


def _block_row(ax, x0, y, order, *, size=0.62, gap=0.18, label=True):
    for index, block in enumerate(order):
        x = x0 + index * (size + gap)
        ax.add_patch(
            FancyBboxPatch(
                (x, y - size / 2),
                size,
                size,
                boxstyle="round,pad=0.01,rounding_size=0.06",
                facecolor=BLOCK_COLORS[block % len(BLOCK_COLORS)],
                edgecolor="black",
                linewidth=0.6,
                alpha=0.9,
                zorder=2,
            )
        )
        ax.text(
            x + size / 2,
            y,
            str(block),
            ha="center",
            va="center",
            fontsize=7,
            color="white",
            zorder=3,
        )
        if index > 0:
            ax.annotate(
                "",
                xy=(x - 0.02, y),
                xytext=(x - gap + 0.02, y),
                arrowprops=dict(arrowstyle="-|>", lw=0.6, color="black"),
                zorder=1,
            )
    if label:
        ax.text(x0, y - 0.55, "$\\pi$", fontsize=8, ha="left")


def fig_search() -> None:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.16, 3.15))

    # ---------------- (a) 搜索空间 ----------------
    ax_a.set_xlim(0, 10)
    ax_a.set_ylim(0, 6)
    ax_a.axis("off")
    ax_a.text(0.2, 5.7, "(a) what is searched", fontsize=8, ha="left")
    ax_a.text(
        5.0,
        4.95,
        "$\\mathcal{S}=\\Pi\\times\\prod_{k=1}^{K} I_k$",
        fontsize=11,
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#f7f7f7", edgecolor="#d0d0d0", linewidth=0.5),
    )

    order = [2, 0, 3, 1, 4]
    _block_row(ax_a, 1.2, 3.55, order, size=0.55, gap=0.18)
    ax_a.text(1.2, 2.85, "block order $\\pi$ (island identity)", fontsize=6.8, ha="left")
    ax_a.text(
        1.2,
        2.35,
        "$\\#\\Pi=K!/2$ (v2);  default fixes first block: $(K{-}1)!/2$",
        fontsize=6.2,
        ha="left",
    )

    # 每个块的内层序：小圆点
    for index, block in enumerate(order):
        x = 1.2 + index * (0.55 + 0.18) + 0.275
        for j in range(4):
            ax_a.add_patch(
                Circle(
                    (x - 0.30 + 0.20 * j, 1.75),
                    0.045,
                    facecolor=BLOCK_COLORS[block % len(BLOCK_COLORS)],
                    edgecolor="none",
                    alpha=0.9,
                    zorder=2,
                )
            )
    ax_a.text(1.2, 1.25, "inner order $I_k$ (individual)", fontsize=6.8, ha="left")
    ax_a.text(
        1.2,
        0.55,
        "searched by BOIS: $\\pi$, $I_k$\nnot searched: cup assignment (exact DP + Hungarian)",
        fontsize=6.2,
        ha="left",
        va="bottom",
    )

    # ---------------- (b) 岛模型 ----------------
    ax_b.set_xlim(0, 10)
    ax_b.set_ylim(0, 6)
    ax_b.axis("off")
    ax_b.text(0.2, 5.7, "(b) how it is searched", fontsize=8, ha="left")

    island_orders = [[2, 0, 3, 1, 4], [0, 2, 3, 1, 4], [2, 3, 0, 4, 1]]
    for row, order in enumerate(island_orders):
        y = 4.55 - 1.25 * row
        ax_b.text(0.55, y, f"$\\pi_{row + 1}$", fontsize=7.5, ha="center", va="center")
        for index, block in enumerate(order):
            x = 1.15 + index * 0.50
            ax_b.add_patch(
                FancyBboxPatch(
                    (x, y - 0.20),
                    0.38,
                    0.40,
                    boxstyle="round,pad=0.005,rounding_size=0.04",
                    facecolor=BLOCK_COLORS[block % len(BLOCK_COLORS)],
                    edgecolor="black",
                    linewidth=0.5,
                    alpha=0.9,
                    zorder=2,
                )
            )
        for k in range(3):
            yy = y - 0.38 - 0.18 * k
            ax_b.plot([1.15, 3.85], [yy, yy], color="#777777", linewidth=0.7, alpha=0.7, zorder=1)
            for index, block in enumerate(order):
                x = 1.15 + index * 0.50 + 0.18
                ax_b.add_patch(
                    Circle(
                        (x, yy),
                        0.025,
                        facecolor=BLOCK_COLORS[block % len(BLOCK_COLORS)],
                        edgecolor="none",
                        alpha=0.8,
                    )
                )

    # 岛内变异 / 岛间迁移
    _arrow(ax_b, (4.0, 3.35), (4.0, 2.95), style="<|-|>", lw=0.7)
    ax_b.text(4.55, 3.15, "mutation\n(inner order)", fontsize=5.8, ha="left", va="center")
    _arrow(ax_b, (4.0, 2.45), (4.0, 2.05), style="<|-|>", lw=0.7)
    ax_b.text(4.55, 2.25, "sizing / racing", fontsize=5.8, ha="left", va="center")
    _arrow(ax_b, (0.95, 4.55), (0.95, 3.30), style="<|-|>", lw=0.7, color="#0072B2")
    ax_b.text(0.20, 3.95, "migration\n/ birth", fontsize=5.8, ha="left", va="center", color="#0072B2")

    ax_b.text(4.6, 4.85, "orientation DP on block boundaries", fontsize=6.0, ha="left")

    # 精确评估
    _box(
        ax_b,
        6.55,
        1.25,
        5.8,
        1.05,
        "exact evaluator: partition + order\n$\\rightarrow$ bitmask DP $\\rightarrow$ Hungarian $\\rightarrow Z$",
        fc="#f7f7f7",
        fontsize=6.3,
    )
    _arrow(ax_b, (6.55, 1.80), (4.6, 1.80), style="-|>", lw=0.7)
    ax_b.text(5.2, 1.95, "evaluate each candidate", fontsize=5.8, ha="center")

    fig.tight_layout()
    _save(fig, "fig_search_space")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="叙事图：问题/耦合与搜索空间")
    parser.add_argument(
        "--fig",
        nargs="+",
        default=["problem", "search"],
        choices=["problem", "search"],
    )
    args = parser.parse_args(argv)

    use_ieee_style()
    OUT.mkdir(parents=True, exist_ok=True)
    if "problem" in args.fig:
        print("fig problem")
        fig_problem()
    if "search" in args.fig:
        print("fig search")
        fig_search()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
