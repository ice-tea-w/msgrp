"""IEEE 期刊（T-ASE / RA-L）图表：收敛、箱线、CD、运行时、实例轨迹、架构图。

数据来源
--------
* ``results/baselines/one_pass_*/combined.json``：主对比（10 seeds，exact_cost）；
* ``results/paper/convergence_k10.json``：``scripts/collect_convergence.py`` 采的
  anytime 曲线；
* ``data/one_pass_100_k10.json`` + ``results/v2_8x5_2k.solution.json``：实例轨迹；
* ``data/one_pass_60.json`` + ``results/run/search.solution.json``：接缝分解示意图。

输出
----
``results/paper/fig1_convergence.pdf|png`` … ``fig7_seam_concept.pdf|png``，
以及同名 ``.csv``（每张图的数据点）。

用法::

    python scripts/paper_figures.py --fig all
    python scripts/paper_figures.py --fig convergence box cd runtime
    python scripts/paper_figures.py --combined results/baselines/one_pass_60/combined.json \\
        --budget 5000 --fig box cd runtime
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from scipy.stats import chi2, friedmanchisquare, rankdata  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

OUT = _REPO_ROOT / "results" / "paper"

#: Okabe–Ito 色盲友好配色。
COLORS = {
    "V2": "#0072B2",
    "SA": "#D55E00",
    "GA": "#009E73",
    "ACO": "#CC79A7",
    "ABC": "#E69F00",
    "NN": "#56B4E9",
}
LABELS = {
    "V2": "BOIS (ours)",
    "SA": "SA",
    "GA": "GA",
    "ACO": "ACO",
    "ABC": "ABC",
    "NN": "NN",
}
ORDER = ["V2", "SA", "GA", "ACO", "ABC", "NN"]

#: Nemenyi 双尾 5% 临界值 q_alpha（k = 2..10）。
Q_ALPHA = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


# --------------------------------------------------------------------------- #
# 样式与工具
# --------------------------------------------------------------------------- #
def use_ieee_style() -> None:
    """IEEE 单栏/双栏通用样式：Times + STIX、8 pt、细线、嵌入字体。"""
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


def _write_csv(name: str, header: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _load(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _budget_rows(payload: Dict[str, Any], budget: str) -> List[Dict[str, Any]]:
    return payload.get("budgets", {}).get(str(budget), [])


def _row_map(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(row.get("arm")): row for row in rows}


def _arm_values(row: Optional[Dict[str, Any]]) -> List[float]:
    if not row:
        return []
    out: List[float] = []
    for run in row.get("runs", []):
        value = run.get("exact_cost")
        if value is None:
            value = run.get("cost")
        if value is not None:
            out.append(float(value))
    return out


def _arms_present(rows: Sequence[Dict[str, Any]]) -> List[str]:
    names = {str(row.get("arm")) for row in rows}
    return [arm for arm in ORDER if arm in names]


# --------------------------------------------------------------------------- #
# 图 1：收敛曲线
# --------------------------------------------------------------------------- #
def _interp_history(history: Sequence[Sequence[float]], grid: np.ndarray) -> np.ndarray:
    xs = np.asarray([point[0] for point in history], dtype=float)
    ys = np.asarray([point[1] for point in history], dtype=float)
    # 先按评估次数取"台阶"上的最优，再线性插值
    order = np.argsort(xs, kind="stable")
    xs, ys = xs[order], ys[order]
    unique_x, unique_y = [], []
    for x, y in zip(xs, ys):
        if unique_x and x <= unique_x[-1]:
            unique_y[-1] = min(unique_y[-1], y)
        else:
            unique_x.append(x)
            unique_y.append(y)
    return np.interp(grid, np.asarray(unique_x), np.asarray(unique_y))


def fig_convergence(path: Path, budget: int) -> None:
    payload = _load(path)
    grid = np.linspace(1, budget, 240)
    fig, ax = plt.subplots(figsize=(7.16, 3.0))
    conv_order = [
        "V2",
        "SA",
        "GA",
        "ACO",
        "ABC",
        "DUTTA",
        "TONG",
        "HGA",
        "VRDABC",
        "AEDGA",
    ]
    conv_colors = {
        "V2": COLORS["V2"],
        "SA": COLORS["SA"],
        "GA": COLORS["GA"],
        "ACO": COLORS["ACO"],
        "ABC": COLORS["ABC"],
        "DUTTA": "#E7298A",
        "TONG": "#666666",
        "HGA": "#A6761D",
        "VRDABC": "#56B4E9",
        "AEDGA": "#7570B3",
    }
    conv_labels = {
        "V2": "BOIS (ours)",
        "SA": "SA",
        "GA": "GA",
        "ACO": "ACO",
        "ABC": "ABC",
        "DUTTA": "DUTTA",
        "TONG": "TONG",
        "HGA": "HGA",
        "VRDABC": "VRDABC",
        "AEDGA": "AEDGA",
    }
    rows = []
    for arm in [a for a in conv_order if a in payload.get("arms", {})]:
        runs = [entry["history"] for entry in payload["arms"][arm].values()]
        curves = np.vstack([_interp_history(history, grid) for history in runs])
        mean = curves.mean(axis=0)
        low = curves.min(axis=0)
        high = curves.max(axis=0)
        is_literature = arm in {"DUTTA", "TONG", "HGA", "VRDABC", "AEDGA"}
        ax.plot(
            grid,
            mean,
            color=conv_colors[arm],
            label=conv_labels[arm],
            linewidth=1.05,
            linestyle="--" if is_literature else "-",
        )
        ax.fill_between(grid, low, high, color=conv_colors[arm], alpha=0.07, linewidth=0)
        rows.append((arm, float(mean[0]), float(mean[-1])))
    ax.set_xlabel("Number of exact evaluations")
    ax.set_ylabel("Best exact cost")
    ax.set_xlim(1, budget)
    ax.grid(alpha=0.25)
    ax.legend(
        loc="upper right",
        ncol=2,
        fontsize=6.0,
        frameon=False,
        columnspacing=1.0,
        handlelength=2.0,
    )
    _save(fig, "fig1_convergence")
    _write_csv("fig1_convergence.csv", ["arm", "mean_at_1", "mean_at_end"], rows)


# --------------------------------------------------------------------------- #
# 图 2：箱线图
# --------------------------------------------------------------------------- #
def fig_box(payload: Dict[str, Any], budget: str) -> None:
    rows = _budget_rows(payload, budget)
    arms = _arms_present(rows)
    mapping = _row_map(rows)
    data = [_arm_values(mapping[arm]) for arm in arms]
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    box = ax.boxplot(
        data,
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 0.9},
        whiskerprops={"linewidth": 0.7},
        capprops={"linewidth": 0.7},
        boxprops={"linewidth": 0.7},
    )
    rng = np.random.default_rng(0)
    for index, (arm, values) in enumerate(zip(arms, data)):
        box["boxes"][index].set_facecolor(COLORS[arm])
        box["boxes"][index].set_alpha(0.35)
        jitter = rng.uniform(-0.12, 0.12, size=len(values))
        ax.scatter(
            np.full(len(values), index + 1) + jitter,
            values,
            s=10,
            color=COLORS[arm],
            zorder=3,
            linewidths=0,
        )
    ax.set_xticklabels([LABELS[arm] for arm in arms])
    ax.set_ylabel("Exact cost")
    ax.grid(axis="y", alpha=0.25)
    _save(fig, f"fig2_box_{budget}")
    _write_csv(
        f"fig2_box_{budget}.csv",
        ["arm", "seed_index", "exact_cost"],
        [(arm, i, value) for arm in arms for i, value in enumerate(_arm_values(mapping[arm]))],
    )


# --------------------------------------------------------------------------- #
# 图 3：CD 图（Friedman + Nemenyi）
# --------------------------------------------------------------------------- #
def _cd_diagram(avg_ranks: Dict[str, float], cd: float, pvalue: float, title: str) -> plt.Figure:
    n = len(avg_ranks)
    lo = math.floor(min(avg_ranks.values()))
    hi = math.ceil(max(avg_ranks.values()))
    fig, ax = plt.subplots(figsize=(3.5, 2.35))
    ax.set_xlim(lo - 0.5, hi + 2.1)
    ax.set_ylim(-1.05, 1.15)
    ax.axis("off")

    axis_y = 0.42
    ax.plot([lo, hi], [axis_y, axis_y], color="black", linewidth=0.8, zorder=1)
    for tick in range(lo, hi + 1):
        ax.plot([tick, tick], [axis_y - 0.04, axis_y + 0.04], color="black", linewidth=0.6)
        ax.text(tick, axis_y - 0.11, str(tick), ha="center", va="top", fontsize=7)

    # CD 标尺（轴上方）
    cd_y = axis_y + 0.52
    ax.plot([lo, lo + cd], [cd_y, cd_y], color="black", linewidth=1.4)
    ax.plot([lo, lo], [cd_y - 0.04, cd_y + 0.04], color="black", linewidth=0.8)
    ax.plot([lo + cd, lo + cd], [cd_y - 0.04, cd_y + 0.04], color="black", linewidth=0.8)
    ax.text(lo, cd_y + 0.07, f"CD = {cd:.2f}", ha="left", va="bottom", fontsize=7)

    items = sorted(avg_ranks.items(), key=lambda item: item[1])

    # Nemenyi：rank 差 <= CD 的算法不显著不同。取“极大的连续组”，
    # 每组画一条横条；横条跨越的算法两两不显著。
    raw_groups: List[Tuple[int, int]] = []
    for i in range(len(items)):
        j = i
        while j + 1 < len(items) and items[j + 1][1] - items[i][1] <= cd + 1e-9:
            j += 1
        if j > i:
            raw_groups.append((i, j))
    groups: List[Tuple[int, int]] = []
    for group in raw_groups:
        if not any(
            other != group and other[0] <= group[0] and group[1] <= other[1]
            for other in raw_groups
        ):
            groups.append(group)

    for level, (i, j) in enumerate(groups):
        y = axis_y + 0.13 + 0.105 * level
        x1, x2 = items[i][1], items[j][1]
        ax.plot([x1, x2], [y, y], color="black", linewidth=2.0, solid_capstyle="butt", zorder=4)
        ax.plot([x1, x1], [y - 0.025, y + 0.025], color="black", linewidth=0.8)
        ax.plot([x2, x2], [y - 0.025, y + 0.025], color="black", linewidth=0.8)

    # 每个算法一行，放在轴下方；横条给出“不显著组”
    for index, (arm, rank) in enumerate(items):
        y = axis_y - 0.36 - 0.16 * index
        ax.plot([rank, hi + 0.55], [y, y], color=COLORS[arm], linewidth=1.0, zorder=2)
        ax.plot(rank, y, "o", color=COLORS[arm], markersize=4, zorder=3)
        ax.text(hi + 0.62, y, LABELS.get(arm, arm), va="center", fontsize=7)
        ax.text(rank - 0.08, y, f"{rank:.1f}", ha="right", va="center", fontsize=6.5)

    ax.text(
        lo - 0.35,
        -0.98,
        "bars: not significantly different (Nemenyi, $\\alpha=0.05$)",
        ha="left",
        va="bottom",
        fontsize=5.8,
    )
    ax.set_title(f"{title} (Friedman p = {pvalue:.2g})", fontsize=8)
    return fig


def fig_cd(payload: Dict[str, Any], budget: str) -> None:
    rows = _budget_rows(payload, budget)
    arms = _arms_present(rows)
    mapping = _row_map(rows)
    values = np.asarray([_arm_values(mapping[arm]) for arm in arms], dtype=float)  # (k, N)
    if values.shape[0] < 3 or values.shape[1] < 3:
        print("  skip CD: 需要至少 3 个算法、3 个种子")
        return
    ranks = np.vstack([rankdata(column) for column in values.T])  # (N, k)
    avg = {arm: float(ranks[:, index].mean()) for index, arm in enumerate(arms)}
    statistic, pvalue = friedmanchisquare(*values)
    k, n = values.shape
    cd = Q_ALPHA[k] * math.sqrt(k * (k + 1) / (6.0 * n))
    fig = _cd_diagram(avg, cd, float(pvalue), f"Nemenyi CD, {budget} evals, N={n}")
    _save(fig, f"fig3_cd_{budget}")
    _write_csv(
        f"fig3_cd_{budget}.csv",
        ["arm", "average_rank", "cd", "friedman_stat", "p_value"],
        [(arm, avg[arm], cd, float(statistic), float(pvalue)) for arm in arms],
    )


# --------------------------------------------------------------------------- #
# 图 4：运行时
# --------------------------------------------------------------------------- #
def fig_runtime(payload: Dict[str, Any], budget: str) -> None:
    rows = _budget_rows(payload, budget)
    arms = _arms_present(rows)
    mapping = _row_map(rows)
    seconds = []
    evals = []
    for arm in arms:
        row = mapping[arm]
        runs = row.get("runs", [])
        seconds.append(float(row.get("mean_seconds") or np.mean([r["elapsed_sec"] for r in runs])))
        evals.append(float(row.get("mean_evals") or np.mean([r["evaluations"] for r in runs])))

    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    positions = np.arange(len(arms))
    bars = ax.bar(positions, seconds, color=[COLORS[a] for a in arms], width=0.6, alpha=0.85)
    ax.set_yscale("log")
    ax.set_xticks(positions)
    ax.set_xticklabels([LABELS[a] for a in arms])
    ax.set_ylabel("Wall-clock time (s, log)")
    ax.grid(axis="y", alpha=0.25, which="both")
    for bar, sec, ev in zip(bars, seconds, evals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            sec * 1.15,
            f"{ev:.0f} evals",
            ha="center",
            va="bottom",
            fontsize=6.5,
            rotation=0,
        )
    _save(fig, f"fig4_runtime_{budget}")
    _write_csv(
        f"fig4_runtime_{budget}.csv",
        ["arm", "mean_seconds", "mean_evals", "evals_per_sec"],
        [(a, s, e, e / s if s else None) for a, s, e in zip(arms, seconds, evals)],
    )


# --------------------------------------------------------------------------- #
# 图 5：实例轨迹（no_home 连续链）
# --------------------------------------------------------------------------- #
def _solution_paths(instance, solution):
    """返回每个 round 的 TCP 平面轨迹，供轨迹图/接缝图共用。"""
    from msgrp.core.cost_models import COST_MODELS
    from msgrp.evaluation.pipeline import Evaluator

    evaluator = Evaluator(
        instance,
        COST_MODELS.build(getattr(solution, "cost_model", "euclidean") or "euclidean"),
        regime=getattr(solution, "regime", "no_home"),
    )
    paths = []
    for round_solution in solution.rounds:
        positions, yaws = evaluator.round_positions(
            round_solution.part_ids, round_solution.cup_ids
        )
        paths.append(
            {
                "round": round_solution,
                "xy": np.asarray(positions)[:, :2],
                "yaw": np.asarray(yaws).reshape(-1),
            }
        )
    return evaluator, paths


def _seam_cost(evaluator, previous, current) -> float:
    value = evaluator.cost_model.step(
        previous["xy"][-1],
        previous["yaw"][-1],
        current["xy"][0],
        current["yaw"][0],
    )
    return float(np.asarray(value).reshape(-1)[0])


def fig_instance(instance_path: Path, solution_path: Path) -> None:
    from msgrp.core.solution import Solution
    from msgrp.data.io import load_instance

    instance = load_instance(str(instance_path))
    solution = Solution.from_dict(_load(solution_path))
    evaluator, paths = _solution_paths(instance, solution)
    cmap = plt.get_cmap("tab10")

    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    # 只画 TCP 空间：零件空间与 TCP 空间差一个吸盘偏移，混画会误导。
    # 零件空间见 fig7 的左面板。
    seam_total = 0.0
    seams = []
    previous = None
    for index, path in enumerate(paths):
        color = cmap(index % 10)
        xy = path["xy"]
        ax.plot(xy[:, 0], xy[:, 1], "-", color=color, linewidth=0.9, alpha=0.9, zorder=2)
        ax.scatter(xy[:, 0], xy[:, 1], s=9, color=color, zorder=3)
        if previous is not None:
            cost = _seam_cost(evaluator, previous, path)
            seam_total += cost
            seams.append((index - 1, index, cost))
            ax.plot(
                [previous["xy"][-1, 0], xy[0, 0]],
                [previous["xy"][-1, 1], xy[0, 1]],
                "--",
                color="black",
                linewidth=1.2,
                zorder=4,
            )
            mid = (previous["xy"][-1] + xy[0]) / 2.0
            ax.annotate(
                f"{cost:.0f}",
                mid,
                textcoords="offset points",
                xytext=(2, 3),
                fontsize=5.5,
                color="black",
                zorder=5,
            )
        previous = path

    ax.plot([], [], "--", color="black", linewidth=1.2, label="seam")
    if solution.regime != "no_home":
        home = instance.home.position[:2]
        ax.plot(
            home[0], home[1], marker="*", markersize=9, color="black", zorder=6, label="home"
        )

    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("TCP x (mm)")
    ax.set_ylabel("TCP y (mm)")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right", fontsize=6.5)
    ax.set_title(
        f"{instance.n_parts} parts, {solution.n_rounds} rounds (TCP space), "
        f"$Z$ = {solution.total_cost:.0f}\n"
        f"seams = {seam_total:.1f} ({100.0 * seam_total / solution.total_cost:.1f}% of $Z$)",
        fontsize=7.2,
    )
    _save(fig, "fig5_instance")
    _write_csv(
        "fig5_instance.csv",
        ["round", "group_id", "part_id", "cup_id"],
        [
            (round_solution.index, round_solution.group_id, pid, cid)
            for round_solution in solution.rounds
            for pid, cid in zip(round_solution.part_ids, round_solution.cup_ids)
        ],
    )
    _write_csv(
        "fig5_seams.csv",
        ["from_round", "to_round", "seam_cost"],
        [(a, b, cost) for a, b, cost in seams],
    )


# --------------------------------------------------------------------------- #
# 图 7：接缝恒等式（60 零件，零件空间 + TCP 空间）
# --------------------------------------------------------------------------- #
def fig_seam_concept(instance_path: Path, solution_path: Path) -> None:
    from msgrp.core.solution import Solution
    from msgrp.data.io import load_instance

    instance = load_instance(str(instance_path))
    solution = Solution.from_dict(_load(solution_path))
    evaluator, paths = _solution_paths(instance, solution)
    cmap = plt.get_cmap("tab10")

    fig, (ax_parts, ax_tcp) = plt.subplots(1, 2, figsize=(7.16, 3.1))

    # 左：零件空间，按 round 着色；首/尾端点用星标出
    ax_parts.scatter(
        instance.part_positions[:, 0],
        instance.part_positions[:, 1],
        s=7,
        color="#c7cbd1",
        zorder=1,
        label="parts",
    )
    for index, path in enumerate(paths):
        round_solution = path["round"]
        rows = [instance.part_index(pid) for pid in round_solution.part_ids]
        pts = instance.part_positions[rows][:, :2]
        color = cmap(index % 10)
        ax_parts.plot(pts[:, 0], pts[:, 1], "-", color=color, linewidth=0.9, zorder=2)
        ax_parts.scatter(pts[:, 0], pts[:, 1], s=10, color=color, zorder=3)
        ax_parts.scatter(
            [pts[0, 0], pts[-1, 0]],
            [pts[0, 1], pts[-1, 1]],
            marker="*",
            s=55,
            facecolor="white",
            edgecolor="black",
            linewidth=0.6,
            zorder=4,
        )
    ax_parts.plot(
        [], [], marker="*", linestyle="", markersize=6,
        markerfacecolor="white", markeredgecolor="black", label="block endpoints",
    )
    ax_parts.legend(loc="lower right", fontsize=6.5, markerscale=1.0)

    # 右：TCP 空间，连续链 + 接缝段
    seam_total = 0.0
    seams = []
    previous = None
    for index, path in enumerate(paths):
        xy = path["xy"]
        color = cmap(index % 10)
        ax_tcp.plot(xy[:, 0], xy[:, 1], "-", color=color, linewidth=0.9, zorder=2)
        ax_tcp.scatter(xy[:, 0], xy[:, 1], s=9, color=color, zorder=3)
        if previous is not None:
            cost = _seam_cost(evaluator, previous, path)
            seam_total += cost
            midpoint = (previous["xy"][-1] + xy[0]) / 2.0
            seams.append((index - 1, index, cost, midpoint))
            ax_tcp.plot(
                [previous["xy"][-1, 0], xy[0, 0]],
                [previous["xy"][-1, 1], xy[0, 1]],
                "--",
                color="black",
                linewidth=1.3,
                zorder=4,
            )
        previous = path

    # 只保留总接缝与图例；每条接缝的数值放 CSV / caption，避免中心区域文字重叠。
    ax_tcp.plot([], [], "--", color="black", linewidth=1.3, label="seam")
    ax_tcp.legend(loc="lower right", fontsize=6.5)

    for ax, label in ((ax_parts, "(a) part space"), (ax_tcp, "(b) TCP space")):
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.2)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_title(label, fontsize=8, loc="left")

    fig.suptitle(
        f"one-pass seams: $Z$ = {solution.total_cost:.0f}, "
        f"seams = {seam_total:.1f} ({100.0 * seam_total / solution.total_cost:.1f}% of $Z$)",
        fontsize=8,
    )
    fig.tight_layout()
    _save(fig, "fig7_seam_concept")
    _write_csv(
        "fig7_seam_concept.csv",
        ["from_round", "to_round", "seam_cost"],
        [
            (index - 1, index, _seam_cost(evaluator, paths[index - 1], paths[index]))
            for index in range(1, len(paths))
        ],
    )


# --------------------------------------------------------------------------- #
# 图 6：架构图（TikZ + matplotlib 预览）
# --------------------------------------------------------------------------- #
TIKZ = r"""% IEEE 架构图（TikZ）。用 pdflatex 编译：
%   pdflatex results/paper/fig6_architecture.tex
\documentclass[tikz,border=2pt]{standalone}
\usepackage{times}
\usetikzlibrary{positioning,arrows.meta,fit,backgrounds,calc}
\begin{document}
\begin{tikzpicture}[
  font=\footnotesize,
  >=Latex,
  node distance=5mm,
  box/.style={draw, rounded corners=1.2pt, line width=0.5pt, align=center,
              inner sep=2.2pt, minimum height=7mm},
  data/.style={box, fill=black!4},
  proc/.style={box, fill=black!8},
  algo/.style={box, fill=black!12},
  out/.style={box, fill=black!2, dashed},
  arr/.style={->, line width=0.6pt}
]
  \node[data] (inst) {Instance\\ parts, cups, groups, $T_i$, forbidden};
  \node[proc, below=of inst] (eval) {Evaluator\\ $X_{ij}=T_i\circ O_j^{-1}$\\ DP cache};
  \node[algo, below=of eval] (search) {Search (14 algorithms)\\ candidates are part permutations};
  \node[proc, below=of search] (stage) {Stage \textcircled{1} partition $\rightarrow$ \textcircled{2} order\\ \textcircled{3a} bitmask DP $\rightarrow$ \textcircled{3b} Hungarian};
  \node[proc, below=of stage] (cost) {Round accounting\\ internal, entry, connection, exit, suction};
  \node[out, below=of cost] (sol) {Solution $Z$, makespan\\ LB, verification};

  \node[algo, right=12mm of eval] (v2) {BOIS (V2)\\ island $=$ block order $\pi$\\ genome $=$ inner orders\\ exact evaluation};
  \node[algo, above=of v2] (base) {GA, ACO, ABC, SA\\ flat permutation\\ (structure-free)};
  \node[data, right=12mm of search] (reg) {Registries\\ cost, layout, clusterer,\\ assigner, searcher};

  \draw[arr] (inst) -- (eval);
  \draw[arr] (eval) -- (search);
  \draw[arr] (search) -- (stage);
  \draw[arr] (stage) -- (cost);
  \draw[arr] (cost) -- (sol);
  \draw[arr] (base) -- (search);
  \draw[arr] (v2) -- (search);
  \draw[arr] (reg) -- (search);
  \draw[arr, dashed] (sol.east) -| ([xshift=4mm]sol.east) |- (v2.south);

  \begin{scope}[on background layer]
    \node[draw, dashed, line width=0.4pt, fit=(inst)(eval)(cost), inner sep=2mm] {};
  \end{scope}
\end{tikzpicture}
\end{document}
"""


def fig_architecture() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "fig6_architecture.tex").write_text(TIKZ, encoding="utf-8")
    print(f"  written: {OUT / 'fig6_architecture.tex'}")

    # matplotlib 预览（无 LaTeX 时也能看结构；双栏宽度 7.16 in）
    fig, ax = plt.subplots(figsize=(7.16, 3.0))
    ax.set_xlim(0, 140)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, text, style="proc", fontsize=6.6):
        colors = {
            "data": "#f2f2f2",
            "proc": "#e6e6e6",
            "algo": "#d9d9d9",
            "out": "#fafafa",
        }
        ax.add_patch(
            FancyBboxPatch(
                (x - w / 2, y - h / 2),
                w,
                h,
                boxstyle="round,pad=0.4,rounding_size=1.0",
                facecolor=colors[style],
                edgecolor="black",
                linewidth=0.6,
            )
        )
        ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, linespacing=1.35)
        return (x, y, w, h)

    def arrow(a, b):
        ax.add_patch(
            FancyArrowPatch(
                (a[0], a[1] - a[3] / 2),
                (b[0], b[1] + b[3] / 2),
                arrowstyle="-|>",
                mutation_scale=8,
                linewidth=0.6,
                color="black",
            )
        )

    lx, lw = 38, 62
    n1 = box(lx, 89, lw, 11, "Instance: parts, cups, groups, forbidden", "data")
    n2 = box(lx, 74, lw, 11, "Evaluator: TCP poses $X_{ij}$, DP cache", "proc")
    n3 = box(lx, 59, lw, 11, "Search: candidate = part permutation", "algo")
    n4 = box(lx, 43, lw, 13, "Stage 1 partition → 2 order\n3a bitmask DP → 3b Hungarian", "proc")
    n5 = box(lx, 27, lw, 11, "Accounting: internal, entry,\nconnection, exit", "proc")
    n6 = box(lx, 11, lw, 9, "Solution: $Z$, makespan, LB, verify", "out")
    for a, b in ((n1, n2), (n2, n3), (n3, n4), (n4, n5), (n5, n6)):
        arrow(a, b)

    rx, rw = 108, 54
    b1 = box(rx, 86, rw, 12, "GA / ACO / ABC / SA\nflat permutation", "algo")
    b2 = box(rx, 66, rw, 14, "BOIS (V2)\nisland = block order\n+ inner orders", "algo")
    b3 = box(rx, 44, rw, 12, "Registries\ncost, clusterer, assigner", "data")
    for b in (b1, b2, b3):
        ax.annotate(
            "",
            xy=(lx + lw / 2 + 0.5, 59),
            xytext=(rx - rw / 2 - 0.5, b[1]),
            arrowprops=dict(arrowstyle="-|>", lw=0.6, color="black", shrinkA=0, shrinkB=0),
        )
    _save(fig, "fig6_architecture")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="IEEE 论文图")
    parser.add_argument(
        "--fig",
        nargs="+",
        default=["all"],
        choices=[
            "all",
            "convergence",
            "box",
            "cd",
            "runtime",
            "instance",
            "seam",
            "architecture",
        ],
    )
    parser.add_argument("--budget", default="5000")
    parser.add_argument(
        "--combined", default="results/baselines/one_pass_100_k10/combined.json"
    )
    parser.add_argument("--convergence", default="results/paper/convergence_k10.json")
    parser.add_argument("--instance", default="data/one_pass_100_k10.json")
    parser.add_argument("--solution", default="results/v2_8x5_2k.solution.json")
    parser.add_argument("--seam-instance", default="data/one_pass_60.json")
    parser.add_argument("--seam-solution", default="results/run/search.solution.json")
    args = parser.parse_args(argv)

    use_ieee_style()
    OUT.mkdir(parents=True, exist_ok=True)
    selected = set(args.fig)
    if "all" in selected:
        selected = {
            "convergence",
            "box",
            "cd",
            "runtime",
            "instance",
            "seam",
            "architecture",
        }

    combined_path = _REPO_ROOT / args.combined
    payload = _load(combined_path) if combined_path.exists() else None
    if payload is None and selected - {"instance", "seam", "architecture"}:
        raise SystemExit(f"找不到 {combined_path}")

    if "convergence" in selected:
        path = _REPO_ROOT / args.convergence
        if path.exists():
            print("fig1 convergence")
            fig_convergence(path, int(payload_budget(path, args.budget)))
        else:
            print(f"skip convergence: 缺少 {path}（先跑 scripts/collect_convergence.py）")
    if "box" in selected:
        print("fig2 box")
        fig_box(payload, args.budget)
    if "cd" in selected:
        print("fig3 CD")
        fig_cd(payload, args.budget)
    if "runtime" in selected:
        print("fig4 runtime")
        fig_runtime(payload, args.budget)
    if "instance" in selected:
        print("fig5 instance (no_home chain)")
        fig_instance(_REPO_ROOT / args.instance, _REPO_ROOT / args.solution)
    if "seam" in selected:
        print("fig7 seam concept")
        fig_seam_concept(
            _REPO_ROOT / args.seam_instance, _REPO_ROOT / args.seam_solution
        )
    if "architecture" in selected:
        print("fig6 architecture")
        fig_architecture()
    return 0


def payload_budget(path: Path, fallback: str) -> str:
    data = _load(path)
    return str(data.get("budget", fallback))


if __name__ == "__main__":
    raise SystemExit(main())
