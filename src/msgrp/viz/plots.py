"""可选的绘图辅助函数（matplotlib 为可选依赖）。

框架中没有任何代码会自动导入本模块；需要时请显式调用::

    from msgrp.viz import plot_instance, plot_solution, plot_cluster_seams
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np

from ..core.instance import Instance
from ..core.solution import Solution
from ..decomposition.assignment import build_pose_tables

__all__ = [
    "plot_instance",
    "plot_solution",
    "plot_cluster_seams",
    "seam_costs",
    "save_figure",
]


def _pyplot():
    try:
        import matplotlib.pyplot as plt  # noqa: WPS433 (可选依赖)
    except ImportError as exc:  # pragma: no cover - 依赖运行环境
        raise ImportError(
            "visualisation requires matplotlib: pip install 'msgrp[viz]'"
        ) from exc
    return plt


def plot_instance(
    instance: Instance,
    ax: Optional[Any] = None,
    *,
    show_part_ids: bool = False,
    title: Optional[str] = None,
) -> Any:
    """绘制零件、吸盘组与 home 位姿的散点图。"""
    plt = _pyplot()
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))

    parts = instance.part_positions
    ax.scatter(parts[:, 0], parts[:, 1], s=28, c="#1f77b4", label="parts", zorder=3)
    if show_part_ids:
        for part in instance.parts:
            ax.annotate(
                str(part.id),
                (part.pose.x, part.pose.y),
                fontsize=6,
                xytext=(3, 3),
                textcoords="offset points",
            )

    for group in instance.cup_groups:
        offsets = np.array([instance.cups[instance.cup_index(c)].offset.position[:2] for c in group.cup_ids])
        ax.scatter(offsets[:, 0], offsets[:, 1], s=14, marker="s", alpha=0.6, label=f"cups (g{group.id})")

    home = instance.home.position
    ax.plot(home[0], home[1], marker="*", markersize=16, color="#d62728", label="home", zorder=4)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(title or f"instance: {instance.name} ({instance.n_parts} parts, {instance.n_cups} cups)")
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys(), fontsize=8, loc="best")
    ax.grid(alpha=0.25)
    return ax


def plot_solution(
    instance: Instance,
    solution: Solution,
    ax: Optional[Any] = None,
    *,
    title: Optional[str] = None,
) -> Any:
    """在实例底图之上绘制该解的各轮次轨迹。"""
    plt = _pyplot()
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))
    plot_instance(instance, ax=ax, title=title or f"{instance.name}: {solution.cost_model} / {solution.regime}")

    home = instance.home.position[:2]
    positions = instance.part_positions
    cmap = plt.get_cmap("tab10")
    for round_solution in solution.rounds:
        points = np.array(
            [positions[instance.part_index(pid)][:2] for pid in round_solution.part_ids]
        )
        if points.size == 0:
            continue
        path = np.vstack([home, points, home])
        color = cmap(round_solution.index % 10)
        ax.plot(path[:, 0], path[:, 1], "-o", markersize=3, linewidth=1.2, color=color, alpha=0.9)
        ax.scatter(points[:, 0], points[:, 1], s=14, color=color, zorder=5)
    ax.set_title(
        ax.get_title()
        + f"\nZ = {solution.total_cost:.1f}, rounds = {solution.n_rounds}, "
        f"makespan = {solution.makespan:.1f}"
    )
    return ax


def save_figure(figure: Any, path: Union[str, Path]) -> Path:
    """保存图像，必要时创建其父目录。

    先写到同目录下的临时文件、再原子替换目标文件。Windows 上直接覆盖一个刚写出、
    正被杀毒/索引服务扫描的图片会偶发 ``OSError: [Errno 22] Invalid argument``；
    换名字写 + 原子替换 + 少量重试就能绕开这个坑（大图写出较慢，也顺带避免半截文件）。
    """
    import os
    import time

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    last_error: Optional[BaseException] = None
    for attempt in range(4):
        temporary = target.with_name(f".{target.stem}.{os.getpid()}.{attempt}{target.suffix}")
        try:
            figure.savefig(temporary, dpi=160, bbox_inches="tight")
            os.replace(temporary, target)
            return target
        except OSError as exc:  # pragma: no cover - 依赖平台的文件锁行为
            last_error = exc
            try:
                if temporary.exists():
                    temporary.unlink()
            except OSError:
                pass
            time.sleep(0.2 * (attempt + 1))
    assert last_error is not None
    raise last_error


# --------------------------------------------------------------------------- #
# 接缝可视化
# --------------------------------------------------------------------------- #
def _cluster_colors(plt: Any, n: int) -> List[Tuple[float, float, float, float]]:
    """为 ``n`` 个簇取一组彼此区分度高的颜色。"""
    cmap_name = "tab10" if n <= 10 else ("tab20" if n <= 20 else "nipy_spectral")
    cmap = plt.get_cmap(cmap_name)
    if n <= 1:
        return [cmap(0.0)]
    return [cmap(i / max(n - 1, 1)) for i in range(n)]


def _darken(color: Sequence[float], factor: float = 0.55) -> Tuple[float, float, float, float]:
    """把颜色压暗（保持色相不变）——"同一簇的深色"。"""
    rgba = list(color)
    if len(rgba) == 3:
        rgba.append(1.0)
    return (rgba[0] * factor, rgba[1] * factor, rgba[2] * factor, 1.0)


def _seam_positions(
    solution: Solution, u2: int
) -> List[Tuple[int, int, str]]:
    """每段首尾各 ``u2`` 个位置上的零件：``(段下标, 零件 id, 'head'|'tail')``。

    方案里存的 ``part_ids`` 就是**解码后的访问顺序**，所以"贴着接缝的零件"必然落在
    每段的前 ``u2`` 个与后 ``u2`` 个位置上。

    首段没有前驱、末段没有后继（``no_home`` 下两端自由），因此那两处**不标记**——
    它们不是为接缝而选的。
    """
    if u2 < 1:
        return []
    out: List[Tuple[int, int, str]] = []
    n_rounds = len(solution.rounds)
    for position, round_solution in enumerate(solution.rounds):
        parts = list(round_solution.part_ids)
        if not parts:
            continue
        width = min(u2, len(parts) // 2) if len(parts) > 1 else 0
        if width < 1:
            continue
        if position > 0:  # 有前驱 -> 头部是接缝调优位置
            out.extend((position, int(pid), "head") for pid in parts[:width])
        if position < n_rounds - 1:  # 有后继 -> 尾部是接缝调优位置
            out.extend((position, int(pid), "tail") for pid in parts[-width:])
    return out


def seam_costs(solution: Solution) -> List[float]:
    """相邻片段之间的衔接代价，按接缝顺序返回（长度 = 段数 - 1）。

    第 ``r`` 与第 ``r+1`` 段之间的接缝，就是第 ``r+1`` 段的 ``connection``
    ——"从上一段末端位姿出发"的那一步。它对所有口径都成立：

    * ``no_home``：恰好是真实目标里唯一被分解忽略的部分，求和 == ``connection`` 明细；
    * ``continuous``：同样成立；
    * ``per_round``：每段都回 home，``connection`` 恒为 0，因此接缝为 0（正确：
      那个口径下不存在跨段衔接）。
    """
    return [float(solution.rounds[i].connection) for i in range(1, len(solution.rounds))]


def plot_cluster_seams(
    instance: Instance,
    solution: Solution,
    axes: Optional[Sequence[Any]] = None,
    *,
    u2: int = 2,
    annotate_seams: bool = True,
    title: Optional[str] = None,
) -> List[Any]:
    """按簇着色绘制方案，并用**同色系的深色**标出"接缝调优"零件。

    左图是零件空间：每个片段（= 一个簇 = 一个吸盘组服务的轮次）一种颜色；用于接缝
    调优的零件用**同一颜色压暗**的星形标出，并沿访问顺序连线，以便看清每段的首尾。

    右图是 TCP 空间：这是代价模型真正看到的几何。每段的 TCP 位姿按访问顺序连线，
    而**片段之间的衔接段（接缝）用粗虚线单独画出并标注代价**——``no_home`` 口径下，
    真实目标与分解目标的差额恰好就是这些虚线的总和。

    参数
    ----------
    u2:
        每侧接缝调优的零件数（``u/2``）。与
        :class:`msgrp.search.boundary_search.BoundaryStitchedSearch` 的 ``u`` 对应。
        ``0`` 表示不标记（只看簇着色）。
    annotate_seams:
        是否在接缝中点标注该段的实际代价。
    axes:
        可选的 ``[左轴, 右轴]``。为 ``None`` 时新建 1x2 画布。

    返回
    -------
    list
        ``[左轴, 右轴]``；用 ``save_figure(axes[0].figure, path)`` 保存。
    """
    plt = _pyplot()
    if axes is None:
        figure, axes = plt.subplots(1, 2, figsize=(13.5, 6.2))
    try:
        axes = list(axes)
    except TypeError:
        raise ValueError(
            "plot_cluster_seams expects exactly two axes (a sequence [left, right])"
        ) from None
    if len(axes) != 2:
        raise ValueError("plot_cluster_seams expects exactly two axes")

    ax_parts, ax_path = axes
    colors = _cluster_colors(plt, max(solution.n_rounds, 1))
    part_positions = instance.part_positions
    tables = build_pose_tables(instance)

    seams = _seam_positions(solution, u2)
    # 区分"真端点"与"窗口备选"：每侧只有**最外**那一个真正贴着接缝，其余 u/2-1 个
    # 只是候选池成员。不区分的话（u/2 = 2 时）一半的星形其实并不在边界上。
    endpoint_ids: set[int] = set()
    window_ids: set[int] = set()
    n_rounds = len(solution.rounds)
    for position, round_solution in enumerate(solution.rounds):
        parts = list(round_solution.part_ids)
        if not parts:
            continue
        width = min(u2, len(parts) // 2) if len(parts) > 1 else 0
        if width < 1:
            continue
        if position > 0:
            endpoint_ids.add(int(parts[0]))
            window_ids.update(int(p) for p in parts[1:width])
        if position < n_rounds - 1:
            endpoint_ids.add(int(parts[-1]))
            window_ids.update(int(p) for p in parts[len(parts) - width : -1])
    window_ids -= endpoint_ids

    # ---------------- 左图：零件空间 ----------------
    for round_solution in solution.rounds:
        color = colors[round_solution.index % len(colors)]
        rows = [instance.part_index(pid) for pid in round_solution.part_ids]
        points = part_positions[rows][:, :2]
        if len(points) == 0:
            continue
        ax_parts.plot(
            points[:, 0],
            points[:, 1],
            "-",
            color=color,
            linewidth=1.0,
            alpha=0.55,
            zorder=2,
        )
        ax_parts.scatter(
            points[:, 0],
            points[:, 1],
            s=42,
            color=color,
            edgecolors="white",
            linewidths=0.6,
            zorder=3,
            label=f"cluster {round_solution.index} (group {round_solution.group_id})",
        )

    if window_ids:
        rows = [instance.part_index(pid) for pid in sorted(window_ids)]
        points = part_positions[rows][:, :2]
        window_colors = []
        for pid in sorted(window_ids):
            round_index = next(
                index for index, part_id, _ in seams if part_id == pid
            )
            window_colors.append(_darken(colors[round_index % len(colors)]))
        ax_parts.scatter(
            points[:, 0],
            points[:, 1],
            s=95,
            marker="o",
            facecolors="none",
            edgecolors=window_colors,
            linewidths=1.4,
            zorder=4,
            label=f"window candidates ({max(u2 - 1, 0)} per side)",
        )

    if endpoint_ids:
        rows = [instance.part_index(pid) for pid in sorted(endpoint_ids)]
        points = part_positions[rows][:, :2]
        dark_colors = []
        for pid in sorted(endpoint_ids):
            round_index = next(
                index for index, part_id, _ in seams if part_id == pid
            )
            dark_colors.append(_darken(colors[round_index % len(colors)]))
        ax_parts.scatter(
            points[:, 0],
            points[:, 1],
            s=210,
            marker="*",
            color=dark_colors,
            edgecolors="white",
            linewidths=0.9,
            zorder=5,
            label="seam endpoint (actually touches the seam)",
        )
        if annotate_seams:
            for index, part_id, side in seams:
                if int(part_id) not in endpoint_ids:
                    continue
                row = instance.part_index(part_id)
                ax_parts.annotate(
                    "H" if side == "head" else "T",
                    (part_positions[row][0], part_positions[row][1]),
                    fontsize=7,
                    color="#222222",
                    xytext=(5, 5),
                    textcoords="offset points",
                    zorder=6,
                )

    ax_parts.set_xlabel("x")
    ax_parts.set_ylabel("y")
    ax_parts.set_aspect("equal", adjustable="datalim")
    ax_parts.grid(alpha=0.25)
    ax_parts.set_title(
        title
        or f"{instance.name}: parts by cluster ({solution.n_rounds} clusters / blocks)",
        fontsize=10,
    )
    ax_parts.legend(fontsize=7, loc="best", framealpha=0.9)

    # ---------------- 右图：TCP 空间 + 接缝 ----------------
    seam_total = 0.0
    costs = seam_costs(solution)
    for round_solution in solution.rounds:
        color = colors[round_solution.index % len(colors)]
        rows = [instance.part_index(pid) for pid in round_solution.part_ids]
        cols = [instance.cup_index(cid) for cid in round_solution.cup_ids]
        if not rows:
            continue
        tcp = tables.positions[rows, cols][:, :2]
        ax_path.plot(
            tcp[:, 0], tcp[:, 1], "-", color=color, linewidth=1.3, alpha=0.85, zorder=2
        )
        ax_path.scatter(
            tcp[:, 0], tcp[:, 1], s=16, color=color, zorder=3, edgecolors="none"
        )

    for position in range(len(solution.rounds) - 1):
        current, following = solution.rounds[position], solution.rounds[position + 1]
        if not current.part_ids or not following.part_ids:
            continue
        tail_row = instance.part_index(current.part_ids[-1])
        tail_col = instance.cup_index(current.cup_ids[-1])
        head_row = instance.part_index(following.part_ids[0])
        head_col = instance.cup_index(following.cup_ids[0])
        start = tables.positions[tail_row, tail_col][:2]
        end = tables.positions[head_row, head_col][:2]
        # 接缝 = 第 r+1 段的 connection（"从上一段末端出发"的那一步）
        cost = costs[position]
        seam_total += cost
        ax_path.plot(
            [start[0], end[0]],
            [start[1], end[1]],
            "--",
            color="#111111",
            linewidth=2.4,
            zorder=6,
            label="seam (junction between blocks)" if position == 0 else None,
        )
        if annotate_seams:
            midpoint = (start + end) / 2.0
            ax_path.annotate(
                f"seam {position}->{position + 1}\n{cost:.1f}",
                (midpoint[0], midpoint[1]),
                fontsize=6.5,
                ha="center",
                va="center",
                color="#111111",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#999999", alpha=0.85),
                zorder=7,
            )

    if endpoint_ids:
        # 接缝端点在 TCP 空间的落点（用各自被分配到的吸盘，取自方案本身）
        tcp_points = []
        dark_colors = []
        for index, round_solution in enumerate(solution.rounds):
            for part_id, cup_id in zip(round_solution.part_ids, round_solution.cup_ids):
                if part_id in endpoint_ids:
                    row = instance.part_index(part_id)
                    col = instance.cup_index(cup_id)
                    tcp_points.append(tables.positions[row, col][:2])
                    dark_colors.append(_darken(colors[index % len(colors)]))
        if tcp_points:
            tcp_points = np.asarray(tcp_points)
            ax_path.scatter(
                tcp_points[:, 0],
                tcp_points[:, 1],
                s=95,
                marker="*",
                color=dark_colors,
                edgecolors="white",
                linewidths=0.8,
                zorder=8,
            )

    ax_path.set_xlabel("TCP x")
    ax_path.set_ylabel("TCP y")
    ax_path.set_aspect("equal", adjustable="datalim")
    ax_path.grid(alpha=0.25)
    share = 100.0 * seam_total / solution.total_cost if solution.total_cost else 0.0
    ax_path.set_title(
        f"TCP path ({solution.regime}): what the cost model actually sees\n"
        f"Z = {solution.total_cost:.1f}, seams = {seam_total:.1f} "
        f"({share:.1f}% of the objective)",
        fontsize=10,
    )
    handles, labels = ax_path.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    if unique:
        ax_path.legend(unique.values(), unique.keys(), fontsize=7, loc="best", framealpha=0.9)

    return [ax_parts, ax_path]
