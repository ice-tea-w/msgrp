"""阶段 3 —— 吸盘分配。

这里求解两层嵌套决策：

1. **片段内**（吸盘组中哪个吸盘抓取本轮次中的哪个零件）：用状态为
   ``(已用吸盘集合, 最后使用的吸盘)`` 的位掩码动态规划*精确*求解。对含 ``n``
   个零件、``m`` 个吸盘的轮次，时间复杂度为 ``O(n * m * 2^m)``、空间复杂度为
   ``O(m * 2^m)``，在实际使用的吸盘组规模下（``m <= 16``）可忽略不计。
2. **片段到吸盘组**（哪个吸盘组服务哪个轮次）：在由最优片段内成本构成的
   ``(n_segments x n_groups)`` 矩阵上用匈牙利算法*精确*求解，复杂度 ``O(K^3)``。

最优性结构（对解读结果很重要）
--------------------------------------------------------
* 在访问顺序与片段到吸盘组的映射都固定时，局部 DP 返回**可证明最优**的分配。
* 在 :attr:`CostRegime.PER_ROUND` 口径下，home 位（复位位）的进入/退出项并入
  局部成本，因此匈牙利算法的目标函数*等于*该方案的真实总成本。此时对给定的
  划分与顺序，分解是严格最优的，剩下的唯一启发式环节是外层搜索。
* 在 :attr:`CostRegime.CONTINUOUS` 口径下，局部成本忽略了轮次之间的连接；
  分解后的目标函数是一个下界，重构时会补上缺失的项（旧流水线实测约 28% 的
  最优性间隙）。

消融钩子 ``local_solver`` 与 ``group_solver`` 有意允许用贪心版本替换精确求解器，
以便衡量精确性的价值（这复现了旧流水线的 *V0/V1/V2/V3* 研究）。
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..core.cost_models import CostModel
from ..core.instance import Instance
from ..core.registry import Registry
from ..core.types import CostRegime
from .interfaces import ASSIGNERS, Assigner, AssignmentResult

__all__ = [
    "INF",
    "MAX_EXACT_CUPS",
    "DEFAULT_BEAM_WIDTH",
    "DEFAULT_DP_CACHE_SIZE",
    "SegmentAssignment",
    "LinearAssignmentResult",
    "PoseTables",
    "build_pose_tables",
    "solve_segment_assignment",
    "greedy_segment_assignment",
    "beam_segment_assignment",
    "make_beam_solver",
    "hungarian_assign",
    "greedy_group_assign",
    "LocalDPHungarianAssigner",
    "LOCAL_SOLVERS",
    "GROUP_SOLVERS",
]

#: 用于不可行配对与状态的下确界（infimum）。
INF = math.inf

#: 精确位掩码 DP 允许的最大组内吸盘数。
#:
#: 该 DP 每层需要 ``O(m * 2^m)`` 个双精度浮点数：``m = 20`` 时每层约 30 MB，
#: 而 ``m = 30`` 需要约 4.5 GiB。这个上限是**内存护栏**而非正确性约束——更大的
#: 组请改用 ``LOCAL_SOLVERS["greedy"]``（给出上界），或采用列生成 / 分解方案
#: 把单个状态的吸盘集合控制在较小规模（见 docs/extension_points.md 的 A5）。
MAX_EXACT_CUPS = 20

#: ``(片段, 吸盘组)`` 局部 DP 记忆化的默认容量（条目数）。
#:
#: 每条目保存一次 ``SegmentAssignment``（一个成本 + 一串组内下标），可忽略不计；
#: 容量只用于防止长时间的搜索把内存吃掉。
DEFAULT_DP_CACHE_SIZE = 20000


# --------------------------------------------------------------------------- #
# 位掩码表
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=None)
def _popcount_table(n_bits: int) -> np.ndarray:
    """对 ``mask < 2**n_bits``，``table[mask] = popcount(mask)``。"""
    masks = np.arange(1 << n_bits, dtype=np.int64)
    counts = np.zeros(1 << n_bits, dtype=np.int8)
    for bit in range(n_bits):
        counts += ((masks >> bit) & 1).astype(np.int8)
    return counts


@lru_cache(maxsize=None)
def _masks_by_popcount(n_bits: int) -> Tuple[np.ndarray, ...]:
    """``levels[k]`` = 恰好置位 ``k`` 位的掩码的升序数组。"""
    counts = _popcount_table(n_bits)
    return tuple(
        np.nonzero(counts == level)[0].astype(np.int64) for level in range(n_bits + 1)
    )


# --------------------------------------------------------------------------- #
# 结果
# --------------------------------------------------------------------------- #
@dataclass
class SegmentAssignment:
    """单个轮次的最优（或启发式）吸盘分配。"""

    cost: float
    cup_indices: Tuple[int, ...]
    feasible: bool = True

    def __post_init__(self) -> None:
        self.cup_indices = tuple(int(c) for c in self.cup_indices)


@dataclass
class LinearAssignmentResult:
    """（可能为矩形的）线性分配问题的结果。"""

    rows: Tuple[int, ...]
    cols: Tuple[int, ...]
    total: float
    feasible: bool = True

    def pairs(self) -> List[Tuple[int, int]]:
        """该分配的 ``(row, column)`` 配对。"""
        return list(zip(self.rows, self.cols))


# --------------------------------------------------------------------------- #
# 片段内求解器：精确位掩码动态规划
# --------------------------------------------------------------------------- #
def solve_segment_assignment(
    cost_model: CostModel,
    positions: np.ndarray,
    yaws: np.ndarray,
    allowed: np.ndarray,
    *,
    entry: Optional[np.ndarray] = None,
    exit_costs: Optional[np.ndarray] = None,
) -> SegmentAssignment:
    """在零件顺序固定时，精确求解单个轮次的吸盘分配。

    参数
    ----------
    cost_model:
        运动代价模型；只使用其向量化的 :meth:`CostModel.step`。
    positions, yaws:
        形状分别为 ``(n, m, 3)`` 与 ``(n, m)`` 的数组，给出吸盘组中吸盘 ``c``
        为抓取该轮次第 ``i`` 个零件（``i`` 按访问顺序）所需的 TCP 位姿；
        用 :func:`msgrp.core.geometry.build_tcp_poses` 构建。
    allowed:
        ``(n, m)`` 的布尔掩码；``False`` 表示物理上不可行的配对。
    entry, exit_costs:
        可选的 ``(m,)`` 数组，分别是用吸盘 ``c`` 从 home 位到达首个零件的成本，
        以及用吸盘 ``c`` 从末个零件返回 home 位的成本。同时给出两者时，返回的
        成本即为 ``PER_ROUND`` 口径下该轮次的*完整*成本。

    返回
    -------
    SegmentAssignment
        最优成本，以及按访问顺序为每个零件选定的吸盘下标（组内下标）。当不存在
        单射分配时（零件数多于吸盘数，或所有候选均被禁忌）为 ``feasible=False``。
    """
    positions = np.asarray(positions, dtype=float)
    yaws = np.asarray(yaws, dtype=float)
    allowed = np.asarray(allowed, dtype=bool)
    if positions.ndim != 3 or positions.shape[-1] != 3:
        raise ValueError("positions must have shape (n, m, 3)")
    n, m = positions.shape[0], positions.shape[1]
    if yaws.shape != (n, m) or allowed.shape != (n, m):
        raise ValueError(f"yaws and allowed must have shape {(n, m)}")

    if n == 0:
        return SegmentAssignment(0.0, (), True)
    if n > m:
        return SegmentAssignment(INF, (), False)
    if m > 62:
        raise NotImplementedError(
            "the bitmask DP supports at most 62 cups per group; "
            "raise the limit by switching to a dictionary-keyed state space"
        )
    if m > MAX_EXACT_CUPS:
        raise NotImplementedError(
            f"the exact bitmask DP is limited to {MAX_EXACT_CUPS} cups per group "
            f"(requested {m}); the state space would need about "
            f"{m * 2 ** m * 8 / 2 ** 30:.1f} GiB per layer. Use "
            "LOCAL_SOLVERS['greedy'] for an upper bound, or split the round into "
            "smaller cup groups (see docs/extension_points.md, item A5)."
        )
    if not allowed.any(axis=1).all():
        return SegmentAssignment(INF, (), False)

    entry_costs = np.zeros(m) if entry is None else np.asarray(entry, dtype=float)
    exit_terms = np.zeros(m) if exit_costs is None else np.asarray(exit_costs, dtype=float)

    # 转移张量：trans[i-1, j, k] = cost(第 i-1 个零件用吸盘 j -> 第 i 个零件用吸盘 k)
    if n > 1:
        trans = np.asarray(
            cost_model.step(
                positions[:-1][:, :, None, :],
                yaws[:-1][:, :, None],
                positions[1:][:, None, :, :],
                yaws[1:][:, None, :],
            ),
            dtype=float,
        )
        allowed_edges = allowed[:-1][:, :, None] & allowed[1:][:, None, :]
        trans = np.where(allowed_edges, trans, INF)
    else:
        trans = np.zeros((0, m, m))

    levels = _masks_by_popcount(m)
    parents: List[Optional[np.ndarray]] = [None] * (n + 1)

    # ---- 第 1 层：已放置一个零件，最后使用的吸盘为 k
    masks_1 = levels[1]
    dp = np.full((len(masks_1), m), INF)
    parents[1] = np.full((len(masks_1), m), -1, dtype=np.int64)
    for cup in range(m):
        if not allowed[0, cup]:
            continue
        dp[int(np.searchsorted(masks_1, np.int64(1) << cup)), cup] = entry_costs[cup]

    # ---- 第 2..n 层
    for layer in range(2, n + 1):
        masks_prev = levels[layer - 1]
        masks_cur = levels[layer]
        dp_prev = dp
        cur = np.full((len(masks_cur), m), INF)
        parent = np.full((len(masks_cur), m), -1, dtype=np.int64)
        step = trans[layer - 2]  # 转入零件下标 layer-1 的转移

        for cup in range(m):
            has_cup = ((masks_cur >> cup) & 1).astype(bool)
            if not has_cup.any():
                continue
            cur_idx = np.nonzero(has_cup)[0]
            cur_masks = masks_cur[cur_idx]
            prev_masks = cur_masks ^ (np.int64(1) << cup)
            prev_idx = np.searchsorted(masks_prev, prev_masks)

            candidates = dp_prev[prev_idx] + step[:, cup][None, :]
            best_prev = np.argmin(candidates, axis=1)
            best_value = candidates[np.arange(len(cur_idx)), best_prev]

            if not allowed[layer - 1, cup]:
                best_value = np.full(len(cur_idx), INF)
                best_prev = np.full(len(cur_idx), -1, dtype=np.int64)

            cur[cur_idx, cup] = best_value
            parent[cur_idx, cup] = best_prev

        dp = cur
        parents[layer] = parent

    # ---- 终态：加上返回 home 位的项
    terminal = dp + exit_terms[None, :]
    flat = int(np.argmin(terminal))
    total = float(terminal.flat[flat])
    if not np.isfinite(total):
        return SegmentAssignment(INF, (), False)

    # ---- 回溯
    index, last_cup = np.unravel_index(flat, terminal.shape)
    index, last_cup = int(index), int(last_cup)
    mask = int(levels[n][index])
    cups = [0] * n
    for pos in range(n - 1, 0, -1):
        cups[pos] = last_cup
        previous_cup = int(parents[pos + 1][index, last_cup])
        if previous_cup < 0:
            return SegmentAssignment(INF, (), False)
        previous_mask = mask ^ (1 << last_cup)
        index = int(np.searchsorted(levels[pos], np.int64(previous_mask)))
        mask = previous_mask
        last_cup = previous_cup
    cups[0] = last_cup

    return SegmentAssignment(total, tuple(cups), True)


def greedy_segment_assignment(
    cost_model: CostModel,
    positions: np.ndarray,
    yaws: np.ndarray,
    allowed: np.ndarray,
    *,
    entry: Optional[np.ndarray] = None,
    exit_costs: Optional[np.ndarray] = None,
) -> SegmentAssignment:
    """最近吸盘贪心，作为精确 DP 的消融对照实现。

    按访问顺序，为每个零件选取使即时步进成本最小（末个零件再加返回项）的、
    尚未使用的可行吸盘。给定 ``entry`` 时，第一步从 home 位起算，这使贪心与 DP
    在完全相同的目标函数上可比。不给 ``entry``（``CONTINUOUS`` 口径）时，
    首个零件是免费的，于是贪心向前看一步 —— 这是有意的行为，不是缺陷。
    """
    positions = np.asarray(positions, dtype=float)
    yaws = np.asarray(yaws, dtype=float)
    allowed = np.asarray(allowed, dtype=bool)
    n, m = positions.shape[0], positions.shape[1]
    if n == 0:
        return SegmentAssignment(0.0, (), True)
    if n > m or not allowed.any(axis=1).all():
        return SegmentAssignment(INF, (), False)

    entry_costs = None if entry is None else np.asarray(entry, dtype=float)
    exit_terms = (
        np.zeros(m) if exit_costs is None else np.asarray(exit_costs, dtype=float)
    )

    used = np.zeros(m, dtype=bool)
    cups: List[int] = []
    total = 0.0
    previous: Optional[Tuple[np.ndarray, np.ndarray]] = None

    for index in range(n):
        free = np.where(allowed[index] & ~used)[0]
        if free.size == 0:
            return SegmentAssignment(INF, (), False)

        last = index == n - 1
        if previous is None and entry_costs is None:
            # 无进入项（CONTINUOUS 口径）：首个吸盘是免费的，因此用一步前瞻来
            # 选择；当轮次只有一个零件时，剩下的唯一项就是返回项。
            if last:
                step = exit_terms[free].astype(float)
            elif n > 1:
                targets = np.where(allowed[1])[0]
                look = np.empty(free.size)
                for position, cup in enumerate(free):
                    look[position] = float(
                        np.min(
                            cost_model.step(
                                positions[0][cup],
                                yaws[0][cup],
                                positions[1][targets],
                                yaws[1][targets],
                            )
                        )
                    )
                step = look
            else:  # pragma: no cover - 防御性分支
                step = np.zeros(free.size)
        elif previous is None:
            step = entry_costs[free].astype(float)
            if last:
                step = step + exit_terms[free]
        else:
            step = np.asarray(
                cost_model.step(
                    previous[0], previous[1], positions[index][free], yaws[index][free]
                ),
                dtype=float,
            )
            if last:
                step = step + exit_terms[free]

        local_best = int(np.argmin(step))
        choice = int(free[local_best])
        used[choice] = True
        cups.append(choice)
        # 前瞻准则只用于*选择*；它考察的那次转移会在下一个零件处计入成本，
        # 因此不会重复计数。
        counted = previous is not None or entry_costs is not None
        if counted:
            total += float(step[local_best])
        previous = (positions[index][choice], yaws[index][choice])

    return SegmentAssignment(total, tuple(cups), True)


# --------------------------------------------------------------------------- #
# 片段内求解器：束搜索（旧流水线的 beam search）
# --------------------------------------------------------------------------- #
#: 束搜索吸盘分配的默认束宽。
#:
#: 沿用旧流水线 ``module4_cup_assign.py`` 的模块级常量 ``BEAM_WIDTH = 5``，
#: 也就是旧 ``find_best_cup_assignment_beam`` 的 ``beam_width`` 默认值。
DEFAULT_BEAM_WIDTH = 5


def beam_segment_assignment(
    cost_model: CostModel,
    positions: np.ndarray,
    yaws: np.ndarray,
    allowed: np.ndarray,
    *,
    entry: Optional[np.ndarray] = None,
    exit_costs: Optional[np.ndarray] = None,
    beam_width: int = DEFAULT_BEAM_WIDTH,
) -> SegmentAssignment:
    """束搜索吸盘分配：精确 DP 的启发式消融对照。

    来源：旧流水线 ``module4_cup_assign.py`` 的
    ``find_best_cup_assignment_beam``（其模块常量 ``BEAM_WIDTH = 5`` 即本函数
    ``beam_width`` 的默认值）。这是旧 module4 与贪心并列的第二条臂。

    算法结构（与旧实现逐层对应）：

    1. 初始束只有一项：未放置任何零件、累积成本 0；
    2. 按访问顺序逐层扩展：对束中每个局部解，枚举*所有*尚未使用且可行的吸盘，
       累加该步的步进成本，得到一层候选；
    3. 候选按**累积步进成本**升序排序（稳定排序，因此结果确定），只保留前
       ``beam_width`` 个作为下一层的新束；
    4. 全部零件放置完毕后，对这 ``beam_width`` 个解各加上返回 home 位的项
       （``exit_costs``），取最小者返回 —— 返回项依赖最后使用的吸盘，因此与旧
       实现一样只在最后一层计入，不参与中间层的剪枝。

    因为每一层都丢掉了 ``beam_width`` 以外的解，结果**不会优于**精确 DP
    :func:`solve_segment_assignment`，最多与之相等；当 ``beam_width`` 不小于任一
    层的候选数（即 ``m ** n`` 量级的全枚举）时不再剪枝，此时与 DP 逐位一致。
    本求解器每层只需保存 ``beam_width`` 个局部解，因此不受
    :data:`MAX_EXACT_CUPS` 的内存护栏限制。

    成本记账与 :func:`greedy_segment_assignment` 完全一致：给出 ``entry`` 时
    首个零件从 home 位起算，``entry`` 为 ``None``（``CONTINUOUS`` 口径）时首个
    吸盘不计入成本，``exit_costs`` 为 ``None`` 时返回项按 0 计。与贪心不同的是
    这里不需要一步前瞻：每一层都枚举了全部候选。

    参数
    ----------
    cost_model, positions, yaws, allowed, entry, exit_costs:
        与 :func:`solve_segment_assignment` 完全相同；``allowed`` 为 ``False``
        的配对在扩展时被剪掉。
    beam_width:
        束宽，即每层保留的局部解个数；默认 :data:`DEFAULT_BEAM_WIDTH`。

    返回
    -------
    SegmentAssignment
        ``feasible=False`` 的判定与精确求解器一致：零件数多于吸盘数
        （``n > m``），或存在完全没有可行吸盘的零件。
    """
    positions = np.asarray(positions, dtype=float)
    yaws = np.asarray(yaws, dtype=float)
    allowed = np.asarray(allowed, dtype=bool)
    if positions.ndim != 3 or positions.shape[-1] != 3:
        raise ValueError("positions must have shape (n, m, 3)")
    n, m = positions.shape[0], positions.shape[1]
    if yaws.shape != (n, m) or allowed.shape != (n, m):
        raise ValueError(f"yaws and allowed must have shape {(n, m)}")
    if beam_width < 1:
        raise ValueError("beam_width must be >= 1")

    if n == 0:
        return SegmentAssignment(0.0, (), True)
    if n > m or not allowed.any(axis=1).all():
        return SegmentAssignment(INF, (), False)

    entry_costs = None if entry is None else np.asarray(entry, dtype=float)
    exit_terms = (
        np.zeros(m) if exit_costs is None else np.asarray(exit_costs, dtype=float)
    )

    # 束元素：(累积步进成本, 已用吸盘位掩码, 最后使用的吸盘下标, 已选吸盘序列)
    beam: List[Tuple[float, int, int, Tuple[int, ...]]] = [(0.0, 0, -1, ())]

    for index in range(n):
        candidates: List[Tuple[float, int, int, Tuple[int, ...]]] = []
        for accum, mask, last, cups in beam:
            free = [
                cup
                for cup in range(m)
                if bool(allowed[index, cup]) and not (mask >> cup) & 1
            ]
            if not free:
                continue
            columns = np.asarray(free, dtype=int)
            if index == 0:
                # 首个零件：给出 entry 时从 home 位起算；CONTINUOUS 口径下不计入
                steps = (
                    np.zeros(len(free), dtype=float)
                    if entry_costs is None
                    else entry_costs[columns]
                )
            else:
                steps = np.asarray(
                    cost_model.step(
                        positions[index - 1][last],
                        yaws[index - 1][last],
                        positions[index][columns],
                        yaws[index][columns],
                    ),
                    dtype=float,
                )
            for position, cup in enumerate(free):
                candidates.append(
                    (
                        accum + float(steps[position]),
                        mask | (1 << cup),
                        cup,
                        cups + (cup,),
                    )
                )
        if not candidates:
            return SegmentAssignment(INF, (), False)
        candidates.sort(key=lambda item: item[0])
        beam = candidates[:beam_width]

    best_total = INF
    best_cups: Tuple[int, ...] = ()
    for accum, _mask, last, cups in beam:
        total = accum + float(exit_terms[last])
        if total < best_total:
            best_total = total
            best_cups = cups
    if not np.isfinite(best_total):
        return SegmentAssignment(INF, (), False)
    return SegmentAssignment(best_total, best_cups, True)


def make_beam_solver(
    beam_width: int = DEFAULT_BEAM_WIDTH,
) -> Callable[..., SegmentAssignment]:
    """构造束宽固定的束搜索求解器，供 :data:`LOCAL_SOLVERS` 注册使用。

    默认束宽 ``5`` 与旧实现一致（``module4_cup_assign.py`` 的
    ``BEAM_WIDTH = 5``）。返回的可调用对象与 :func:`solve_segment_assignment`
    具有**完全相同**的签名
    ``(cost_model, positions, yaws, allowed, *, entry=None, exit_costs=None)``，
    束宽被闭包固定在构造参数上。
    """
    width = int(beam_width)
    if width < 1:
        raise ValueError("beam_width must be >= 1")

    def beam_solver(
        cost_model: CostModel,
        positions: np.ndarray,
        yaws: np.ndarray,
        allowed: np.ndarray,
        *,
        entry: Optional[np.ndarray] = None,
        exit_costs: Optional[np.ndarray] = None,
    ) -> SegmentAssignment:
        return beam_segment_assignment(
            cost_model,
            positions,
            yaws,
            allowed,
            entry=entry,
            exit_costs=exit_costs,
            beam_width=width,
        )

    beam_solver.__name__ = f"beam_segment_assignment(beam_width={width})"
    beam_solver.__qualname__ = beam_solver.__name__
    beam_solver.__doc__ = (
        f"束搜索吸盘分配（beam_width={width}）；来源：旧 module4_cup_assign.py 的 "
        "BEAM_WIDTH，默认 5"
    )
    return beam_solver


# --------------------------------------------------------------------------- #
# 片段到吸盘组的求解器
# --------------------------------------------------------------------------- #
def hungarian_assign(cost_matrix: np.ndarray) -> LinearAssignmentResult:
    """精确的最小成本分配，含矩形矩阵的情形。

    不可行的矩阵元必须为 ``+inf``。在调用
    :func:`scipy.optimize.linear_sum_assignment`（该函数要求输入有限）之前，
    它们会被替换成一个很大的有限值；若最优解中仍包含这类矩阵元，则结果被判为
    不可行 —— 其有效性论证见 :mod:`msgrp.evaluation.bounds` 的模块 docstring。
    """
    matrix = np.asarray(cost_matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("cost_matrix must be 2-D")
    rows, cols = matrix.shape
    if rows == 0:
        return LinearAssignmentResult((), (), 0.0, True)
    if cols == 0 or rows > cols:
        return LinearAssignmentResult((), (), INF, False)

    finite = matrix[np.isfinite(matrix)]
    if finite.size == 0:
        return LinearAssignmentResult((), (), INF, False)

    max_finite = float(finite.max())
    big = max_finite * (rows + 1) + 1.0
    working = np.where(np.isfinite(matrix), matrix, big)

    row_ind, col_ind = linear_sum_assignment(working)
    working_total = float(working[row_ind, col_ind].sum())
    if working_total >= big:
        return LinearAssignmentResult((), (), INF, False)

    total = float(matrix[row_ind, col_ind].sum())
    return LinearAssignmentResult(
        tuple(int(r) for r in row_ind), tuple(int(c) for c in col_ind), total, True
    )


def greedy_group_assign(cost_matrix: np.ndarray) -> LinearAssignmentResult:
    """逐行贪心分配，作为匈牙利算法的消融对照实现。

    按下标递增顺序处理各行，每行取仍空闲且成本最小的列。当某一行已经没有空闲
    的可行列时判定为不可行。
    """
    matrix = np.asarray(cost_matrix, dtype=float)
    rows, cols = matrix.shape
    if rows == 0:
        return LinearAssignmentResult((), (), 0.0, True)
    if cols == 0 or rows > cols:
        return LinearAssignmentResult((), (), INF, False)

    taken = np.zeros(cols, dtype=bool)
    chosen_rows: List[int] = []
    chosen_cols: List[int] = []
    total = 0.0
    for row in range(rows):
        available = np.where(~taken & np.isfinite(matrix[row]))[0]
        if available.size == 0:
            return LinearAssignmentResult((), (), INF, False)
        best = int(available[int(np.argmin(matrix[row][available]))])
        taken[best] = True
        chosen_rows.append(row)
        chosen_cols.append(best)
        total += float(matrix[row][best])
    return LinearAssignmentResult(tuple(chosen_rows), tuple(chosen_cols), total, True)


#: 片段内求解器注册表：``(cost_model, positions, yaws, allowed, entry, exit_costs)``。
LOCAL_SOLVERS: Registry[Callable[..., SegmentAssignment]] = Registry("local assignment solver")
LOCAL_SOLVERS.add("dp", solve_segment_assignment, doc="精确位掩码动态规划")
LOCAL_SOLVERS.add("greedy", greedy_segment_assignment, doc="最近吸盘贪心")
LOCAL_SOLVERS.add(
    "beam",
    make_beam_solver(),
    doc=f"束搜索吸盘分配（旧 module4；束宽 {DEFAULT_BEAM_WIDTH}）",
)

#: 片段到吸盘组求解器注册表：``(cost_matrix) -> LinearAssignmentResult``。
GROUP_SOLVERS: Registry[Callable[..., LinearAssignmentResult]] = Registry("group assignment solver")
GROUP_SOLVERS.add("hungarian", hungarian_assign, doc="精确匈牙利算法")
GROUP_SOLVERS.add("greedy", greedy_group_assign, doc="逐行贪心")


# --------------------------------------------------------------------------- #
# 同一实例的所有分配共享的位姿表
# --------------------------------------------------------------------------- #
@dataclass
class PoseTables:
    """为每个 ``(part, cup)`` 配对预先计算的 TCP 位姿。

    一次性构建这些表，才能让反复的精确评估可承受：每个候选顺序都复用同一个
    ``(P, M, 3)`` 数组。
    """

    positions: np.ndarray
    yaws: np.ndarray
    allowed: np.ndarray
    home_position: np.ndarray
    home_yaw: float

    @property
    def shape(self) -> Tuple[int, int]:
        """``(n_parts, n_cups)``."""
        return self.positions.shape[0], self.positions.shape[1]


def build_pose_tables(instance: Instance) -> PoseTables:
    """构建实例的 TCP 位姿表（唯一数据来源）。"""
    from ..core.geometry import build_tcp_poses

    positions, yaws = build_tcp_poses(instance.part_poses(), instance.cup_offsets())
    return PoseTables(
        positions=positions,
        yaws=yaws,
        allowed=instance.feasible_mask,
        home_position=instance.home.position,
        home_yaw=instance.home.yaw,
    )


# --------------------------------------------------------------------------- #
# 流水线使用的阶段 3 求解器
# --------------------------------------------------------------------------- #
@ASSIGNERS("local_dp_hungarian")
class LocalDPHungarianAssigner(Assigner):
    """两级精确吸盘分配：轮次内用局部 DP，轮次间用匈牙利算法。

    参数
    ----------
    local_solver, group_solver:
        :data:`LOCAL_SOLVERS` / :data:`GROUP_SOLVERS` 中的名称。默认使用精确
        求解器；贪心变体的存在是为了衡量精确性的价值（消融 *V0..V3*）。
    """

    name = "local_dp_hungarian"

    def __init__(
        self, local_solver: str = "dp", group_solver: str = "hungarian"
    ) -> None:
        self.local_solver_name = local_solver
        self.group_solver_name = group_solver
        self._local_solver = LOCAL_SOLVERS.get_factory(local_solver)
        self._group_solver = GROUP_SOLVERS.get_factory(group_solver)
        self._tables: Optional[PoseTables] = None
        self._prepared_for: Optional[Tuple[int, int]] = None
        #: ``(片段零件下标, 组内吸盘下标, 口径) -> SegmentAssignment`` 的记忆化。
        #:
        #: 命中率来源：块级搜索的一次移动只改变一到两个片段，其余 ``(片段, 组)``
        #: 子问题在相邻候选之间完全重复。命中时省掉一次 ``O(n * m * 2^m)`` 的 DP，
        #: 实测把 60 零件 / 5x12 吸盘的一次精确评估从 ~90 ms 降到 ~20 ms。
        self._dp_cache: "OrderedDict[Tuple[Any, ...], SegmentAssignment]" = OrderedDict()
        self._dp_cache_limit = int(DEFAULT_DP_CACHE_SIZE)

    # ------------------------------------------------------------- 生命周期
    def prepare(self, instance: Instance, cost_model: CostModel) -> "PoseTables":
        """构建（并缓存）该实例的 TCP 位姿表。"""
        self._tables = build_pose_tables(instance)
        self._prepared_for = (id(instance), id(cost_model))
        self._dp_cache.clear()
        return self._tables

    @staticmethod
    def _build_pose_tables(instance: Instance) -> Tuple[np.ndarray, np.ndarray]:
        """为兼容旧私有 API 的调用方而保留。"""
        tables = build_pose_tables(instance)
        return tables.positions, tables.yaws

    def _ensure_tables(self, instance: Instance, cost_model: CostModel) -> PoseTables:
        if self._tables is None or self._prepared_for != (id(instance), id(cost_model)):
            return self.prepare(instance, cost_model)
        return self._tables

    # -------------------------------------------------------------- 阶段 3
    def assign(
        self,
        instance: Instance,
        cost_model: CostModel,
        segments: Sequence[Sequence[int]],
        *,
        regime: CostRegime = CostRegime.PER_ROUND,
    ) -> AssignmentResult:
        """在划分与顺序都固定时求解吸盘分配。"""
        regime = CostRegime.from_value(regime)
        if instance.has_multi_cup_demand:
            raise NotImplementedError(
                "instances with parts requiring several cups are not supported by "
                "this assigner yet: extend solve_segment_assignment to grouped "
                "demands (see docs/extension_points.md, item A2)"
            )
        segments = tuple(tuple(segment) for segment in segments)
        meta: Dict[str, Any] = {
            "local_solver": self.local_solver_name,
            "group_solver": self.group_solver_name,
            "regime": regime.value,
            "n_segments": len(segments),
            "n_groups": instance.n_groups,
        }
        if regime is CostRegime.NO_HOME and len(segments) != instance.n_groups:
            # 一次性抓取要求"片段 <-> 吸盘组"构成双射：工具上的每个组恰好服务一个
            # 片段。片段数不等意味着编排有误（通常是聚类器把某个簇切成了两段），
            # 报告不可行而不是给出一个组未被使用的解。
            return AssignmentResult(
                group_ids=(),
                cup_ids=(),
                local_costs=(),
                feasible=False,
                cost_matrix=np.full((len(segments), instance.n_groups), INF),
                meta={
                    **meta,
                    "reason": (
                        "no_home needs one segment per cup group (a bijection), got "
                        f"{len(segments)} segments for {instance.n_groups} groups"
                    ),
                },
            )
        tables = self._ensure_tables(instance, cost_model)
        cost_matrix, local = self.build_cost_matrix(
            instance, cost_model, segments, regime, tables=tables
        )
        assignment = self.assign_segments_to_groups(cost_matrix)

        if not assignment.feasible:
            return AssignmentResult(
                group_ids=(),
                cup_ids=(),
                local_costs=(),
                feasible=False,
                cost_matrix=cost_matrix,
                meta={**meta, "reason": "no feasible segment-to-group assignment"},
            )

        group_ids: List[int] = []
        cup_ids: List[Tuple[int, ...]] = []
        local_costs: List[float] = []
        for row, col in assignment.pairs():
            group = instance.cup_groups[col]
            result = local[(row, col)]
            group_ids.append(group.id)
            cup_ids.append(tuple(group.cup_ids[i] for i in result.cup_indices))
            local_costs.append(result.cost)

        return AssignmentResult(
            group_ids=tuple(group_ids),
            cup_ids=tuple(cup_ids),
            local_costs=tuple(local_costs),
            feasible=True,
            cost_matrix=cost_matrix,
            meta=meta,
        )

    # --------------------------------------------------------- 可覆盖点
    def build_cost_matrix(
        self,
        instance: Instance,
        cost_model: CostModel,
        segments: Sequence[Sequence[int]],
        regime: CostRegime,
        *,
        tables: Optional[PoseTables] = None,
    ) -> Tuple[np.ndarray, Dict[Tuple[int, int], SegmentAssignment]]:
        """由各轮次最优成本构成的 ``(n_segments x n_groups)`` 矩阵。

        这是**增量评估**（扩展点 *P1*）的天然改动点：一次邻域移动只会改变
        一到两个片段，因此只需重算受影响的行。
        """
        tables = tables or self._ensure_tables(instance, cost_model)
        n_segments, n_groups = len(segments), instance.n_groups
        matrix = np.full((n_segments, n_groups), INF)
        local: Dict[Tuple[int, int], SegmentAssignment] = {}

        for row, segment in enumerate(segments):
            size = len(segment)
            if size == 0 or size > instance.capacity:
                continue
            part_rows = [instance.part_index(part_id) for part_id in segment]
            for col, group in enumerate(instance.cup_groups):
                if size > group.size:
                    continue
                result = self.local_segment_cost(
                    instance,
                    cost_model,
                    part_rows,
                    [instance.cup_index(cup_id) for cup_id in group.cup_ids],
                    regime,
                    tables,
                )
                matrix[row, col] = result.cost
                local[(row, col)] = result
        return matrix, local

    def local_segment_cost(
        self,
        instance: Instance,
        cost_model: CostModel,
        part_rows: Sequence[int],
        cup_cols: Sequence[int],
        regime: CostRegime,
        tables: PoseTables,
    ) -> SegmentAssignment:
        """精确求解单个 ``(segment, cup group)`` 子问题。

        结果按 ``(零件下标序列, 吸盘下标序列, 口径)`` 记忆化：块级搜索的一次移动
        只改变一到两个片段，其余子问题在相邻候选之间完全重复。命中时省掉一次
        ``O(n * m * 2^m)`` 的位掩码 DP。缓存的生命周期与 :meth:`prepare` 绑定
        （位姿表与代价模型一变就清空），因此不存在跨实例串味。
        """
        key = (
            tuple(int(r) for r in part_rows),
            tuple(int(c) for c in cup_cols),
            regime.value,
            self._prepared_for,
        )
        cached = self._dp_cache.get(key)
        if cached is not None:
            self._dp_cache.move_to_end(key)
            return cached

        rows = np.asarray(part_rows, dtype=int)
        cols = np.asarray(cup_cols, dtype=int)
        positions = tables.positions[np.ix_(rows, cols)]
        yaws = tables.yaws[np.ix_(rows, cols)]
        allowed = tables.allowed[np.ix_(rows, cols)]

        entry = exit_costs = None
        if regime is CostRegime.PER_ROUND:
            entry = np.asarray(
                cost_model.step(
                    tables.home_position, tables.home_yaw, positions[0], yaws[0]
                ),
                dtype=float,
            )
            exit_costs = np.asarray(
                cost_model.step(
                    positions[-1], yaws[-1], tables.home_position, tables.home_yaw
                ),
                dtype=float,
            )

        result = self._local_solver(
            cost_model,
            positions,
            yaws,
            allowed,
            entry=entry,
            exit_costs=exit_costs,
        )
        if len(self._dp_cache) >= self._dp_cache_limit:
            self._dp_cache.popitem(last=False)
        self._dp_cache[key] = result
        return result

    def assign_segments_to_groups(self, cost_matrix: np.ndarray) -> LinearAssignmentResult:
        """求解片段到吸盘组的分配。

        **联合划分/分配**求解器（扩展点 *C2*）的天然改动点：把匈牙利步骤替换
        为带容量的流模型，即可将聚类与分配精确耦合起来。
        """
        return self._group_solver(cost_matrix)

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "local_solver": self.local_solver_name,
            "group_solver": self.group_solver_name,
        }
