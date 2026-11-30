"""用于认证快速求解器的暴力枚举参考实现。

这些实现有意写得又慢又简单：它们对极小实例枚举整个解空间。测试套件用它们来证明

* 位掩码动态规划（:func:`msgrp.decomposition.assignment.solve_segment_assignment`）
  与一个独立的、基于字典的动态规划以及吸盘单射的完全枚举结果一致，并且
* 端到端流水线的成本，对于小实例而言等于在所有零件排列与轮次切分上的真实最优值。

由于 ``CONTINUOUS`` 核算口径通过一轮中*最后一个*零件的吸盘分配把相邻轮次耦合
起来，穷举参考实现只在单轮情形下才可行（此时两种口径重合）；因此该函数会明确报错，
而不是悄悄返回一个错误的数值。
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.cost_models import CostModel
from ..core.instance import Instance
from ..core.solution import RoundSolution, Solution
from ..core.types import CostRegime
from ..decomposition.assignment import (
    INF,
    PoseTables,
    SegmentAssignment,
    build_pose_tables,
)

__all__ = [
    "reference_local_dp",
    "brute_force_segment_assignment",
    "brute_force_plan",
]


def reference_local_dp(
    cost_model: CostModel,
    positions: np.ndarray,
    yaws: np.ndarray,
    allowed: np.ndarray,
    *,
    entry: Optional[np.ndarray] = None,
    exit_costs: Optional[np.ndarray] = None,
) -> SegmentAssignment:
    """基于字典的位掩码动态规划——快速内核的可读参考实现。

    语义与 :func:`msgrp.decomposition.assignment.solve_segment_assignment` 相同，
    但用普通的 Python 字典与循环实现。
    """
    positions = np.asarray(positions, dtype=float)
    yaws = np.asarray(yaws, dtype=float)
    allowed = np.asarray(allowed, dtype=bool)
    n, m = positions.shape[0], positions.shape[1]
    if n == 0:
        return SegmentAssignment(0.0, (), True)
    if n > m or not allowed.any(axis=1).all():
        return SegmentAssignment(INF, (), False)

    entry_costs = np.zeros(m) if entry is None else np.asarray(entry, dtype=float)
    exit_terms = np.zeros(m) if exit_costs is None else np.asarray(exit_costs, dtype=float)

    dp: Dict[Tuple[int, int], float] = {}
    parent: Dict[Tuple[int, int], int] = {}
    for cup in range(m):
        if allowed[0, cup]:
            dp[(1 << cup, cup)] = float(entry_costs[cup])
            parent[(1 << cup, cup)] = -1

    for index in range(1, n):
        nxt: Dict[Tuple[int, int], float] = {}
        for (mask, last), cost in dp.items():
            for cup in range(m):
                if mask >> cup & 1 or not allowed[index, cup]:
                    continue
                delta = float(
                    cost_model.step(
                        positions[index - 1, last],
                        yaws[index - 1, last],
                        positions[index, cup],
                        yaws[index, cup],
                    )
                )
                key = (mask | (1 << cup), cup)
                value = cost + delta
                if value < nxt.get(key, INF):
                    nxt[key] = value
                    parent[key] = last
        dp = nxt
        if not dp:
            return SegmentAssignment(INF, (), False)

    best_key: Optional[Tuple[int, int]] = None
    best_value = INF
    for (mask, last), cost in dp.items():
        total = cost + float(exit_terms[last])
        if total < best_value:
            best_value, best_key = total, (mask, last)
    if best_key is None or not np.isfinite(best_value):
        return SegmentAssignment(INF, (), False)

    cups = [0] * n
    key = best_key
    for index in range(n - 1, -1, -1):
        mask, last = key
        cups[index] = last
        previous = parent[key]
        if previous < 0:
            break
        key = (mask ^ (1 << last), previous)
    return SegmentAssignment(float(best_value), tuple(cups), True)


def brute_force_segment_assignment(
    cost_model: CostModel,
    positions: np.ndarray,
    yaws: np.ndarray,
    allowed: np.ndarray,
    *,
    entry: Optional[np.ndarray] = None,
    exit_costs: Optional[np.ndarray] = None,
) -> SegmentAssignment:
    """穷举枚举单轮中所有可行的吸盘单射分配。"""
    positions = np.asarray(positions, dtype=float)
    yaws = np.asarray(yaws, dtype=float)
    allowed = np.asarray(allowed, dtype=bool)
    n, m = positions.shape[0], positions.shape[1]
    if n == 0:
        return SegmentAssignment(0.0, (), True)
    if n > m:
        return SegmentAssignment(INF, (), False)
    entry_costs = np.zeros(m) if entry is None else np.asarray(entry, dtype=float)
    exit_terms = np.zeros(m) if exit_costs is None else np.asarray(exit_costs, dtype=float)

    best_value = INF
    best_cups: Tuple[int, ...] = ()
    for candidate in itertools.permutations(range(m), n):
        if any(not allowed[index, cup] for index, cup in enumerate(candidate)):
            continue
        value = float(entry_costs[candidate[0]])
        for index in range(1, n):
            value += float(
                cost_model.step(
                    positions[index - 1, candidate[index - 1]],
                    yaws[index - 1, candidate[index - 1]],
                    positions[index, candidate[index]],
                    yaws[index, candidate[index]],
                )
            )
        value += float(exit_terms[candidate[-1]])
        if value < best_value:
            best_value, best_cups = value, tuple(candidate)
    if not np.isfinite(best_value):
        return SegmentAssignment(INF, (), False)
    return SegmentAssignment(best_value, best_cups, True)


def brute_force_plan(
    instance: Instance,
    cost_model: CostModel,
    *,
    regime: "CostRegime | str" = CostRegime.PER_ROUND,
    round_sizes: Optional[Sequence[int]] = None,
    tables: Optional[PoseTables] = None,
    max_parts: int = 7,
) -> Tuple[float, Optional[Solution]]:
    """极小实例上流水线解空间的真实最优值。

    枚举零件的全部排列，用 ``round_sizes`` 对其切分，并尝试所有单射的"轮次到吸盘组"
    映射以及所有可行的吸盘单射分配。这是端到端流水线所对标验证的真值。

    抛出
    ------
    ValueError
        若实例规模超过 ``max_parts``（防止意外的组合爆炸），或各轮次大小之和
        不等于零件总数。
    NotImplementedError
        对于轮次数大于 1 的 ``CONTINUOUS`` 核算口径：该口径通过最后一个零件的
        吸盘把各轮次耦合起来，因此穷举参考实现必须枚举整个耦合问题。
    """
    regime = CostRegime.from_value(regime)
    n_parts = instance.n_parts
    if n_parts > max_parts:
        raise ValueError(
            f"brute_force_plan is limited to {max_parts} parts, instance has {n_parts}"
        )
    if regime is CostRegime.CONTINUOUS and (round_sizes is None or len(round_sizes) > 1):
        raise NotImplementedError(
            "the continuous regime couples rounds through the last cup; use a "
            "single-round instance or the per-round regime for the reference"
        )

    sizes = (
        tuple(int(s) for s in round_sizes)
        if round_sizes is not None
        else (n_parts,)
    )
    if sum(sizes) != n_parts:
        raise ValueError(f"round sizes {sizes} do not sum up to {n_parts} parts")

    tables = tables or build_pose_tables(instance)
    part_ids = instance.part_ids
    best_value = INF
    best_rounds: Optional[List[RoundSolution]] = None

    for permutation in itertools.permutations(part_ids):
        segments: List[Tuple[int, ...]] = []
        cursor = 0
        for size in sizes:
            segments.append(tuple(permutation[cursor : cursor + size]))
            cursor += size
        for group_choice in itertools.permutations(range(instance.n_groups), len(segments)):
            total = 0.0
            feasible = True
            rounds: List[RoundSolution] = []
            for index, (segment, group_index) in enumerate(zip(segments, group_choice)):
                group = instance.cup_groups[group_index]
                rows = [instance.part_index(pid) for pid in segment]
                cols = [instance.cup_index(cid) for cid in group.cup_ids]
                positions = tables.positions[np.ix_(rows, cols)]
                yaws = tables.yaws[np.ix_(rows, cols)]
                allowed = tables.allowed[np.ix_(rows, cols)]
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
                result = brute_force_segment_assignment(
                    cost_model, positions, yaws, allowed, entry=entry, exit_costs=exit_costs
                )
                if not result.feasible:
                    feasible = False
                    break
                total += result.cost
                rounds.append(
                    RoundSolution(
                        index=index,
                        group_id=group.id,
                        part_ids=tuple(segment),
                        cup_ids=tuple(group.cup_ids[c] for c in result.cup_indices),
                        entry=float(entry[result.cup_indices[0]]),
                        internal=float(
                            result.cost
                            - entry[result.cup_indices[0]]
                            - exit_costs[result.cup_indices[-1]]
                        ),
                        exit=float(exit_costs[result.cup_indices[-1]]),
                    )
                )
            if not feasible:
                continue
            if total < best_value:
                best_value = total
                best_rounds = rounds

    if best_rounds is None:
        return INF, None
    return best_value, Solution(
        instance_name=instance.name,
        cost_model=cost_model.name,
        regime=regime.value,
        rounds=best_rounds,
        meta={"reference": "brute_force_plan", "round_sizes": list(sizes)},
    )
