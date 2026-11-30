"""在吸取顺序上的基线搜索算法（阶段 2，零件吸取规划）。

内置的三个算法有两个存在理由：它们让框架能够端到端跑通，
以及它们是新元启发式算法所参照的基线。它们都通过
:class:`~msgrp.search.base.Objective` 优化**精确**目标函数；都不使用几何
代理，因此它们报告的数值彼此可直接比较。

这里的邻域评估有意保持简单：每个候选都通过一次完整的精确评估来打分。
对小规模实例而言这没有问题，而且能让代码保持诚实；自然的升级方向 ——
仅对一次移动所触及的片段重新打分 —— 是*增量评估*扩展点
（``docs/extension_points.md`` 中的 *P1*），它应属于
:meth:`msgrp.evaluation.pipeline.Evaluator` 或分配器成本矩阵，而不是搜索层。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..decomposition.ordering import NearestNeighbourOrderer
from .base import SEARCHERS, BudgetExhausted, Objective, SearchAlgorithm

__all__ = [
    "RandomRestartSearch",
    "NearestNeighbourSearch",
    "InsertionLocalSearch",
]


def _insertion_move(sequence: Sequence[int], source: int, target: int) -> Tuple[int, ...]:
    """将 ``source`` 位置的元素移动到 ``target`` 位置（or-opt(1)）。"""
    items = list(sequence)
    value = items.pop(source)
    items.insert(target, value)
    return tuple(items)


def _swap_move(sequence: Sequence[int], i: int, j: int) -> Tuple[int, ...]:
    """交换两个位置。"""
    items = list(sequence)
    items[i], items[j] = items[j], items[i]
    return tuple(items)


@SEARCHERS("random_restart")
class RandomRestartSearch(SearchAlgorithm):
    """对顺序做纯随机采样 —— 用于健全性检查的基线。

    任何真实算法若在固定评估预算下都无法胜过它，就说明存在问题，
    这正是它值得被报告的原因。
    """

    name = "random_restart"

    def _run(self, instance, objective: Objective, rng: np.random.Generator) -> None:
        order = list(instance.part_ids)
        while True:
            rng.shuffle(order)
            objective(tuple(order))


@SEARCHERS("nearest_neighbour")
class NearestNeighbourSearch(SearchAlgorithm):
    """贪心最近邻构造，可选地后接精确 2-opt。

    参数
    ----------
    metric:
        ``"part"`` 或 ``"tcp"``；参见
        :class:`~msgrp.decomposition.ordering.NearestNeighbourOrderer`。
    two_opt:
        为 ``True`` 时，用目标函数为精确成本的 2-opt 轮次改进构造结果
        （因此更慢，但可与其他算法比较）。
    """

    name = "nearest_neighbour"

    def __init__(self, metric: str = "part", two_opt: bool = True) -> None:
        self.metric = metric
        self.two_opt = bool(two_opt)

    def initial_sequence(self, instance) -> Tuple[int, ...]:
        return NearestNeighbourOrderer(metric=self.metric).order(
            instance, instance.part_ids
        )

    def _run(self, instance, objective: Objective, rng: np.random.Generator) -> None:
        sequence = self.initial_sequence(instance)
        best = objective(sequence)
        if not self.two_opt:
            return
        n = len(sequence)
        improved = True
        while improved:
            improved = False
            for i in range(n - 1):
                for j in range(i + 1, n):
                    candidate = sequence[:i] + sequence[i : j + 1][::-1] + sequence[j + 1 :]
                    cost = objective(candidate)
                    if cost < best - 1e-12:
                        sequence, best, improved = candidate, cost, True
                        break
                if improved:
                    break

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "metric": self.metric, "two_opt": self.two_opt}


@SEARCHERS("insertion_local_search")
class InsertionLocalSearch(SearchAlgorithm):
    """多起点插入（or-opt(1)）局部搜索，采用首次改进策略。

    参数
    ----------
    n_starts:
        重启次数；第一个起点为最近邻构造，其余为随机排列。
    operator:
        ``"insert"`` 或 ``"swap"``。
    max_passes:
        每个起点的改进轮次安全上限。
    """

    name = "insertion_local_search"

    def __init__(
        self,
        n_starts: int = 1,
        operator: str = "insert",
        max_passes: int = 50,
        metric: str = "part",
    ) -> None:
        if operator not in ("insert", "swap"):
            raise ValueError("operator must be 'insert' or 'swap'")
        self.n_starts = max(1, int(n_starts))
        self.operator = operator
        self.max_passes = int(max_passes)
        self.metric = metric

    def initial_sequence(self, instance) -> Tuple[int, ...]:
        return NearestNeighbourOrderer(metric=self.metric).order(
            instance, instance.part_ids
        )

    def _run(self, instance, objective: Objective, rng: np.random.Generator) -> None:
        n = instance.n_parts
        for start in range(self.n_starts):
            if start == 0:
                sequence = self.initial_sequence(instance)
            else:
                order = list(instance.part_ids)
                rng.shuffle(order)
                sequence = tuple(order)
            best = objective(sequence)

            for _ in range(self.max_passes):
                improved = False
                for i in range(n):
                    for j in range(n):
                        if i == j:
                            continue
                        candidate = (
                            _insertion_move(sequence, i, j)
                            if self.operator == "insert"
                            else _swap_move(sequence, i, j)
                        )
                        cost = objective(candidate)
                        if cost < best - 1e-12:
                            sequence, best, improved = candidate, cost, True
                            break
                    if improved:
                        break
                if not improved:
                    break

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "n_starts": self.n_starts,
            "operator": self.operator,
            "max_passes": self.max_passes,
            "metric": self.metric,
        }
