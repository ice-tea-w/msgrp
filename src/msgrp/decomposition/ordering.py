"""阶段 2 —— 零件吸取顺序（零件吸取规划）。

排序阶段决定零件的访问次序。排序策略分为两类：

* **代理排序**（本模块）优化廉价的几何代理 —— 零件位置或零件质心距离。它们
  速度快，并为搜索提供构造解 / 初始化解。
* **搜索算法**（``msgrp.search``）优化*真实*目标函数，即由
  :class:`msgrp.evaluation.pipeline.Evaluator` 生成的完整分配方案的成本。

混用两者会在不知不觉中改变所报告数值的含义，因此每个排序策略都通过
:meth:`Orderer.describe` 声明它实际最小化的目标函数。
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from ..core.geometry import build_tcp_poses
from ..core.instance import Instance
from .interfaces import ORDERERS, Orderer

__all__ = [
    "AsGivenOrderer",
    "NearestNeighbourOrderer",
    "TwoOptOrderer",
]


def _part_points(instance: Instance, part_ids: Sequence[int]) -> np.ndarray:
    """``part_ids`` 的零件位置，形状为 ``(n, 3)`` 的数组。"""
    rows = [instance.part_index(pid) for pid in part_ids]
    return instance.part_positions[rows]


def _tcp_min_points(instance: Instance, part_ids: Sequence[int]) -> np.ndarray:
    """每个零件的代表性 TCP 点：在其允许的吸盘上取质心。

    理由：真实移动成本是在 TCP 位姿之间度量的，而零件的 TCP 位置取决于所用
    吸盘。在没有评估器可用时，在可行吸盘上取质心是一个合理的纯几何替代。
    """
    positions, _ = build_tcp_poses(instance.part_poses(), instance.cup_offsets())
    rows = [instance.part_index(pid) for pid in part_ids]
    allowed = instance.feasible_mask[rows]
    points = np.zeros((len(rows), 3))
    for index, row in enumerate(rows):
        mask = allowed[index]
        if mask.any():
            points[index] = positions[row][mask].mean(axis=0)
        else:  # pragma: no cover - 实例校验会排除该情形
            points[index] = positions[row].mean(axis=0)
    return points


@ORDERERS("as_given")
class AsGivenOrderer(Orderer):
    """保持聚类阶段产生的顺序。"""

    name = "as_given"

    def order(
        self, instance: Instance, part_ids: Sequence[int], **context: Any
    ) -> Tuple[int, ...]:
        return tuple(int(pid) for pid in part_ids)


@ORDERERS("nearest_neighbour")
class NearestNeighbourOrderer(Orderer):
    """贪心的最近邻构造。

    参数
    ----------
    metric:
        ``"part"`` 使用零件位置，``"tcp"`` 使用每个零件在其可行吸盘上的 TCP
        位置质心（更接近真实成本）。
    start:
        ``"home_nearest"``（默认）、``"first"``，或显式指定的零件 id。
    """

    name = "nearest_neighbour"

    def __init__(self, metric: str = "part", start: Any = "home_nearest") -> None:
        if metric not in ("part", "tcp"):
            raise ValueError("metric must be 'part' or 'tcp'")
        self.metric = metric
        self.start = start

    def order(
        self, instance: Instance, part_ids: Sequence[int], **context: Any
    ) -> Tuple[int, ...]:
        ids = [int(pid) for pid in part_ids]
        if len(ids) <= 1:
            return tuple(ids)
        points = (
            _part_points(instance, ids) if self.metric == "part" else _tcp_min_points(instance, ids)
        )
        remaining = list(range(len(ids)))

        if isinstance(self.start, int) and not isinstance(self.start, bool):
            first = remaining.index(instance.part_index(self.start)) if self.start in ids else 0
        elif self.start == "home_nearest":
            home = instance.home.position
            first = int(np.argmin(np.linalg.norm(points - home, axis=1)))
        else:
            first = 0

        order = [first]
        remaining.remove(first)
        while remaining:
            last_point = points[order[-1]]
            distances = np.linalg.norm(points[remaining] - last_point, axis=1)
            pick = int(remaining[int(np.argmin(distances))])
            order.append(pick)
            remaining.remove(pick)
        return tuple(ids[index] for index in order)

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "metric": self.metric, "start": str(self.start)}


@ORDERERS("two_opt")
class TwoOptOrderer(Orderer):
    """对序列做 2-opt 局部搜索。

    目标函数默认是所选度量下的*几何*开路径 —— 一个代理。若想改为最小化真实
    目标函数，可传入 ``cost_fn``（或 ``context['cost_fn']``）；搜索阶段正是
    这样做的，因此该排序策略最适合用作初始化器。
    """

    name = "two_opt"

    def __init__(
        self,
        base: str = "nearest_neighbour",
        metric: str = "part",
        max_iter: int = 200,
        cost_fn: Optional[Callable[[Instance, Sequence[int]], float]] = None,
    ) -> None:
        self.base = base
        self.metric = metric
        self.max_iter = int(max_iter)
        self.cost_fn = cost_fn

    def _points(self, instance: Instance, ids: Sequence[int]) -> np.ndarray:
        return _part_points(instance, ids) if self.metric == "part" else _tcp_min_points(instance, ids)

    def order(
        self, instance: Instance, part_ids: Sequence[int], **context: Any
    ) -> Tuple[int, ...]:
        base_orderer = ORDERERS.get_factory(self.base)(metric=self.metric) if self.base == "nearest_neighbour" else None
        sequence = (
            base_orderer.order(instance, part_ids)
            if base_orderer is not None
            else tuple(int(pid) for pid in part_ids)
        )
        sequence = list(sequence)
        if len(sequence) < 3:
            return tuple(sequence)

        cost_fn = context.get("cost_fn", self.cost_fn)
        if cost_fn is None:
            points_by_id = {
                int(pid): point
                for pid, point in zip(part_ids, self._points(instance, part_ids))
            }

            def geometric_cost(_instance: Instance, seq: Sequence[int]) -> float:
                if len(seq) < 2:
                    return 0.0
                pts = np.array([points_by_id[int(pid)] for pid in seq])
                return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))

            cost_fn = geometric_cost

        improved = True
        iterations = 0
        while improved and iterations < self.max_iter:
            improved = False
            iterations += 1
            best_cost = cost_fn(instance, sequence)
            for i in range(len(sequence) - 1):
                for j in range(i + 1, len(sequence)):
                    candidate = sequence[:i] + sequence[i : j + 1][::-1] + sequence[j + 1 :]
                    candidate_cost = cost_fn(instance, candidate)
                    if candidate_cost < best_cost - 1e-12:
                        sequence = candidate
                        best_cost = candidate_cost
                        improved = True
                        break
                if improved:
                    break
        return tuple(sequence)

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "base": self.base,
            "metric": self.metric,
            "cost": "exact" if self.cost_fn is not None else "geometric surrogate",
        }
