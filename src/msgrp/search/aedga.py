"""AEDGA 风格的自适应离散遗传算法（论文迁移）。

来源与差异
----------
Chen, Liang, Qiao, Song, Yue, Yu, Suganthan, Pedrycz (2026),
*An adaptive experience-based discrete genetic algorithm for multi-trip picking
robot task scheduling in smart orchards*, Computers and Electronics in Agriculture.

原文解决的是带 makespan 约束的多机器人多趟采摘调度（MTPRTS），不是 one-pass
多吸盘路径规划。本模块保留它的三个核心机制，并迁移到“零件排列”表示上：

* **负载-距离平衡初始化**：最近邻序、绕 home 的角度扫描序、随机序混合；
* **聚类局部搜索**：在一段连续窗口（容量大小的片段）内做若干次 2-opt 试探，
  只接受精确目标下的改进；
* **经验自适应算子选择**：swap / insertion / reverse / or-opt 四个算子带成功计数，
  按轮盘赌选择，改进则给该算子加一。

原文的 makespan 修复策略没有对应物（one-pass 没有 makespan 约束），因此不复现；
这是“AEDGA 风格”的迁移，而不是逐行复现。所有候选仍只经 ``Objective`` 精确评估。
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from ..decomposition.ordering import NearestNeighbourOrderer
from .base import SEARCHERS, Objective, SearchAlgorithm
from .operators import (
    order_crossover,
    random_insertion,
    random_or_opt,
    random_reverse,
    random_swap,
    repair_permutation,
    roulette,
    shuffled,
    tournament,
)

__all__ = ["AedgaSearch"]


@SEARCHERS(
    "aedga",
    doc="AEDGA 风格：负载-距离初始化 + 聚类局部搜索 + 经验自适应算子选择",
)
class AedgaSearch(SearchAlgorithm):
    """AEDGA 风格的自适应离散 GA（零件排列版）。"""

    name = "aedga"

    def __init__(
        self,
        popsize: int = 20,
        pc: float = 0.9,
        pm: float = 0.35,
        elite: int = 2,
        local_prob: float = 0.12,
        local_moves: int = 4,
    ) -> None:
        self.popsize = max(2, int(popsize))
        self.pc = float(min(max(pc, 0.0), 1.0))
        self.pm = float(min(max(pm, 0.0), 1.0))
        self.elite = max(0, min(int(elite), self.popsize - 1))
        self.local_prob = float(min(max(local_prob, 0.0), 1.0))
        self.local_moves = max(0, int(local_moves))

    # ------------------------------------------------------------------ 初始化
    def _angle_order(self, instance) -> Tuple[int, ...]:
        home = np.asarray(instance.home.position[:2], dtype=float)
        points = np.asarray(instance.part_xy, dtype=float)
        angles = np.arctan2(points[:, 1] - home[1], points[:, 0] - home[0])
        order = np.argsort(angles)
        return tuple(int(instance.part_ids[int(i)]) for i in order)

    def _initial_population(self, instance, rng: np.random.Generator) -> List[Tuple[int, ...]]:
        pids = tuple(int(pid) for pid in instance.part_ids)
        nn = tuple(
            int(pid)
            for pid in NearestNeighbourOrderer(metric="part").order(instance, pids)
        )
        angle = self._angle_order(instance)
        seeds = [nn, angle, tuple(reversed(angle)), tuple(reversed(nn))]
        pop: List[Tuple[int, ...]] = []
        for seq in seeds:
            pop.append(repair_permutation(seq, pids))
            if len(pop) >= self.popsize:
                return pop
        while len(pop) < self.popsize:
            pop.append(repair_permutation(shuffled(pids, rng), pids))
        return pop

    # -------------------------------------------------------------------- 算子
    @staticmethod
    def _mutate(
        sequence: Tuple[int, ...],
        operator: int,
        rng: np.random.Generator,
    ) -> Tuple[int, ...]:
        if operator == 0:
            return random_swap(sequence, rng)
        if operator == 1:
            return random_insertion(sequence, rng)
        if operator == 2:
            return random_reverse(sequence, rng)
        return random_or_opt(sequence, rng, max_block=3)

    def _window_2opt(
        self,
        sequence: Tuple[int, ...],
        objective: Objective,
        instance,
        rng: np.random.Generator,
    ) -> Tuple[int, ...]:
        """在容量大小的窗口内做几次 2-opt；对应原文的聚类局部搜索。"""
        n = len(sequence)
        window = min(n, max(4, int(instance.capacity)))
        if window < 3:
            return sequence
        best = sequence
        best_cost = float(objective(sequence))
        for _ in range(self.local_moves):
            start = int(rng.integers(0, n - window + 1))
            a_local = int(rng.integers(0, window - 1))
            b_local = int(rng.integers(a_local + 1, window))
            a = start + a_local
            b = start + b_local
            candidate = (
                best[:a] + tuple(reversed(best[a : b + 1])) + best[b + 1 :]
            )
            cost = float(objective(candidate))
            if cost < best_cost - 1e-9:
                best, best_cost = candidate, cost
        return best

    # -------------------------------------------------------------------- 运行
    def _run(self, instance, objective: Objective, rng: np.random.Generator) -> None:
        if instance.n_parts < 2:
            return
        pids = tuple(int(pid) for pid in instance.part_ids)
        pop = self._initial_population(instance, rng)
        costs = [float(objective(seq)) for seq in pop]

        success = [1.0, 1.0, 1.0, 1.0]
        operators = 4

        while True:
            order = sorted(range(len(pop)), key=lambda index: costs[index])
            new_pop: List[Tuple[int, ...]] = []
            new_costs: List[float] = []
            for index in order[: self.elite]:
                new_pop.append(pop[index])
                new_costs.append(costs[index])

            while len(new_pop) < self.popsize:
                p1 = tournament(pop, costs, rng, k=3)
                p2 = tournament(pop, costs, rng, k=3)
                if p1 == p2:
                    p2 = int(rng.integers(len(pop)))
                if rng.random() < self.pc:
                    child = order_crossover(pop[p1], pop[p2], rng)
                else:
                    child = pop[p1]
                child = repair_permutation(child, pids)

                operator = roulette(success, rng)
                if rng.random() < self.pm:
                    child = repair_permutation(self._mutate(child, operator, rng), pids)
                if rng.random() < self.local_prob:
                    child = self._window_2opt(child, objective, instance, rng)

                cost = float(objective(child))
                if cost < costs[p1] - 1e-9:
                    success[operator] += 1.0
                new_pop.append(child)
                new_costs.append(cost)

            pop, costs = new_pop, new_costs

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "popsize": self.popsize,
            "pc": self.pc,
            "pm": self.pm,
            "elite": self.elite,
            "local_prob": self.local_prob,
            "local_moves": self.local_moves,
        }
