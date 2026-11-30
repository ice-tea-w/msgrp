"""不分簇的纯排列蚁群（flat ACO）——结构无关的对照基线。

与 ``aco`` 的区别
-----------------
``aco`` 是旧管线的移植：带一个虚拟 ``home`` 节点、每只蚂蚁都沉积信息素、
蚂蚁数默认 ``max(10, 4n)``。本实现是一个**刻意保持简单**的对照：

* **不分簇**：算法完全不接触聚类器/片段/接缝结构，搜索变量就是全体零件的一个
  排列；轮次划分由评估器里的聚类器在这个排列上切出来（与其它算法一致）。
* **无 home 节点**：构造时随机选首件，转移只在零件之间进行。``per_round`` 的
  进入/退出项由评估器负责，算法不建模。
* **精英蚁群**：每轮只让本轮最优蚂蚁 + 历史最优蚂蚁沉积信息素，而不是所有蚂蚁。
* **直接接入代价计算**：候选的唯一评分入口是 ``objective(sequence)``——即精确
  评估器（阶段 1-3 + 真实 TCP 成本），不做任何几何代理或贪心吸盘分配。
* 蚂蚁数、迭代数都可调小，便于在固定评估预算下与块级算法横向比较。

参数
----
ant_count:
    每轮蚂蚁数（默认 32）。``n`` 很大时每轮开销 ≈ ``ant_count`` 次精确评估。
iterations:
    迭代上限（默认 500）；真正的停止通常由评估预算触发。
alpha, beta:
    信息素 / 可见度指数（默认 1.0 / 3.0）。
evaporation:
    挥发率（默认 0.30）。
q:
    沉积量系数，``amount = q / (cost + 1e-9)``。
elite_weight:
    历史最优蚂蚁的额外沉积倍数（默认 2.0；0 表示关闭精英策略）。
tau_min, tau_max:
    信息素裁剪区间，防止停滞或数值爆掉。
start:
    ``"random"``（默认，随机首件）或 ``"home"``（离 home 最近的零件起步）。

用法
----
::

    python -m msgrp search --instance data/one_pass_100_k10.json \\
        --algorithm aco_flat --regime no_home --clusterer cluster_blocks \\
        --evals 5000 --seeds 0 1 2 \\
        --params '{ant_count=32, alpha=1, beta=3, evaporation=0.3}'
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .base import SEARCHERS, Objective, SearchAlgorithm

__all__ = ["FlatAntColonySearch"]


@SEARCHERS(
    "aco_flat",
    doc="不分簇的纯排列蚁群（结构无关基线）：全体零件直接建信息素，候选直接进精确代价",
)
class FlatAntColonySearch(SearchAlgorithm):
    """纯排列蚁群（flat ACO）。

    搜索空间 = 零件的一个完整排列；不利用簇/接缝/块序任何结构。
    候选成本一律来自 ``objective(sequence)``（精确评估 + 统一记账）。
    """

    name = "aco_flat"

    def __init__(
        self,
        ant_count: int = 32,
        iterations: int = 500,
        alpha: float = 1.0,
        beta: float = 3.0,
        evaporation: float = 0.30,
        q: float = 100.0,
        elite_weight: float = 2.0,
        tau_min: float = 1e-8,
        tau_max: float = 1e4,
        start: str = "random",
    ) -> None:
        if start not in ("random", "home"):
            raise ValueError("start must be 'random' or 'home'")
        self.ant_count = max(1, int(ant_count))
        self.iterations = max(0, int(iterations))
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.evaporation = float(min(max(evaporation, 0.0), 1.0))
        self.q = float(q)
        self.elite_weight = float(max(elite_weight, 0.0))
        self.tau_min = float(tau_min)
        self.tau_max = float(max(tau_max, tau_min))
        self.start = start

    # ------------------------------------------------------------------ 构造
    def _construct(
        self,
        tau_alpha: np.ndarray,
        eta_beta: np.ndarray,
        n: int,
        rng: np.random.Generator,
        first: int,
    ) -> List[int]:
        """一只蚂蚁构造一个排列：从 ``first`` 出发，按 ``tau^a * eta^b`` 轮盘赌。"""
        order: List[int] = [int(first)]
        visited = np.zeros(n, dtype=bool)
        visited[first] = True
        current = int(first)
        for _ in range(n - 1):
            weights = tau_alpha[current] * eta_beta[current]
            weights[visited] = 0.0
            total = float(weights.sum())
            if not np.isfinite(total) or total <= 0.0:
                candidates = np.flatnonzero(~visited)
                nxt = int(candidates[int(rng.integers(candidates.size))])
            else:
                r = float(rng.random()) * total
                nxt = int(np.searchsorted(np.cumsum(weights), r))
                if nxt >= n or visited[nxt]:
                    candidates = np.flatnonzero(~visited)
                    nxt = int(candidates[int(rng.integers(candidates.size))])
            order.append(nxt)
            visited[nxt] = True
            current = nxt
        return order

    @staticmethod
    def _deposit(tau: np.ndarray, order: Sequence[int], amount: float) -> None:
        """在一条排列的相邻边上双向沉积（开放路径，不闭环）。"""
        if len(order) < 2 or amount <= 0.0:
            return
        a = np.asarray(order[:-1], dtype=int)
        b = np.asarray(order[1:], dtype=int)
        np.add.at(tau, (a, b), amount)
        np.add.at(tau, (b, a), amount)

    # -------------------------------------------------------------------- 主循环
    def _run(self, instance, objective: Objective, rng: np.random.Generator) -> None:
        n = instance.n_parts
        if n < 2:
            return
        part_ids = tuple(instance.part_ids)
        index_of = {int(pid): index for index, pid in enumerate(part_ids)}

        xy = np.asarray(instance.part_xy, dtype=float)
        distance = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
        eta = 1.0 / (distance + 1e-9)
        np.fill_diagonal(eta, 0.0)
        eta_beta = eta ** self.beta

        tau = np.ones((n, n), dtype=float)
        np.fill_diagonal(tau, 0.0)

        if self.start == "home":
            home_xy = np.array([instance.home.x, instance.home.y], dtype=float)
            first_candidates = np.argsort(np.linalg.norm(xy - home_xy, axis=1))
        else:
            first_candidates = None

        for _iteration in range(self.iterations):
            tau_alpha = tau ** self.alpha
            best_order: Optional[List[int]] = None
            best_cost = math.inf

            for _ant in range(self.ant_count):
                first = (
                    int(first_candidates[0])
                    if first_candidates is not None
                    else int(rng.integers(n))
                )
                order = self._construct(tau_alpha, eta_beta, n, rng, first)
                cost = float(
                    objective(tuple(part_ids[index] for index in order))
                )
                if cost < best_cost:
                    best_cost = cost
                    best_order = order

            # 挥发 + 精英沉积（本轮最优 + 历史最优）。
            tau *= 1.0 - self.evaporation
            if best_order is not None and math.isfinite(best_cost):
                self._deposit(tau, best_order, self.q / (best_cost + 1e-9))
            if (
                self.elite_weight > 0.0
                and objective.best_sequence
                and math.isfinite(objective.best_cost)
            ):
                elite_order = [
                    index_of[int(pid)]
                    for pid in objective.best_sequence
                    if int(pid) in index_of
                ]
                if len(elite_order) == n:
                    self._deposit(
                        tau,
                        elite_order,
                        self.elite_weight * self.q / (objective.best_cost + 1e-9),
                    )
            np.clip(tau, self.tau_min, self.tau_max, out=tau)

    # ------------------------------------------------------------------ 描述
    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "ant_count": self.ant_count,
            "iterations": self.iterations,
            "alpha": self.alpha,
            "beta": self.beta,
            "evaporation": self.evaporation,
            "q": self.q,
            "elite_weight": self.elite_weight,
            "start": self.start,
            "clustered": False,
        }
