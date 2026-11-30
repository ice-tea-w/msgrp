"""模拟退火基线（SA）：在零件排列上做 Metropolis 接受。

与 GA / ACO / ABC 的关系
------------------------
它们都只搜索**零件排列**；排列交给评估器后，轮次由聚类器切出，吸盘由阶段 ③
的位掩码 DP + 匈牙利**精确分配**。因此 SA 的候选成本同样是"真实解嵌入"的成本，
可以直接与其它算法在固定评估预算下比较。

设计要点
--------
* **温度按初始成本归一化**：``T0 = t0_ratio · f(x0)``、``T_end = t_end_ratio · f(x0)``；
  几何降温系数由评估预算推出，使整个预算正好从 T0 降到 T_end。
* **邻域**复用 :func:`~msgrp.search.operators.random_neighbour`（2-opt / or-opt /
  1-shift / 1-swap 等概率），与旧管线一致；也可选 ``swap`` 做消融。
* **回火**：连续 ``reheat_after`` 次评估没有刷新全局最优时，把温度抬回
  ``reheat_ratio · T0``（最多 ``max_reheats`` 次），用于逃离长尾停滞。
* **记账**：所有候选只经 ``objective`` 打分，预算耗尽由 ``BudgetExhausted``
  自然终止；不缓存自身状态、不额外调用评估器。

参数
----
t0_ratio:
    初始温度相对初始成本的比例（默认 0.05）。
t_end_ratio:
    终止温度相对初始成本的比例（默认 5e-4）。
alpha:
    降温系数；``None`` 表示按 ``budget.max_evaluations`` 自动推导。
schedule_evals:
    可选；降温计划使用的评估步数。用于**等墙钟**运行：此时预算由 ``time_limit_s``
    控制、``max_evaluations`` 往往设得很大，不能拿它推导降温系数，否则温度几乎不降。
    设置成预期能在时限内完成的评估数即可。
time_based:
    默认 ``False``。开启且预算带 ``time_limit_s`` 时，按**实际经过时间**降温。
    注意：在 SA 上实测不如“按评估数校准”稳定（高温阶段单次评估更贵，时间降温会
    让搜索长期停在高温），等墙钟建议用 ``schedule_evals``。
reheat_after:
    连续多少次评估无改进后回火（默认 200；0 表示关闭回火）。
reheat_ratio:
    回火后的温度 = ``reheat_ratio · T0``（默认 0.3）。
max_reheats:
    回火次数上限（默认 5）。
neighbour:
    ``"mixed"``（默认，随机邻域）或 ``"swap"``（只用交换）。
restart_on_reheat:
    回火时是否把当前解重置为"全局最优 + 4 次随机扰动"（默认 ``False``，只升温）。
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from .base import SEARCHERS, Objective, SearchAlgorithm
from .operators import random_neighbour, random_swap

__all__ = ["SimulatedAnnealingSearch"]


@SEARCHERS(
    "sa",
    doc="模拟退火：排列邻域 + Metropolis 接受 + 按预算自动降温 + 回火",
)
class SimulatedAnnealingSearch(SearchAlgorithm):
    """模拟退火（flat permutation 版）。"""

    name = "sa"

    def __init__(
        self,
        t0_ratio: float = 0.05,
        t_end_ratio: float = 5e-4,
        alpha: Optional[float] = None,
        schedule_evals: Optional[int] = None,
        time_based: bool = False,
        reheat_after: int = 200,
        reheat_ratio: float = 0.3,
        max_reheats: int = 5,
        neighbour: str = "mixed",
        restart_on_reheat: bool = False,
    ) -> None:
        if neighbour not in ("mixed", "swap"):
            raise ValueError("neighbour must be 'mixed' or 'swap'")
        self.t0_ratio = float(max(t0_ratio, 0.0))
        self.t_end_ratio = float(max(t_end_ratio, 0.0))
        self.alpha = None if alpha is None else float(min(max(alpha, 0.5), 0.999999))
        self.schedule_evals = (
            None if schedule_evals is None else max(2, int(schedule_evals))
        )
        self.time_based = bool(time_based)
        self.reheat_after = max(0, int(reheat_after))
        self.reheat_ratio = float(min(max(reheat_ratio, 0.0), 1.0))
        self.max_reheats = max(0, int(max_reheats))
        self.neighbour = neighbour
        self.restart_on_reheat = bool(restart_on_reheat)

    # ------------------------------------------------------------------ 辅助
    def _propose(self, sequence: Tuple[int, ...], rng: np.random.Generator):
        if self.neighbour == "swap":
            return random_swap(sequence, rng)
        return random_neighbour(sequence, rng)

    def _alpha_for_budget(self, objective: Objective, t0: float, t_end: float) -> float:
        """按评估预算推出几何降温系数。"""
        if self.alpha is not None:
            return self.alpha
        if t0 <= 0.0 or t_end <= 0.0 or t_end >= t0:
            return 0.9995
        budget = objective.budget
        steps = 1
        if self.schedule_evals is not None:
            steps = max(2, int(self.schedule_evals) - 1)
        elif budget is not None and budget.max_evaluations:
            steps = max(2, int(budget.max_evaluations) - 1)
        alpha = (t_end / t0) ** (1.0 / steps)
        return float(min(max(alpha, 0.9), 0.999999))

    # -------------------------------------------------------------------- 主循环
    def _run(self, instance, objective: Objective, rng: np.random.Generator) -> None:
        if instance.n_parts < 2:
            return

        current = tuple(int(pid) for pid in objective.best_sequence)
        current_cost = float(objective.best_cost)
        reference = current_cost if math.isfinite(current_cost) and current_cost > 0 else 1.0
        t0 = self.t0_ratio * reference
        t_end = self.t_end_ratio * reference
        alpha = self._alpha_for_budget(objective, t0, t_end)
        temperature = max(t0, 1e-12)

        budget = getattr(objective, "budget", None)
        time_limit = (
            float(budget.time_limit_s)
            if budget is not None and budget.time_limit_s
            else None
        )
        time_mode = bool(
            self.time_based
            and time_limit
            and time_limit > 0
            and t0 > 0.0
            and t_end > 0.0
            and t_end < t0
        )

        best_seen = current_cost
        stall = 0
        reheats = 0

        while True:
            candidate = self._propose(current, rng)
            if candidate == current:
                continue
            cost = float(objective(candidate))
            delta = cost - current_cost

            if delta <= 0.0 or (
                temperature > 0.0
                and float(rng.random()) < math.exp(-delta / max(temperature, 1e-12))
            ):
                current, current_cost = candidate, cost

            if cost < best_seen - 1e-9 or objective.best_cost < best_seen - 1e-9:
                best_seen = min(best_seen, cost, float(objective.best_cost))
                stall = 0
            else:
                stall += 1

            if time_mode:
                progress = min(1.0, budget.elapsed / time_limit)
                temperature = max(t_end, t0 * (t_end / t0) ** progress)
            else:
                temperature = max(t_end, temperature * alpha)

            if (
                not time_mode
                and self.reheat_after
                and stall >= self.reheat_after
                and reheats < self.max_reheats
            ):
                temperature = max(temperature, self.reheat_ratio * t0)
                stall = 0
                reheats += 1
                if self.restart_on_reheat and objective.best_sequence:
                    current = tuple(int(pid) for pid in objective.best_sequence)
                    current_cost = float(objective.best_cost)
                    for _ in range(4):
                        current = self._propose(current, rng)
                    current_cost = float(objective(current))

    # ------------------------------------------------------------------ 描述
    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "t0_ratio": self.t0_ratio,
            "t_end_ratio": self.t_end_ratio,
            "alpha": self.alpha,
            "schedule_evals": self.schedule_evals,
            "time_based": self.time_based,
            "reheat_after": self.reheat_after,
            "reheat_ratio": self.reheat_ratio,
            "max_reheats": self.max_reheats,
            "neighbour": self.neighbour,
            "restart_on_reheat": self.restart_on_reheat,
        }
