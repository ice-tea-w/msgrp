"""使结果可比较、可审计的指标。

这里包含三个指标族：

* **质量** —— 可认证的最优性间隙 ``(UB - LB) / LB``；
* **结构** —— 解耦代价，即用代理（近似）目标优化零件吸取顺序、事后再求解吸盘
  分配，而不是两者联合求解，所损失的成本；
* **均衡** —— 循环时间统计量（完工时间、离散程度），当目标函数是单轮时间而非
  总时间时这些指标才有意义。
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence

import numpy as np

from ..core.solution import Solution

__all__ = [
    "optimality_gap",
    "gap_percent",
    "price_of_decoupling",
    "balance_report",
]


def optimality_gap(lower_bound: float, upper_bound: float) -> float:
    """相对间隙 ``(UB - LB) / LB``；当两个界无法认证时返回 ``inf``。

    间隙为负意味着这个"下界"并不有效（或上界优于该下界所声称的界限），这属于程序
    缺陷而非计算结果，调用方应作如此处理。
    """
    if not np.isfinite(upper_bound):
        return math.inf
    if not np.isfinite(lower_bound) or lower_bound <= 0.0:
        return math.inf
    return float((upper_bound - lower_bound) / lower_bound)


def gap_percent(lower_bound: float, upper_bound: float) -> float:
    """与 :func:`optimality_gap` 相同，但以百分比表示。"""
    return 100.0 * optimality_gap(lower_bound, upper_bound)


def price_of_decoupling(decoupled_cost: float, joint_cost: float) -> float:
    """把零件吸取顺序与吸盘分配分开决策所造成的相对损失。

    ``PoD = (Z_decoupled - Z_joint) / Z_joint``。``Z_joint`` 是*在循环内使用精确
    分配*来优化顺序（以及轮次划分）所得方案的成本，``Z_decoupled`` 则是由基于
    代理（近似）目标的顺序驱动的同一流水线的成本。该指标量化了"真实解嵌入评价"
    的价值。
    """
    if not np.isfinite(decoupled_cost) or not np.isfinite(joint_cost):
        return math.inf
    if joint_cost <= 0.0:
        return math.inf
    return float((decoupled_cost - joint_cost) / joint_cost)


def balance_report(solution: Solution) -> Dict[str, Any]:
    """方案的循环时间统计量（用于 min-max / 均衡性研究）。"""
    round_costs = [round_solution.cost for round_solution in solution.rounds]
    if not round_costs:
        return {
            "n_rounds": 0,
            "makespan": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "cv": 0.0,
            "balance_ratio": 1.0,
            "round_costs": [],
        }
    array = np.asarray(round_costs, dtype=float)
    mean = float(array.mean())
    std = float(array.std(ddof=0))
    return {
        "n_rounds": len(round_costs),
        "makespan": float(array.max()),
        "mean": mean,
        "std": std,
        "cv": float(std / mean) if mean > 0 else 0.0,
        "balance_ratio": solution.balance_ratio,
        "round_costs": round_costs,
    }
