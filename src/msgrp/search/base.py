"""搜索层：预算、统一记账与（基线）搜索算法。

此处落实两条来自实验方法学的原则：

**统一记账。**  每个算法都只能通过精确评估器外层的
:class:`Objective` 包装器来访问评估器。该包装器持有评估计数器、缓存与
当前最优解；因此算法无法报告经由其他代码路径得到的数值。不同算法的
结果由此具备可比性。

**显式预算。**  :class:`Budget` 要么是*精确评估*次数，要么是 CPU 时间
上限。当内层求解器为精确求解器时，固定评估次数研究与等算力研究的
差别十分显著（每次精确评估的开销是贪心评估的 5-10 倍），因此预算也是
结果记录的一部分。
"""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.registry import Registry
from ..core.solution import Solution
from ..evaluation.pipeline import Evaluator

__all__ = [
    "BudgetExhausted",
    "Budget",
    "Objective",
    "SearchResult",
    "SearchAlgorithm",
    "SEARCHERS",
    "MIN_ATTEMPTS",
    "ATTEMPT_FACTOR",
]


class BudgetExhausted(Exception):
    """评估预算耗尽时由 :class:`Objective` 抛出。"""


#: 候选评估调用次数的安全上限：与评估预算无关的最小值。
MIN_ATTEMPTS = 1000

#: 候选评估调用次数上限相对评估预算的倍数。
#:
#: 预算按**唯一评估**计数（缓存命中不计入），这是跨算法可比的前提；但若某算法的
#: 邻域被穷尽（例如实例只有 1 个零件时全排列唯一），它的所有候选都会命中缓存，
#: 计数永不增长，``while True`` 就会空转。因此在唯一评估计数之外再加一道
#: "调用次数"闸门：允许 ``ATTEMPT_FACTOR`` 倍于评估预算的重复调用（正常算法远远
#: 用不到），超过即判定为邻域穷尽并终止。
ATTEMPT_FACTOR = 100


@dataclass
class Budget:
    """单次运行的评估预算。

    通常只设置 ``max_evaluations`` / ``time_limit_s`` 其中之一；
    若两者都设置，则先达到者终止运行。``seed`` 使算法可复现，
    并随结果一同记录。

    ``evaluations`` 统计**唯一**精确评估（缓存未命中），``attempts`` 统计全部候选
    评估调用（含缓存命中），后者只用于防止邻域穷尽时的空转。
    """

    max_evaluations: Optional[int] = None
    time_limit_s: Optional[float] = None
    max_attempts: Optional[int] = None
    seed: int = 0
    label: str = ""

    evaluations: int = 0
    cache_hits: int = 0
    attempts: int = 0
    started_at: float = field(default=0.0, repr=False)

    def start(self) -> "Budget":
        """重置计数器并启动计时。"""
        self.evaluations = 0
        self.cache_hits = 0
        self.attempts = 0
        self.started_at = time.perf_counter()
        return self

    @property
    def elapsed(self) -> float:
        """自 :meth:`start` 起经过的秒数。"""
        return time.perf_counter() - self.started_at

    @property
    def attempt_limit(self) -> Optional[int]:
        """候选调用次数上限：显式设置优先，否则由评估预算推导。"""
        if self.max_attempts is not None:
            return self.max_attempts
        if self.max_evaluations is not None:
            return max(MIN_ATTEMPTS, ATTEMPT_FACTOR * self.max_evaluations)
        return None

    @property
    def exhausted(self) -> bool:
        """``True`` 表示预算已耗尽。"""
        if self.max_evaluations is not None and self.evaluations >= self.max_evaluations:
            return True
        if self.time_limit_s is not None and self.elapsed >= self.time_limit_s:
            return True
        return False

    def tick(self) -> None:
        """记入一次精确评估；预算耗尽时抛出异常。"""
        if self.exhausted:
            raise BudgetExhausted(
                f"budget exhausted after {self.evaluations} evaluations "
                f"({self.elapsed:.2f}s)"
            )
        self.evaluations += 1

    def tick_attempt(self) -> None:
        """记入一次候选评估调用（含缓存命中）；用于切断空转。

        语义为"最多允许 :attr:`attempt_limit` 次调用"：超限或预算已耗尽时抛异常，
        且抛出时不再累加计数。两种终止情形：
        1. 调用次数达到上限 → 邻域已被穷尽；
        2. 预算本身已耗尽（缓存命中也必须停止，否则唯一评估计数停滞时会永远跑下去）。
        """
        limit = self.attempt_limit
        if limit is not None and self.attempts >= limit:
            raise BudgetExhausted(
                f"candidate attempts reached {self.attempts} (limit {limit}) with only "
                f"{self.evaluations} unique evaluations: the neighbourhood appears "
                f"exhausted, stopping the search"
            )
        if self.exhausted:
            raise BudgetExhausted(
                f"budget exhausted after {self.evaluations} evaluations "
                f"({self.elapsed:.2f}s)"
            )
        self.attempts += 1

    def as_dict(self) -> Dict[str, Any]:
        """可序列化表示，随每条结果一同保存。"""
        return {
            "max_evaluations": self.max_evaluations,
            "time_limit_s": self.time_limit_s,
            "max_attempts": self.attempt_limit,
            "seed": self.seed,
            "label": self.label,
            "evaluations": self.evaluations,
            "attempts": self.attempts,
            "cache_hits": self.cache_hits,
            "elapsed_sec": self.elapsed,
        }


class Objective:
    """搜索所最小化的精确目标函数，带缓存与记账。

    参数
    ----------
    evaluator:
        精确流水线评估器（阶段 1-3 + 记账）。
    budget:
        与搜索共享的预算对象；无界使用时可为 ``None``。
    objective:
        ``"total_cost"``（默认）或 ``"makespan"`` —— 后者在不改动求解器的
        前提下把框架变为 min-max / 节拍（cycle-time）变体。
    cache:
        按候选序列缓存精确成本。插入/2-opt 邻域中重复候选很常见，
        缓存可让*有效*评估次数在不同算法之间保持诚实。
    """

    def __init__(
        self,
        evaluator: Evaluator,
        budget: Optional[Budget] = None,
        *,
        objective: str = "total_cost",
        cache: bool = True,
    ) -> None:
        if objective not in ("total_cost", "makespan"):
            raise ValueError("objective must be 'total_cost' or 'makespan'")
        self.evaluator = evaluator
        self.budget = budget
        self.objective_name = objective
        self.cache_enabled = bool(cache)
        self._cache: Dict[Tuple[int, ...], Tuple[float, Solution]] = {}
        self.best_cost = math.inf
        self.best_sequence: Tuple[int, ...] = tuple(evaluator.instance.part_ids)
        self.best_solution: Optional[Solution] = None
        self.history: List[Tuple[int, float]] = []
        self.n_evaluations = 0
        self.n_cache_hits = 0
        self.n_attempts = 0

    # ---------------------------------------------------------------- 接口
    def __call__(self, ordered_part_ids: Sequence[int]) -> float:
        """候选顺序的成本（即搜索的目标函数）。"""
        return self.cost(ordered_part_ids)

    def cost(self, ordered_part_ids: Sequence[int]) -> float:
        """候选顺序的成本，并更新当前最优解。

        每次调用都先经 :meth:`Budget.tick_attempt`：预算耗尽（即使本次是缓存命中）
        或调用次数超限时都会抛 ``BudgetExhausted``，从而避免"候选全命中缓存 ⇒
        唯一评估计数停滞 ⇒ ``while True`` 空转"。
        """
        key = tuple(int(pid) for pid in ordered_part_ids)
        if self.budget is not None:
            self.budget.tick_attempt()
        self.n_attempts += 1

        if self.cache_enabled and key in self._cache:
            value, _ = self._cache[key]
            if self.budget is not None:
                self.budget.cache_hits += 1
            self.n_cache_hits += 1
            return value

        if self.budget is not None:
            self.budget.tick()
        solution = self.evaluator.evaluate(key)
        value = (
            solution.total_cost
            if self.objective_name == "total_cost"
            else solution.makespan
        )
        self.n_evaluations += 1
        if self.cache_enabled:
            self._cache[key] = (value, solution)

        if value < self.best_cost - 1e-12:
            self.best_cost = float(value)
            self.best_sequence = key
            self.best_solution = solution
            self.history.append((self.n_evaluations, float(value)))
        return float(value)

    def solution(self, ordered_part_ids: Sequence[int]) -> Solution:
        """候选顺序的完整解（必要时进行评估）。"""
        key = tuple(int(pid) for pid in ordered_part_ids)
        if key in self._cache:
            return self._cache[key][1]
        self.cost(key)
        return self._cache[key][1]

    def clear_cache(self) -> None:
        """丢弃缓存的成本（很少需要；用于长时间运行以约束内存）。"""
        self._cache.clear()

    @property
    def n_unique(self) -> int:
        """已评估的不同候选数量。"""
        return self.n_evaluations

    def describe(self) -> Dict[str, Any]:
        """记账信息的可序列化描述。"""
        return {
            "objective": self.objective_name,
            "evaluations": self.n_evaluations,
            "attempts": self.n_attempts,
            "cache_hits": self.n_cache_hits,
            "cache_size": len(self._cache),
            "best_cost": self.best_cost,
        }


@dataclass
class SearchResult:
    """一次搜索运行的结果，包含记账记录。"""

    algorithm: str
    best_cost: float
    best_sequence: Tuple[int, ...]
    solution: Optional[Solution]
    evaluations: int
    cache_hits: int
    elapsed: float
    budget: Dict[str, Any] = field(default_factory=dict)
    history: List[Tuple[int, float]] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def feasible(self) -> bool:
        """``True`` 表示已找到可行方案。"""
        return self.solution is not None and self.solution.feasible

    def as_dict(self, *, include_solution: bool = True) -> Dict[str, Any]:
        """可序列化表示。"""
        data: Dict[str, Any] = {
            "algorithm": self.algorithm,
            "best_cost": None if not math.isfinite(self.best_cost) else self.best_cost,
            "best_sequence": list(self.best_sequence),
            "evaluations": self.evaluations,
            "cache_hits": self.cache_hits,
            "elapsed_sec": self.elapsed,
            "budget": self.budget,
            "history": [[evaluation, cost] for evaluation, cost in self.history],
            "feasible": self.feasible,
            "meta": self.meta,
        }
        if include_solution and self.solution is not None:
            data["solution"] = self.solution.as_dict()
        return data


class SearchAlgorithm(ABC):
    """在吸取顺序上进行搜索的算法接口。

    候选的语义（写算法前必须知道）
    ------------------------------
    搜索的**候选是一条完整的零件排列**（``instance.part_ids`` 的排列），
    通过 ``objective(candidate) -> float`` 取得它的精确总成本。**候选里没有吸盘**：
    "哪个吸盘吸哪个零件" 由评估器内部的阶段 3 精确求解，搜索既看不到也无需表达它。

    该排列同时编码了两件事（经典表示方式）：

    * **划分**：由聚类器按容量切段得到（``SequentialClusterer`` 即"每 capacity 个切一段"）；
    * **轮内顺序**：各段内部的先后。

    前提条件：排列要真的影响目标函数，**聚类器必须使用传入的排列**。若换成一个
    忽略 ``ordered_part_ids`` 的空间聚类器（如 ``balanced_kmeans``），目标函数会
    变成常数——搜索不会报错，只会空转并在尝试次数闸门处停下，返回一个"看起来正常
    但没有任何搜索意义"的方案。要做"固定空间划分 + 搜索轮内顺序"，需要让聚类器
    保留传入排列在各簇内部的相对顺序。
    """

    name: ClassVar[str] = "search"
    objective_name: ClassVar[str] = "total_cost"

    #: 目标函数是否缓存候选成本；对需要严格单调评估次数的算法应将其关闭。
    use_cache: ClassVar[bool] = True

    @abstractmethod
    def _run(self, instance, objective: Objective, rng: np.random.Generator) -> None:
        """探索候选，直到预算抛出 :class:`BudgetExhausted`。

        各实现必须仅通过 ``objective`` 上报进展，
        以确保每个算法的记账方式完全一致。
        """

    def initial_sequence(self, instance) -> Tuple[int, ...]:
        """默认起始顺序（实例顺序）。"""
        return tuple(instance.part_ids)

    def solve(
        self,
        evaluator: Evaluator,
        budget: Optional[Budget] = None,
        *,
        sequence: Optional[Sequence[int]] = None,
    ) -> SearchResult:
        """在评估器上运行算法，并返回带记账的结果。"""
        instance = evaluator.instance
        budget = budget or Budget()
        budget.start()
        objective = Objective(
            evaluator, budget, objective=self.objective_name, cache=self.use_cache
        )
        rng = np.random.default_rng(budget.seed)

        try:
            # 先评估一次起点（默认即零件编号顺序），保证"算法结果不劣于该顺序"
            # 这一契约；零预算或已耗尽的预算在此时即终止，不进入算法主体。
            if sequence is not None:
                objective.cost(sequence)
            else:
                objective.cost(self.initial_sequence(instance))
            self._run(instance, objective, rng)
        except BudgetExhausted:
            pass

        return SearchResult(
            algorithm=self.name,
            best_cost=objective.best_cost,
            best_sequence=objective.best_sequence,
            solution=objective.best_solution,
            evaluations=objective.n_evaluations,
            cache_hits=objective.n_cache_hits,
            elapsed=budget.elapsed,
            budget=budget.as_dict(),
            history=list(objective.history),
            meta={"params": self.describe(), "objective": objective.describe()},
        )

    #: 目标函数是否缓存候选成本；对需要严格单调评估次数的算法应将其关闭。
    use_cache: ClassVar[bool] = True

    def describe(self) -> Dict[str, Any]:
        """可序列化的算法参数。"""
        return {"name": self.name}

    def __repr__(self) -> str:  # pragma: no cover - 仅用于展示
        return f"{type(self).__name__}({self.describe()})"


#: 搜索算法注册表。
SEARCHERS: Registry[SearchAlgorithm] = Registry("search algorithm")
