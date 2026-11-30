"""蚁群算法（ACO）与 Tong 混合 ACO+ABC 搜索（阶段 2，零件吸取顺序规划）。

移植来源
--------
* :class:`AntColonySearch` —— 旧管线 ``_legacy_src/module3_part_path.py`` 的
  ``find_best_part_path_ant`` 及其参数块 ``ACO_ITERATIONS`` / ``ACO_ANT_COUNT`` /
  ``ACO_ALPHA`` / ``ACO_BETA`` / ``ACO_EVAPORATION`` / ``ACO_Q`` /
  ``ACO_RANDOM_STATE``。旧文件的 ``find_best_cup_assignment_greedy`` **不移植**：
  「零件 -> 吸盘」配对在新框架里由 :class:`~msgrp.evaluation.pipeline.Evaluator`
  的阶段 3 精确求解，搜索层只负责零件顺序。
* :class:`TongHybridSearch` —— 旧管线 ``_legacy_src/module3_tong.py`` 的
  ``solve_tong_for_group``（参数块 ``TONG_POP_SIZE`` / ``TONG_ITERS`` /
  ``TONG_RHO`` / ``TONG_Q`` / ``TONG_RANDOM_SEED``）及其配套函数
  ``init_pheromone`` / ``evaporate`` / ``deposit_pheromone`` /
  ``pheromone_guided_construction`` / ``initial_population`` /
  ``neighbor_solution`` / ``two_opt_local`` / ``evaluate_solution``，
  即 Tong et al. (2025) 的混合 ACO+ABC。

移植约定（对两个算法一律成立）
------------------------------
1. **评价接口**：旧实现每评价一个候选就要做一次「贪心吸盘分配 + 几何距离成本」；
   新框架统一为 ``objective(候选排列) -> float``（精确评估 + 统一记账 + 缓存），
   本模块 **只** 通过它取得任何成本，绝不直接触碰 ``Evaluator``。
2. **随机数**：旧实现自建 ``random.Random(random_state)``；新框架由
   :meth:`~msgrp.search.base.SearchAlgorithm.solve` 注入
   ``numpy.random.Generator``（种子取自 ``Budget.seed``）。因此旧参数
   ``ACO_RANDOM_STATE`` / ``TONG_RANDOM_SEED`` 不再作为构造参数，
   可复现性由 ``Budget.seed`` 保证（旧实现的逐位复现在新框架下不可能，
   只保证算法结构与参数一致）。
3. **预算**：旧实现在循环里轮询 ``budget.over()``；新框架由 ``objective``
   在预算耗尽时抛 :class:`~msgrp.search.base.BudgetExhausted`，本模块
   **不捕获** 该异常，让它直接冒泡给基类。
4. **序列类型**：一律 ``tuple[int, ...]``（旧实现是 ``list``）。
5. **搜索空间**：旧实现按「轮次（分组）」分别搜索组内顺序、再拼接；新框架的搜索
   变量是**全实例的一个完整排列**（轮次由聚类器 :class:`SequentialClusterer`
   按容量切开）。因此两个算法都在全局排列上工作，``home`` 只作为**虚拟节点**
   参与构造（蚁群）与信息素沉积，不改变搜索空间。
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .base import SEARCHERS, Objective, SearchAlgorithm
from .operators import repair_permutation, random_swap, roulette

__all__ = [
    "AntColonySearch",
    "TongHybridSearch",
]


# --------------------------------------------------------------------------- #
# 蚁群算法（ACO）
# --------------------------------------------------------------------------- #
@SEARCHERS("aco", doc="蚁群算法：信息素 × 可见度构造零件吸取顺序")
class AntColonySearch(SearchAlgorithm):
    """蚁群算法（ACO）。

    移植自 ``_legacy_src/module3_part_path.py::find_best_part_path_ant``。

    与旧实现一一对应的结构
    ----------------------
    1. **图**：``n`` 个零件节点 + 1 个 ``home`` 虚拟节点（索引 ``n``），
       信息素矩阵 ``(n+1) x (n+1)`` 初值全 1.0，可见度矩阵同样规模：
       零件间 ``1 / (d_ij + 1e-9)``、``home`` 到零件 ``1 / (d_home,i + 1e-9)``，
       对角线为 0（旧实现同此）。
    2. **构造**：每只蚂蚁从 ``home`` 出发，在未访问零件上按
       ``max(tau^alpha * eta^beta, 1e-12)`` 归一化后轮盘赌选下一个节点，
       直到访问完所有零件（当前节点不可能是 ``home``，故与旧实现一致）。
    3. **信息素更新**：每轮迭代先整体乘 ``(1 - evaporation)``，再对每只蚂蚁的
       闭环路径 ``[home] + order + [home]`` 逐条边双向沉积 ``q / (cost + 1e-9)``
       （旧实现逐蚂蚁沉积，不是只沉积最优蚂蚁）。
    4. **蚂蚁数**：``ant_count=None`` 时按旧实现自动取 ``max(10, n * 4)``。
    5. **最优解**：旧实现自己维护 ``best_sequence/best_cost``；新框架由
       ``objective`` 统一保存当前最优（基类返回），因此不再重复记账。

    相对旧实现的改动
    ----------------
    * 评价接口：每只蚂蚁的成本由 ``objective(候选排列)`` 给出（旧实现是
      「贪心吸盘分配 + 轮次成本」；吸盘分配已下沉到评价器的阶段 3）；
    * ``random_state`` 参数删除，改用注入的 ``rng``；
    * 搜索空间从「单个轮次内的顺序」变为「全实例排列」，``home`` 节点因此只
      影响构造起点与信息素闭环（旧实现的每轮独立搜索被聚类器的切分取代）；
    * 预算判断删除（异常机制接管）；
    * 旧实现「极端情况下退化为按输入顺序 + 贪心」的兜底删除：基类
      ``solve`` 已经把 ``initial_sequence(instance)`` 评估过一次，
      必然存在有限成本的当前最优。

    参数
    ----------
    iterations:
        迭代（轮）数，旧 ``ACO_ITERATIONS = 80``。
    ant_count:
        每轮蚂蚁数；``None`` 表示自动 ``max(10, n * 4)``，旧 ``ACO_ANT_COUNT = None``。
    alpha:
        信息素重要度，旧 ``ACO_ALPHA = 1.0``。
    beta:
        可见度重要度，旧 ``ACO_BETA = 3.0``。
    evaporation:
        信息素挥发率，旧 ``ACO_EVAPORATION = 0.35``。
    q:
        信息素沉积量，旧 ``ACO_Q = 100.0``。
    """

    name = "aco"

    def __init__(
        self,
        iterations: int = 80,
        ant_count: Optional[int] = None,
        alpha: float = 1.0,
        beta: float = 3.0,
        evaporation: float = 0.35,
        q: float = 100.0,
    ) -> None:
        self.iterations = max(0, int(iterations))
        self.ant_count: Optional[int] = None if ant_count is None else max(1, int(ant_count))
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.evaporation = float(evaporation)
        self.q = float(q)
        #: 最近一次 ``_run`` 实际使用的蚂蚁数（``None`` 表示尚未运行过）。
        self.effective_ant_count: Optional[int] = None

    # ------------------------------------------------------------------ 构造
    def _construct_order(
        self,
        pheromone: np.ndarray,
        heuristic: np.ndarray,
        n: int,
        home_index: int,
        rng: np.random.Generator,
    ) -> List[int]:
        """单只蚂蚁从 ``home`` 出发构造一个零件访问顺序（返回局部下标序列）。

        未访问集合按升序处理，与旧实现（``sorted(unvisited)`` / CPython 下
        小整数集合的迭代顺序）一致；转移权重为 ``tau**alpha * eta**beta``，
        下界 ``1e-12`` 防止权重全零。
        """
        unvisited: List[int] = list(range(n))
        current = home_index
        order: List[int] = []
        while unvisited:
            weights = [
                max(
                    float(pheromone[current][candidate]) ** self.alpha
                    * float(heuristic[current][candidate]) ** self.beta,
                    1e-12,
                )
                for candidate in unvisited
            ]
            position = roulette(weights, rng)
            chosen = unvisited.pop(position)
            order.append(chosen)
            current = chosen
        return order

    # -------------------------------------------------------------------- 主循环
    def _run(self, instance, objective: Objective, rng: np.random.Generator) -> None:
        part_ids = tuple(instance.part_ids)
        n = len(part_ids)
        if n < 2:
            # 退化情形：没有可交换的零件，基类已评估过初始顺序。
            return

        if self.ant_count is None:
            ant_count = max(10, n * 4)
        else:
            ant_count = self.ant_count
        self.effective_ant_count = ant_count

        # 可见度：零件间 1/d 与 home 到零件 1/d（+1e-9 防零），对角线为 0。
        xy = np.asarray(instance.part_xy, dtype=float)
        part_distance = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
        home_xy = np.array([instance.home.x, instance.home.y], dtype=float)
        home_distance = np.linalg.norm(xy - home_xy, axis=1)

        home_index = n
        node_count = n + 1
        pheromone = np.ones((node_count, node_count))
        heuristic = np.zeros((node_count, node_count))
        heuristic[:n, :n] = 1.0 / (part_distance + 1e-9)
        np.fill_diagonal(heuristic[:n, :n], 0.0)
        heuristic[home_index, :n] = 1.0 / (home_distance + 1e-9)
        heuristic[:n, home_index] = heuristic[home_index, :n]

        for _iteration in range(self.iterations):
            iteration_orders: List[List[int]] = []
            iteration_costs: List[float] = []

            for _ant in range(ant_count):
                order = self._construct_order(pheromone, heuristic, n, home_index, rng)
                sequence = tuple(part_ids[index] for index in order)
                cost = float(objective(sequence))
                iteration_orders.append(order)
                iteration_costs.append(cost)

            # 信息素蒸发（含对角线，与旧实现一致）。
            pheromone *= 1.0 - self.evaporation

            # 信息素沉积：每只蚂蚁的闭环路径 [home] + order + [home] 双向沉积。
            for order, cost in zip(iteration_orders, iteration_costs):
                deposit = self.q / (cost + 1e-9)
                route = [home_index, *order, home_index]
                for a, b in zip(route, route[1:]):
                    pheromone[a, b] += deposit
                    pheromone[b, a] += deposit

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "iterations": self.iterations,
            "ant_count": self.ant_count,
            "ant_count_effective": self.effective_ant_count,
            "alpha": self.alpha,
            "beta": self.beta,
            "evaporation": self.evaporation,
            "q": self.q,
        }


# --------------------------------------------------------------------------- #
# Tong et al. 混合 ACO+ABC 的共享算子
# --------------------------------------------------------------------------- #
# 说明：以下函数是旧 ``module3_tong.py`` 中模块级辅助函数的移植版，签名中被
# 新框架吸收的部分（``pts`` 改为 ``instance.part_xy`` 的等价数组、``depot``
# 与未使用的 ``pts`` 形参删除）已在此注明。
def _init_pheromone(n: int, tau0: float = 1.0) -> np.ndarray:
    """信息素矩阵初值全 ``tau0``（旧 ``init_pheromone``）。"""
    return np.full((n, n), float(tau0))


def _evaporate(pheromone: np.ndarray, rho: float) -> None:
    """整体挥发：``pher *= (1 - rho)``（旧 ``evaporate``）。"""
    pheromone *= 1.0 - rho


def _deposit_pheromone(
    pheromone: np.ndarray, individual: List[List[int]], amount: float
) -> None:
    """按个体（若干条路线）在相邻节点对 ``(a, b)`` 上双向沉积 ``amount``。

    旧 ``deposit_pheromone(pher, routes, pts, amount)`` 里的 ``pts`` 形参在旧实现中
    并未使用，移植时删除。
    """
    for route in individual:
        if not route:
            continue
        for a, b in zip(route, route[1:]):
            pheromone[a, b] += amount
            pheromone[b, a] += amount


def _point_distance(points: np.ndarray, a: int, b: int) -> float:
    """两个局部下标之间的 2D 欧氏距离（旧 ``dist``）。"""
    return float(np.linalg.norm(points[a] - points[b]))


def _pheromone_guided_construction(
    points: np.ndarray,
    pheromone: np.ndarray,
    rng: np.random.Generator,
    *,
    alpha: float = 1.0,
    beta: float = 2.0,
) -> List[List[int]]:
    """信息素引导的路径构造（旧 ``pheromone_guided_construction``）。

    与旧实现一致：随机选一个起点，随后在未访问节点上按
    ``tau**alpha * (1 / (d + 1e-6))**beta`` 轮盘赌扩展；权重和不为正时退化为
    在未访问节点中均匀随机（由 :func:`~msgrp.search.operators.roulette` 提供）。
    返回单车辆路线列表 ``[[...]]``；旧实现中未被使用的 ``depot`` 形参已删除。
    """
    n = len(points)
    routes: List[List[int]] = [[]]
    if n == 0:
        return routes

    unvisited: List[int] = list(range(n))
    start = int(rng.integers(n))
    routes[0].append(start)
    unvisited.remove(start)

    while unvisited:
        current = routes[0][-1]
        weights = [
            float(pheromone[current][candidate]) ** alpha
            * (1.0 / (_point_distance(points, current, candidate) + 1e-6)) ** beta
            for candidate in unvisited
        ]
        position = roulette(weights, rng)
        routes[0].append(unvisited.pop(position))

    return routes


def _two_opt_local(
    route: Sequence[int], cost_fn: Callable[[Sequence[int]], float]
) -> Tuple[List[int], float]:
    """2-opt 首次改进局部搜索（旧 ``two_opt_local``）。

    旧实现用几何路线长度 ``route_length_for_vehicle`` 打分，且以第一个点为临时
    depot；移植后每个候选（含初始解）都交给 ``cost_fn`` ——也就是精确目标函数
    ``objective`` ——打分，临时 depot 概念随之取消（新框架的每一轮进出 ``home``
    由评价器如实核算）。
    """
    best = list(route)
    best_cost = float(cost_fn(best))
    n = len(best)
    improved = True

    while improved and n > 2:
        improved = False
        for i in range(0, n - 2):
            for j in range(i + 1, n):
                candidate = best[:i] + best[i : j + 1][::-1] + best[j + 1 :]
                cost = float(cost_fn(candidate))
                if cost + 1e-9 < best_cost:
                    best, best_cost, improved = candidate, cost, True
                    break
            if improved:
                break

    return best, best_cost


def _neighbor_solution(
    individual: List[List[int]], rng: np.random.Generator
) -> List[List[int]]:
    """邻域扰动（旧 ``neighbor_solution``）：以 0.5 概率做路线内互换，
    否则做「从一条路线取出、插入另一条路线」。

    新框架的搜索空间是单个完整排列，因此个体只含一条路线，后一分支与旧实现
    面对单车辆时的行为完全相同 —— ``v2_options`` 为空，原样返回——即保持结构
    照搬，不引入旧实现没有的算子。
    """
    new = [list(route) for route in individual]
    if not new:
        return new
    v1 = int(rng.integers(len(new)))
    if not new[v1]:
        return new
    if rng.random() < 0.5 and len(new[v1]) >= 2:
        new[v1] = list(random_swap(new[v1], rng))
    else:
        v2_options = [v for v in range(len(new)) if v != v1]
        if not v2_options:
            return new
        v2 = v2_options[int(rng.integers(len(v2_options)))]
        if not new[v2]:
            return new
        index = int(rng.integers(len(new[v1])))
        value = new[v1].pop(index)
        insert_position = int(rng.integers(len(new[v2]) + 1))
        new[v2].insert(insert_position, value)
    return new


# --------------------------------------------------------------------------- #
# Tong 混合 ACO+ABC
# --------------------------------------------------------------------------- #
@SEARCHERS("tong", doc="Tong 混合 ACO+ABC：信息素构造 + 2-opt + 蜂群邻域搜索")
class TongHybridSearch(SearchAlgorithm):
    """Tong et al. (2025) 的混合 ACO+ABC 路径搜索。

    移植自 ``_legacy_src/module3_tong.py::solve_tong_for_group``。

    与旧实现一一对应的结构
    ----------------------
    1. **初始化**：信息素矩阵 ``tau0=1.0``，用 ``pheromone_guided_construction``
       生成 ``pop_size`` 个个体（单车辆路线列表），每个个体以 0.6 概率对长度 ``>= 3``
       的路线做 2-opt 改进（旧 ``initial_population``）。
    2. **雇佣蜂**：每个个体以 0.5 概率做邻域扰动、否则重新用信息素构造；随后以
       0.5 概率做 2-opt；成本更优则替换（``fv + 1e-9 < fitness[i]``），否则
       ``trial[i] += 1``。
    3. **观察蜂**：按 ``1 / (1 + fitness)`` 归一化的轮盘赌选个体，对其做邻域扰动
       并按同样的接受准则更新（``pop_size`` 次）。
    4. **信息素更新**：先按 ``rho`` 挥发，再对适应度最好的 ``max(1, pop_size // 4)``
       个个体沉积 ``q / (1 + fitness)``。
    5. **侦察蜂**：``trial[i] > limit``（``limit = max(20, n // 2)``）的个体被重
       构造并重新评价。
    6. **早停**：每 50 轮检查一次，若当前最优已等于种群最优则提前结束。
    7. **接受准则 / 种群规模 / 迭代次数 / 挥发率 / 沉积量** 全部照搬旧实现。

    相对旧实现的改动
    ----------------
    * **适应度**：旧 ``evaluate_solution`` 用「几何路线长度 + 0.10 扰动采样的
      鲁棒性项」给个体打分；新框架要求所有评价经 ``objective`` 记账，故个体适应度
      直接取精确目标函数（鲁棒性采样这一几何代理项整体删除）。
      接受准则本身（``最优才替换``）未变。
    * **2-opt**：打分函数由几何路线长度改为 ``objective``（见 ``_two_opt_local``）。
    * **序列类型**：内部路线用 ``list[int]``（与旧一致），交给 ``objective`` 前
      统一展平为 ``tuple[int, ...]``，并用 ``repair_permutation`` 保证是完整排列。
    * **搜索空间**：旧实现按轮次分别调用本函数、再拼接各轮顺序；新框架直接在
      全实例排列上搜索（轮次划分由聚类器负责），因此 ``group`` / ``motion`` /
      ``parts`` 形参被 ``instance`` 取代，``seed`` 形参被注入的 ``rng`` 取代。
    * **预算**：删除 ``budget.over()`` 轮询，``BudgetExhausted`` 直接冒泡。
    * **收尾**：旧实现末尾的「展平 + 去重 + 回映射 part_id」被省略——每个个体
      本来就是以展平后的完整排列被评价的，返回值由 ``Objective`` 保存的当前最优
      序列给出，重复记账没有必要。
    * 旧 ``find_best_cup_assignment_greedy``（转轮次结果时的吸盘分配）未移植，
      它属于评价器的阶段 3。

    参数
    ----------
    pop_size:
        种群规模，旧 ``TONG_POP_SIZE = 12``。
    iters:
        主循环迭代次数，旧 ``TONG_ITERS = 200``。
    rho:
        信息素挥发率，旧 ``TONG_RHO = 0.1``。
    q:
        信息素沉积量，旧 ``TONG_Q = 1.0``。
    alpha, beta:
        构造时的信息素 / 可见度指数，取旧 ``pheromone_guided_construction``
        的函数默认值 ``alpha=1.0``、``beta=2.0``（旧模块未把它们提为常量）。
    """

    name = "tong"

    def __init__(
        self,
        pop_size: int = 12,
        iters: int = 200,
        rho: float = 0.1,
        q: float = 1.0,
        alpha: float = 1.0,
        beta: float = 2.0,
    ) -> None:
        self.pop_size = max(1, int(pop_size))
        self.iters = max(0, int(iters))
        self.rho = float(rho)
        self.q = float(q)
        self.alpha = float(alpha)
        self.beta = float(beta)

    # ------------------------------------------------------------------ 辅助
    def _initial_population(
        self,
        points: np.ndarray,
        pheromone: np.ndarray,
        pop_size: int,
        rng: np.random.Generator,
        route_cost: Callable[[Sequence[int]], float],
    ) -> List[List[List[int]]]:
        """初始种群（旧 ``initial_population``）。"""
        population: List[List[List[int]]] = []
        for _ in range(pop_size):
            individual = _pheromone_guided_construction(
                points, pheromone, rng, alpha=self.alpha, beta=self.beta
            )
            for vi in range(len(individual)):
                if len(individual[vi]) >= 3 and rng.random() < 0.6:
                    route, _ = _two_opt_local(individual[vi], route_cost)
                    individual[vi] = route
            population.append(individual)
        return population

    # -------------------------------------------------------------------- 主循环
    def _run(self, instance, objective: Objective, rng: np.random.Generator) -> None:
        part_ids = tuple(instance.part_ids)
        n = len(part_ids)
        if n < 2:
            # 退化情形：无需搜索，基类已评估过初始顺序。
            return

        points = np.asarray(instance.part_xy, dtype=float)

        def route_cost(route: Sequence[int]) -> float:
            """局部下标路线 -> 精确目标函数（取代旧 ``route_length_for_vehicle``）。"""
            sequence = repair_permutation(
                [part_ids[index] for index in route], part_ids
            )
            return float(objective(sequence))

        def score(individual: List[List[int]]) -> float:
            """个体（若干路线）展平为完整排列后的适应度。"""
            return route_cost([index for route in individual for index in route])

        pop_size = self.pop_size
        pheromone = _init_pheromone(n, 1.0)
        population = self._initial_population(
            points, pheromone, pop_size, rng, route_cost
        )

        fitness = [score(individual) for individual in population]
        best_index = min(range(pop_size), key=lambda i: fitness[i])
        best = population[best_index]
        best_score = fitness[best_index]

        trial = [0] * pop_size
        limit = max(20, n // 2)

        for it in range(self.iters):
            # 雇佣蜂
            for i in range(pop_size):
                if rng.random() < 0.5:
                    candidate = _neighbor_solution(population[i], rng)
                else:
                    candidate = _pheromone_guided_construction(
                        points, pheromone, rng, alpha=self.alpha, beta=self.beta
                    )

                for vi in range(len(candidate)):
                    if len(candidate[vi]) >= 3 and rng.random() < 0.5:
                        route, _ = _two_opt_local(candidate[vi], route_cost)
                        candidate[vi] = route

                value = score(candidate)
                if value + 1e-9 < fitness[i]:
                    population[i] = candidate
                    fitness[i] = value
                    trial[i] = 0
                    if value < best_score:
                        best_score = value
                        best = candidate
                else:
                    trial[i] += 1

            # 观察蜂：按 1/(1+fitness) 的轮盘赌选择
            inverse = [1.0 / (1.0 + value) for value in fitness]
            for _ in range(pop_size):
                index = roulette(inverse, rng)
                candidate = _neighbor_solution(population[index], rng)
                value = score(candidate)
                if value + 1e-9 < fitness[index]:
                    population[index] = candidate
                    fitness[index] = value
                    trial[index] = 0
                    if value < best_score:
                        best_score = value
                        best = candidate
                else:
                    trial[index] += 1

            # 信息素更新：挥发 + 精英沉积
            _evaporate(pheromone, self.rho)
            sorted_index = sorted(range(pop_size), key=lambda i: fitness[i])
            topk = max(1, pop_size // 4)
            for rank in range(topk):
                deposit_amount = self.q / (1.0 + fitness[sorted_index[rank]])
                _deposit_pheromone(
                    pheromone, population[sorted_index[rank]], deposit_amount
                )

            # 侦察蜂
            for i in range(pop_size):
                if trial[i] > limit:
                    population[i] = _pheromone_guided_construction(
                        points, pheromone, rng, alpha=self.alpha, beta=self.beta
                    )
                    fitness[i] = score(population[i])
                    trial[i] = 0
                    if fitness[i] < best_score:
                        best_score = fitness[i]
                        best = population[i]

            # 早停
            if it % 50 == 49:
                if best_score <= min(fitness) + 1e-9:
                    break

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "pop_size": self.pop_size,
            "iters": self.iters,
            "rho": self.rho,
            "q": self.q,
            "alpha": self.alpha,
            "beta": self.beta,
        }
