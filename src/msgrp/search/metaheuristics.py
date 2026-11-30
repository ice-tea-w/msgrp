"""移植自旧管线 ``search_algos.py`` 的四个外层元启发式算法。

本模块把旧仓库的 ``search_abc`` / ``search_ga`` / ``search_dutta`` /
``search_hga`` 按新框架的接口逐阶段搬进来（旧 ``search_random`` 与框架已有的
``random_restart`` 等价，故未重复移植）。算法结构、阶段划分、算子、参数与接受
准则均照搬旧实现；旧 ``Budget`` / ``Evaluator`` 不再搬运 —— 所有候选一律通过
:class:`~msgrp.search.base.Objective` 评估，预算耗尽由 ``Objective`` 抛出
``BudgetExhausted`` 并冒泡到 :meth:`SearchAlgorithm.solve`，本模块既不自行判断
预算，也不捕获该异常。

四个算法共同的替换清单
----------------------
1. **随机数**：旧 ``random.Random(random_state)`` → ``numpy.random.Generator``
   （``_run`` 的第三个参数），因此逐位复现旧结果不可能，但结构与参数一致；
2. **序列类型**：旧 ``list[int]`` → 不可变 ``tuple[int, ...]``；
3. **评估接口**：``ev.cost_of(perm) -> float`` → ``objective(perm) -> float``；
4. **预算**：旧 ``while not ev.b.over()`` → ``while True``，由异常终止；
   旧实现在初始化循环里"预算耗尽就 break 再用 ``inf`` 补位"的分支随之消失
   （那次 break 之后外层 ``while not over()`` 立即为假，补位是死代码）；
5. **几何**：``ctx["parts"][pid]["x"/"y"]`` → ``instance.part_xy``（行序与
   ``instance.part_ids`` 一致，用 ``instance.part_index(pid)`` 取行）；
   ``ctx["motion"]["home_position"]`` → ``instance.home.position[:2]``；
   ``ctx["seg_size"]`` → ``instance.capacity``；``ctx["num_groups"]`` →
   ``instance.n_groups``（旧 ``ctx`` 不再需要，故构造函数里也没有该参数）；
6. **共享算子**：旧 ``search_algos`` / ``module3_*`` 里的邻域、交叉、选择与局部
   搜索统一改用 :mod:`msgrp.search.operators`，不再重复实现；
7. **候选缓存**：四个算法都沿用框架默认（``SearchAlgorithm.use_cache = True``，与
   ``random_restart`` / ``aco`` / ``vrdabc`` 等其它算法一致），以便在同一个
   ``max_evaluations`` 下横向比较时口径一致。缓存机制也不会导致空转：框架的
   :meth:`msgrp.search.base.Budget.tick_attempt` 对**每次**候选调用计数并设上限
   （``max(20000, 100 × max_evaluations)``），因此即使整个搜索空间都命中缓存
   （例如 ``n_parts = 2``）也不会出现 ``while True`` 空转。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..decomposition.clustering import BalancedKMeansClusterer
from .base import SEARCHERS, Objective, SearchAlgorithm
from .operators import (
    Permutation,
    local_search_permutation,
    order_crossover,
    random_swap,
    repair_permutation,
    reverse_move,
    roulette,
    shuffled,
    similar_tour_crossover,
    tournament,
)

__all__ = [
    "AbcSearch",
    "GaSearch",
    "DuttaSearch",
    "HgaSearch",
]


# --------------------------------------------------------------------------- #
# 分组辅助（旧实现里散落在各算法内部的 merged / random_groups）
# --------------------------------------------------------------------------- #
def _chunk(sequence: Sequence[int], size: int) -> List[List[int]]:
    """按 ``size`` 顺序切块，最后一块可以更短。

    与 :class:`~msgrp.decomposition.clustering.SequentialClusterer` 的切分一致，
    因此拼接后仍是 ``instance.part_ids`` 的**完整排列**。旧 ``search_dutta`` 的
    ``random_groups`` 只保留 ``len(q) // seg`` 块，``n_parts % seg != 0`` 时会丢掉
    尾部零件（拼接结果不再是合法排列），新框架要求候选必须是完整排列，故这里改为
    向上取整的切分。
    """
    size = max(1, int(size))
    return [list(sequence[start : start + size]) for start in range(0, len(sequence), size)]


def _merged(groups: Sequence[Sequence[int]]) -> Permutation:
    """把分组方案拼回全局排列（旧 ``merged``）。"""
    return tuple(int(pid) for group in groups for pid in group)


def _local_points(instance, part_ids: Sequence[int]) -> np.ndarray:
    """一组零件在平面上的位置，形状为 ``(len(part_ids), 2)``。

    直接取 :attr:`Instance.part_xy` 的行，对应旧实现里按 ``ctx["parts"]``
    逐个零件取 ``(x, y)``。
    """
    rows = [instance.part_index(int(pid)) for pid in part_ids]
    return np.asarray(instance.part_xy[rows], dtype=float)


def _depot(instance) -> np.ndarray:
    """轮次起点（home）的平面坐标。"""
    return np.asarray(instance.home.position[:2], dtype=float)


# --------------------------------------------------------------------------- #
# KMCMSS(Dutta) 的几何算子：等价替换旧 ``module3_dutta`` 的三个例程
# --------------------------------------------------------------------------- #
def _nearest_neighbour_route(depot: np.ndarray, points: np.ndarray) -> List[int]:
    """最近邻构造局部子路径，返回相对 ``points`` 的下标序列。

    等价于旧 ``module3_dutta.nearest_neighbor_local``：从离 depot 最近的点出发，
    每步取离当前点最近的点。距离一律由 ``numpy.linalg.norm`` 在
    ``instance.part_xy`` 上计算；旧实现用 ``math.hypot`` 逐点算。
    """
    n = len(points)
    if n == 0:
        return []
    remaining = list(range(n))
    to_depot = np.linalg.norm(points - depot, axis=1)
    current = min(remaining, key=lambda index: float(to_depot[index]))
    route = [current]
    remaining.remove(current)
    while remaining:
        distances = np.linalg.norm(points[remaining] - points[current], axis=1)
        current = remaining[int(np.argmin(distances))]
        route.append(current)
        remaining.remove(current)
    return route


def _closed_route_length(route: Sequence[int], points: np.ndarray, depot: np.ndarray) -> float:
    """``depot → 路径 → depot`` 的几何长度（旧 ``route_cost``）。"""
    if not route:
        return 0.0
    pts = points[list(route)]
    length = float(np.linalg.norm(pts[0] - depot))
    if len(route) > 1:
        length += float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    length += float(np.linalg.norm(pts[-1] - depot))
    return length


def _two_opt_route(route: Sequence[int], points: np.ndarray, depot: np.ndarray) -> List[int]:
    """闭回路 2-opt（首次改进），返回改进后的下标序列。

    等价于旧 ``module3_dutta.two_opt``：接受准则与旧实现相同
    （``candidate + 1e-9 < best``，即严格改进），候选由
    :func:`msgrp.search.operators.reverse_move` 生成，等价于旧实现的
    ``best[:i] + best[i:j+1][::-1] + best[j+1:]``。旧实现同时返回路径长度，
    这里不返回该值，因为旧 ``search_dutta`` 调用点只取路径本身。
    """
    best = [int(index) for index in route]
    n = len(best)
    if n < 3:
        return best
    if max(best) >= len(points):  # pragma: no cover - 调用方保证下标合法
        raise ValueError("route indices must index into points")
    best_cost = _closed_route_length(best, points, depot)
    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            for j in range(i + 1, n):
                candidate = reverse_move(best, i, j)
                cost = _closed_route_length(candidate, points, depot)
                if cost + 1e-9 < best_cost:
                    best = [int(index) for index in candidate]
                    best_cost = cost
                    improved = True
                    break
            if improved:
                break
    return best


def _two_opt_group(instance, group: Sequence[int], depot: np.ndarray) -> List[int]:
    """对单个分组（零件 id 列表）做 2-opt，返回重排后的零件 id 列表。

    对应旧 ``search_dutta.two_opt_group``：在**本地下标**上做 2-opt，再把下标映射
    回零件 id，因此 :func:`_two_opt_route` 收到的始终是 ``0..len(group)-1``。
    """
    local = _two_opt_route(
        list(range(len(group))), _local_points(instance, group), depot
    )
    return [int(group[index]) for index in local]


# --------------------------------------------------------------------------- #
# HGA 的三种插入构造：等价替换旧 ``module3_HGA`` 的 _*_insertion_tsp
# --------------------------------------------------------------------------- #
def _pairwise_distances(points: np.ndarray) -> np.ndarray:
    """点集两两距离矩阵。"""
    pts = np.asarray(points, dtype=float)
    return np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)


def _farthest_pair(distances: np.ndarray) -> Tuple[int, int]:
    """距离最远的一对点（下标），平局时取先遇到的一对（与旧实现一致）。"""
    n = len(distances)
    best_a, best_b, best_d = 0, 1, -1.0
    for i in range(n):
        for j in range(i + 1, n):
            value = float(distances[i][j])
            if value > best_d:
                best_d, best_a, best_b = value, i, j
    return best_a, best_b


def _nearest_insertion_tsp(points: np.ndarray, rng: np.random.Generator) -> List[int]:
    """最近插入法构造 TSP 序列，返回局部下标排列。

    移植自旧 ``module3_HGA._nearest_insertion_tsp``：从距离最远的一对点出发，
    每轮在所有"未访问点 × 插入位置"中取插入代价最小者插入。
    ``rng`` 参数与旧实现一样未被使用（保留是为了与旧签名对照）。
    """
    n = len(points)
    if n <= 2:
        return list(range(n))
    distances = _pairwise_distances(points)
    start_a, start_b = _farthest_pair(distances)

    tour = [start_a, start_b]
    unvisited = [index for index in range(n) if index not in (start_a, start_b)]
    while unvisited:
        best_node, best_pos, best_cost = -1, -1, float("inf")
        for node in unvisited:
            for pos in range(len(tour)):
                first, second = tour[pos], tour[(pos + 1) % len(tour)]
                cost = (
                    float(distances[node][first])
                    + float(distances[node][second])
                    - float(distances[first][second])
                )
                if cost < best_cost:
                    best_cost, best_node, best_pos = cost, node, pos
        tour.insert(best_pos + 1, best_node)
        unvisited.remove(best_node)
    return tour


def _farthest_insertion_tsp(points: np.ndarray, rng: np.random.Generator) -> List[int]:
    """最远插入法构造 TSP 序列，返回局部下标排列。

    移植自旧 ``module3_HGA._farthest_insertion_tsp``：每轮先取"离当前路径最远"
    的未访问点，再选使插入代价最小的位置插入。``rng`` 同上未被使用。
    """
    n = len(points)
    if n <= 2:
        return list(range(n))
    distances = _pairwise_distances(points)
    start_a, start_b = _farthest_pair(distances)

    tour = [start_a, start_b]
    unvisited = [index for index in range(n) if index not in (start_a, start_b)]
    while unvisited:
        best_node, best_far = -1, -1.0
        for node in unvisited:
            nearest = min(float(distances[node][member]) for member in tour)
            if nearest > best_far:
                best_far, best_node = nearest, node

        best_pos, best_cost = -1, float("inf")
        for pos in range(len(tour)):
            first, second = tour[pos], tour[(pos + 1) % len(tour)]
            cost = (
                float(distances[best_node][first])
                + float(distances[best_node][second])
                - float(distances[first][second])
            )
            if cost < best_cost:
                best_cost, best_pos = cost, pos
        tour.insert(best_pos + 1, best_node)
        unvisited.remove(best_node)
    return tour


def _cheapest_insertion_tsp(points: np.ndarray, rng: np.random.Generator) -> List[int]:
    """最便宜插入法构造 TSP 序列，返回局部下标排列。

    移植自旧 ``module3_HGA._cheapest_insertion_tsp``：从 ``[0, 1]`` 出发，每轮在
    所有"未访问点 × 插入位置"中取插入代价最小者。``rng`` 同上未被使用。
    """
    n = len(points)
    if n <= 2:
        return list(range(n))
    distances = _pairwise_distances(points)

    tour = [0, 1]
    unvisited = [index for index in range(2, n)]
    while unvisited:
        best_node, best_pos, best_cost = -1, -1, float("inf")
        for node in unvisited:
            for pos in range(len(tour)):
                first, second = tour[pos], tour[(pos + 1) % len(tour)]
                cost = (
                    float(distances[node][first])
                    + float(distances[node][second])
                    - float(distances[first][second])
                )
                if cost < best_cost:
                    best_cost, best_node, best_pos = cost, node, pos
        tour.insert(best_pos + 1, best_node)
        unvisited.remove(best_node)
    return tour


def _random_modify(sequence: Sequence[int], rng: np.random.Generator) -> List[int]:
    """HGA 初始种群的多样性扰动（旧 ``search_hga.random_modify``）。

    三种模式等概率区间划分，与旧实现一致：``< 0.34`` 区间反转（2-opt），
    ``< 0.67`` 取模重塑（``k`` 路交错后打乱块序），否则随机位置重排。
    """
    items = [int(item) for item in sequence]
    draw = float(rng.random())
    if draw < 0.34 and len(items) > 4:
        a, b = sorted(int(v) for v in rng.choice(len(items), size=2, replace=False))
        items[a : b + 1] = items[a : b + 1][::-1]
    elif draw < 0.67:
        k = int(rng.integers(2, min(6, len(items)) + 1))
        chunks = [items[index::k] for index in range(k)]
        rng.shuffle(chunks)
        items = [item for chunk in chunks for item in chunk]
    else:
        count = max(2, len(items) // 5)
        positions = [int(v) for v in rng.choice(len(items), size=count, replace=False)]
        values = [items[index] for index in positions]
        rng.shuffle(values)
        for index, value in zip(positions, values):
            items[index] = value
    return items


# --------------------------------------------------------------------------- #
# 标准人工蜂群（旧 search_abc）
# --------------------------------------------------------------------------- #
@SEARCHERS("abc", doc="标准人工蜂群：雇佣蜂 / 观察蜂（轮盘赌）/ 侦察蜂随机重置")
class AbcSearch(SearchAlgorithm):
    """标准人工蜂群（classic ABC）。

    移植自旧 ``search_algos.search_abc``，结构逐阶段对应：

    * **初始化**：第 1 个食物源为实例顺序 ``instance.part_ids``，其余
      ``psize - 1`` 个为随机重排（旧 ``_shuffled`` → ``operators.shuffled``）；
    * **雇佣蜂**：对每个食物源做一次 swap 邻域（旧 ``_swap`` →
      ``operators.random_swap``），严格改进则替换并清零 ``trials``，否则累加；
    * **观察蜂**：按 ``1/cost`` 轮盘赌（旧 ``_roulette`` →
      ``operators.roulette``）选食物源，重复雇佣蜂的邻域与接受准则；
    * **侦察蜂**：``trials`` 达到 ``limit`` 的食物源被完全随机重置；
    * **迭代**：旧 ``while not ev.b.over()`` → 由评估预算异常终止。

    与 VRDABC（论文的改进版）的区别正是旧实现刻意保留的对照点：无可行解档案、
    无 survival-age 跳跃、侦察蜂为完全随机重置、邻域只用 swap。

    相对旧实现的改动，除模块 docstring 的通用替换外，只有一处：初始化阶段的
    "预算耗尽即 ``break`` 并用 ``inf`` 补位"被删除 —— 在新框架里预算耗尽会直接
    抛出 ``BudgetExhausted`` 结束本次运行，而旧实现那次 ``break`` 之后外层循环
    条件立刻为假，补位分支永远不会被读取。

    参数
    ----------
    psize:
        食物源数量（旧 ``psize``，默认 10）。
    limit:
        侦察蜂阈值（旧 ``limit``，默认 20）。
    """

    name = "abc"

    def __init__(self, psize: int = 10, limit: int = 20) -> None:
        self.psize = max(1, int(psize))
        self.limit = max(1, int(limit))

    def _run(self, instance, objective: Objective, rng: np.random.Generator) -> None:
        if instance.n_parts < 2:
            return
        base = tuple(instance.part_ids)
        foods: List[Permutation] = [base]
        while len(foods) < self.psize:
            foods.append(shuffled(base, rng))

        costs: List[float] = [float(objective(food)) for food in foods]
        trials = [0] * len(foods)

        while True:
            # 雇佣蜂
            for index in range(len(foods)):
                candidate = random_swap(foods[index], rng)
                cost = float(objective(candidate))
                if cost < costs[index]:
                    foods[index], costs[index], trials[index] = candidate, cost, 0
                else:
                    trials[index] += 1

            # 观察蜂：轮盘赌按 1/cost 选食物源
            inverse = [
                1.0 / cost if cost > 0.0 and np.isfinite(cost) else 0.0 for cost in costs
            ]
            for _ in range(len(foods)):
                index = roulette(inverse, rng)
                candidate = random_swap(foods[index], rng)
                cost = float(objective(candidate))
                if cost < costs[index]:
                    foods[index], costs[index], trials[index] = candidate, cost, 0
                else:
                    trials[index] += 1

            # 侦察蜂：超限则完全随机重置
            for index in range(len(foods)):
                if trials[index] >= self.limit:
                    candidate = shuffled(base, rng)
                    foods[index] = candidate
                    costs[index] = float(objective(candidate))
                    trials[index] = 0

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "psize": self.psize, "limit": self.limit}


# --------------------------------------------------------------------------- #
# 标准遗传算法（旧 search_ga）
# --------------------------------------------------------------------------- #
@SEARCHERS("ga", doc="标准遗传算法：锦标赛选择 + OX 交叉 + swap 变异 + 精英保留")
class GaSearch(SearchAlgorithm):
    """标准遗传算法。

    移植自旧 ``search_algos.search_ga``，结构逐阶段对应：

    * **初始化**：第 1 个个体为实例顺序，其余为随机重排；
    * **选择**：3 元锦标赛（旧 ``_tournament`` → ``operators.tournament``）；
    * **交叉**：以 ``pc`` 概率做 OX（旧 ``_ox_crossover`` →
      ``operators.order_crossover``），否则直接复制父代 1；
    * **变异**：以 ``pm`` 概率做一次 swap；
    * **精英保留**：每代先把成本最小的 ``elite`` 个个体原样带入新种群；
    * **迭代**：旧 ``while not ev.b.over()`` → 由评估预算异常终止
      （初始化阶段的 ``inf`` 补位同样被删除，理由见 :class:`AbcSearch`）。

    ``rng`` 的消耗顺序与旧实现一致：先两次锦标赛，再判 ``pc``，再判 ``pm``，
    最后评估子代。

    参数
    ----------
    popsize:
        种群规模（旧 ``popsize``，默认 20）。
    pc:
        交叉概率（旧 ``pc``，默认 0.9）。
    pm:
        变异概率（旧 ``pm``，默认 0.2）。
    elite:
        精英个体数（旧 ``elite``，默认 2）。
    """

    name = "ga"

    def __init__(
        self,
        popsize: int = 20,
        pc: float = 0.9,
        pm: float = 0.2,
        elite: int = 2,
    ) -> None:
        self.popsize = max(1, int(popsize))
        self.pc = float(pc)
        self.pm = float(pm)
        self.elite = max(0, int(elite))

    def _run(self, instance, objective: Objective, rng: np.random.Generator) -> None:
        if instance.n_parts < 2:
            return
        base = tuple(instance.part_ids)
        pop: List[Permutation] = [base]
        while len(pop) < self.popsize:
            pop.append(shuffled(base, rng))

        costs: List[float] = [float(objective(individual)) for individual in pop]

        while True:
            order = sorted(range(len(pop)), key=lambda index: costs[index])
            new_pop: List[Permutation] = [pop[index] for index in order[: self.elite]]
            new_costs: List[float] = [costs[index] for index in order[: self.elite]]

            while len(new_pop) < self.popsize:
                first = tournament(pop, costs, rng)
                second = tournament(pop, costs, rng)
                if float(rng.random()) < self.pc:
                    child = order_crossover(pop[first], pop[second], rng)
                else:
                    child = pop[first]
                if float(rng.random()) < self.pm:
                    child = random_swap(child, rng)
                new_pop.append(child)
                new_costs.append(float(objective(child)))

            pop, costs = new_pop, new_costs

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "popsize": self.popsize,
            "pc": self.pc,
            "pm": self.pm,
            "elite": self.elite,
        }


# --------------------------------------------------------------------------- #
# KMCMSS：约束聚类 + 路由（旧 search_dutta）
# --------------------------------------------------------------------------- #
@SEARCHERS("dutta", doc="KMCMSS 风格：约束聚类构造 + 扰动规则池 + 2-opt + 停滞再生")
class DuttaSearch(SearchAlgorithm):
    """KMCMSS 风格：约束聚类构造 + 扰动规则池（成功计数）+ 2-opt + 停滞再生。

    移植自旧 ``search_algos.search_dutta``，结构逐阶段对应：

    * **初始种群**：``psize`` 个"约束聚类构造"解（旧 ``balanced_partition``），
      构造失败（簇大小不等于 ``seg_size``）时退回随机分组（旧 ``random_groups``）；
    * **扰动**：随机取两个分组，按 4 种位置映射规则中轮盘赌选出的那一种做
      "安全交换"，改进则给该规则的 ``rule_success`` 加一；
    * **局部搜索**：扰动无改进时对第一个分组做一次 2-opt 并重新评估；
    * **停滞再生**：某解连续 ``stagnation`` 次无改进则整解随机重生成；
    * **迭代**：旧 ``while not ev.b.over()`` → 由评估预算异常终止。

    几何算子的等价替换（旧实现直接调用 ``module3_dutta``，新框架里改为使用
    ``instance.part_xy`` 与 :mod:`msgrp.search.operators`）：

    * ``dutta.balanced_kmeans`` → :class:`~msgrp.decomposition.clustering.BalancedKMeansClusterer`
      （框架自带的**同一个** KMCMSS 风格约束 k-means：对 ``instance.part_xy`` 做
      带容量约束的 k-means 并修复容量）。差异：框架版用 k-means++ 初始化 + 容量
      修复，旧版用 ``random.Random`` 随机取中心 + "最不确定的点先分配"的贪心填充；
      这里沿用旧实现"每个簇必须恰好 ``seg_size`` 个零件，否则构造失败"的判定，
      并把种子从 ``rng.randrange(10**9)`` 换成 ``rng.integers(10**9)``（依旧由
      本次运行的 rng 驱动，故可复现）。若 ``n_groups * capacity < n_parts``
      （旧实现会得到不均衡簇而直接判失败），这里在调用前就判失败并退回随机分组，
      避免框架版在容量不可行时抛错。
    * ``dutta.nearest_neighbor_local`` → :func:`_nearest_neighbour_route`
      （同样是从离 home 最近的点出发的最近邻构造，距离用 ``numpy.linalg.norm``
      在 ``instance.part_xy`` 上计算）；
    * ``dutta.two_opt`` → :func:`_two_opt_group` / :func:`_two_opt_route`（在本地下标
      上做闭回路 2-opt 首次改进，再把下标映射回零件 id；候选由
      ``operators.reverse_move`` 生成，接受准则 ``candidate + 1e-9 < best`` 与旧
      实现一致）。

    与原文（KMCMSS 论文）的两点差异，旧实现的 docstring 已经声明，这里照旧保留：
    搜索变量是"全局零件排列"（按 ``capacity`` 切分为分组），而非给定分组内的
    路径；接受准则由注入的 ``objective`` 决定，而非自带几何成本。
    ``select_and_interchange`` 改成了"安全交换"（两个分组各自仍是合法排列），
    因为原文的做法在目标值不在分组内时会覆盖掉一个零件，从而产生非法排列。

    参数
    ----------
    psize:
        种群规模（旧 ``psize``，默认 8）。
    stagnation:
        停滞阈值（旧 ``stagnation``，默认 5）。
    """

    name = "dutta"

    def __init__(self, psize: int = 8, stagnation: int = 5) -> None:
        self.psize = max(1, int(psize))
        self.stagnation = int(stagnation)

    # ------------------------------------------------------------------ 构造
    def _balanced_groups(
        self, instance, rng: np.random.Generator
    ) -> Optional[List[List[int]]]:
        """约束聚类构造（旧 ``balanced_partition``）。

        返回 ``None`` 表示构造失败（容量不可行、簇数或簇大小不符），调用方应退回
        随机分组 —— 与旧实现 ``balanced_partition() or random_groups()`` 一致。
        """
        seg = max(1, int(instance.capacity))
        clusters_count = int(instance.n_groups)
        if clusters_count < 1 or clusters_count * seg < instance.n_parts:
            return None

        clusterer = BalancedKMeansClusterer(
            n_clusters=clusters_count, capacity=seg, seed=int(rng.integers(10 ** 9))
        )
        try:
            result = clusterer.partition(instance)
        except ValueError:
            # 容量修复未能收敛（框架版会抛错）；旧实现在这种情况下同样退化为
            # "构造失败 → 随机分组"。
            return None

        clusters = [list(segment) for segment in result.segments]
        if len(clusters) != clusters_count or any(len(c) != seg for c in clusters):
            return None

        depot = _depot(instance)
        groups: List[List[int]] = []
        for cluster in clusters:
            route = _nearest_neighbour_route(depot, _local_points(instance, cluster))
            groups.append([cluster[index] for index in route])
        return groups

    @staticmethod
    def _interchange(
        first: Sequence[int],
        second: Sequence[int],
        variant: int,
        rng: np.random.Generator,
    ) -> Tuple[List[int], List[int]]:
        """原文 4 种"选择与交换"规则的位置映射（安全交换版，旧 ``interchange``）。"""
        if not first or not second:
            return list(first), list(second)
        position_first = int(rng.integers(len(first)))
        size_second = len(second)
        if variant == 0:
            position_second = position_first % size_second
        elif variant == 1:
            position_second = (position_first * 2) % size_second
        elif variant == 2:
            position_second = int(rng.integers(size_second))
        else:
            position_second = (position_first + size_second // 4) % size_second
        new_first, new_second = list(first), list(second)
        new_first[position_first], new_second[position_second] = (
            new_second[position_second],
            new_first[position_first],
        )
        return new_first, new_second

    # -------------------------------------------------------------------- 运行
    def _run(self, instance, objective: Objective, rng: np.random.Generator) -> None:
        if instance.n_parts < 2:
            return
        pids = tuple(instance.part_ids)
        seg = max(1, int(instance.capacity))
        depot = _depot(instance)

        def random_groups() -> List[List[int]]:
            order = list(pids)
            rng.shuffle(order)
            return _chunk(order, seg)

        pop: List[List[List[int]]] = []
        partition = self._balanced_groups(instance, rng)
        pop.append(partition if partition is not None else random_groups())
        while len(pop) < self.psize:
            partition = self._balanced_groups(instance, rng)
            pop.append(partition if partition is not None else random_groups())

        costs: List[float] = [float(objective(_merged(groups))) for groups in pop]

        rule_success = [1, 1, 1, 1]
        fail = [0] * len(pop)

        while True:
            for index in range(len(pop)):
                current = [list(group) for group in pop[index]]
                first_index = 0
                candidate: Optional[List[List[int]]] = None
                rule = 0
                if len(current) >= 2:
                    first_index, second_index = (
                        int(v) for v in rng.choice(len(current), size=2, replace=False)
                    )
                    rule = roulette([float(weight) for weight in rule_success], rng)
                    new_first, new_second = self._interchange(
                        current[first_index], current[second_index], rule, rng
                    )
                    candidate = [list(group) for group in current]
                    candidate[first_index] = new_first
                    candidate[second_index] = new_second
                # else：退化情形 —— 实例只切得出一个分组（``capacity >= n_parts``）。
                # 旧 ``search_dutta`` 在此时会因 ``rng.sample(range(1), 2)`` 直接报错；
                # "选择与交换"规则本来就是在两个**不相交**分组之间换零件，只有一个
                # 分组时该规则无意义（对同一个分组换位置会产生重复零件，破坏排列），
                # 因此这里跳过扰动步，直接走规则池里的 2-opt 局部搜索分支。

                improved = False
                if candidate is not None:
                    cost = float(objective(_merged(candidate)))
                    if cost < costs[index] - 1e-9:
                        pop[index], costs[index], fail[index] = candidate, cost, 0
                        rule_success[rule] += 1
                        improved = True
                if not improved:
                    # 扰动无改进 → 2-opt 局部搜索（对扰动前的分组做）
                    local = [list(group) for group in current]
                    local[first_index] = _two_opt_group(
                        instance, local[first_index], depot
                    )
                    local_cost = float(objective(_merged(local)))
                    if local_cost < costs[index] - 1e-9:
                        pop[index], costs[index], fail[index] = local, local_cost, 0
                        improved = True
                if not improved:
                    fail[index] += 1
                # 停滞 → 丢弃该解并随机重生成
                if fail[index] > self.stagnation:
                    groups = random_groups()
                    pop[index] = groups
                    costs[index] = float(objective(_merged(groups)))
                    fail[index] = 0

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "psize": self.psize,
            "stagnation": self.stagnation,
        }


# --------------------------------------------------------------------------- #
# µ+λ 混合遗传（旧 search_hga）
# --------------------------------------------------------------------------- #
@SEARCHERS("hga", doc="µ+λ 混合遗传：插入法构造 + STX 交叉 + 局部搜索 + 多样性重启")
class HgaSearch(SearchAlgorithm):
    """µ+λ 混合遗传：插入法构造 + STX 交叉 + 局部搜索 + 多样性重启。

    移植自旧 ``search_algos.search_hga``，结构逐阶段对应：

    * **初始种群**：``mu`` 个个体，第 ``k`` 个先用第 ``k % 3`` 种插入法构造
      （最近插入 / 最远插入 / 最便宜插入，见 :func:`_nearest_insertion_tsp`
      等，均移植自 ``module3_HGA``），``k >= 3`` 的个体再做一次
      :func:`_random_modify` 多样性扰动；
    * **子代生成**：每次先用 ``tournament_k`` 元锦标赛选出两个父代，做 STX 交叉
      （``module3_HGA.similar_tour_crossover`` → ``operators.similar_tour_crossover``），
      用 ``operators.repair_permutation`` 修补成合法排列，再做 ``n_moves`` 次
      随机邻域局部搜索（旧 ``_perm_local_search`` →
      ``operators.local_search_permutation``，接受准则由注入的 ``objective`` 决定）；
    * **µ+λ 选择**：父代与子代合并后按成本取前 ``mu`` 个；
    * **多样性重启**：连续 ``it_div`` 代最优值无改进时，只保留前
      ``max(1, int(mu * n_best_ratio))`` 个个体，其余随机重生成；
    * **迭代**：旧 ``while not ev.b.over()`` → 由评估预算异常终止。

    几何构造调用 ``instance.part_xy``（行序与 ``instance.part_ids`` 一致），
    因此旧实现里 ``pts_all`` / ``idx_of`` / ``to_pid`` 的本地下标 ↔ 零件 id 映射
    在构造阶段仍然保留。

    与原文（论文的 min-max mTSP 版本）的差异，旧实现的 docstring 已经声明，这里
    照旧保留：原文是 min-max 解码（``split_dp`` 把一组的 TSP 序列分给各吸盘、
    最小化最长子路径），该职责在新框架里由"局部 DP + 匈牙利"承担，故此处只取其
    构造 / 交叉 / 局部搜索结构，分组由排列按 ``capacity`` 切分决定。

    **相对旧实现的一处算子改动**：旧 ``search_hga`` 把父代先切分成子路径列表
    （``routes_of``）再调用 ``module3_HGA.similar_tour_crossover``；新框架的规范
    对象是扁平排列，而移植到 ``operators`` 的 STX 只有 ``(p1, p2, rng)`` 三个
    参数（与 :func:`~msgrp.search.operators.order_crossover` 等保持一致），因此
    交叉发生在整条排列上 —— 即旧实现 ``m1 = m2 = 1`` 的退化情形。旧实现随后本来
    就把 STX 的子路径列表 flatten 后用 ``_repair_perm`` 修成排列，所以交叉之后的
    处理完全一致；分组仍由排列按 ``capacity`` 切分决定。

    参数
    ----------
    mu:
        种群规模（旧 ``mu``，默认 10）。
    lam:
        每代子代数（旧 ``lam``，默认 20）。
    it_div:
        多样性重启的停滞代数（旧 ``it_div``，默认 50）。
    n_best_ratio:
        重启时保留的精英比例（旧 ``n_best_ratio``，默认 0.2）。
    tournament_k:
        锦标赛规模（旧 ``tournament_k``，默认 2）。
    n_moves:
        子代局部搜索的邻域尝试次数（旧 ``n_moves``，默认 6）。
    """

    name = "hga"

    def __init__(
        self,
        mu: int = 10,
        lam: int = 20,
        it_div: int = 50,
        n_best_ratio: float = 0.2,
        tournament_k: int = 2,
        n_moves: int = 6,
    ) -> None:
        self.mu = max(1, int(mu))
        self.lam = max(1, int(lam))
        self.it_div = int(it_div)
        self.n_best_ratio = float(n_best_ratio)
        self.tournament_k = max(1, int(tournament_k))
        self.n_moves = max(0, int(n_moves))

    def _run(self, instance, objective: Objective, rng: np.random.Generator) -> None:
        if instance.n_parts < 2:
            return
        pids = tuple(instance.part_ids)
        points = np.asarray(instance.part_xy, dtype=float)

        def to_pid(local: Sequence[int]) -> Permutation:
            return tuple(pids[int(index)] for index in local)

        def init_local(kind: int) -> List[int]:
            if kind == 0:
                return _nearest_insertion_tsp(points, rng)
            if kind == 1:
                return _farthest_insertion_tsp(points, rng)
            return _cheapest_insertion_tsp(points, rng)

        # ---- 初始种群 ----
        pop: List[Permutation] = []
        for index in range(self.mu):
            sequence = init_local(index % 3)
            if index >= 3:
                sequence = _random_modify(sequence, rng)
            pop.append(to_pid(sequence))

        costs: List[float] = [float(objective(individual)) for individual in pop]

        best_seen = min(costs)
        no_improve = 0

        while True:
            # ---- 生成 λ 个子代：STX 交叉 + 局部搜索 ----
            children: List[Permutation] = []
            child_costs: List[float] = []
            for _ in range(self.lam):
                first = tournament(pop, costs, rng, self.tournament_k)
                second = tournament(pop, costs, rng, self.tournament_k)
                child = similar_tour_crossover(pop[first], pop[second], rng)
                child = repair_permutation(child, pids)
                child, cost = local_search_permutation(
                    child, objective, rng, self.n_moves
                )
                children.append(child)
                child_costs.append(float(cost))

            if not children:  # pragma: no cover - lam >= 1 时不会发生
                return

            # ---- µ+λ 选择 ----
            pool = pop + children
            pool_costs = costs + child_costs
            order = sorted(range(len(pool)), key=lambda index: pool_costs[index])
            current_best = pool_costs[order[0]]
            if current_best < best_seen - 1e-9:
                best_seen = current_best
                no_improve = 0
            else:
                no_improve += 1

            keep = order[: self.mu]
            pop = [pool[index] for index in keep]
            costs = [pool_costs[index] for index in keep]

            # ---- 多样性重启 ----
            if no_improve > self.it_div:
                n_best = max(1, int(self.mu * self.n_best_ratio))
                pop = pop[:n_best]
                costs = costs[:n_best]
                while len(pop) < self.mu:
                    order_ids = list(pids)
                    rng.shuffle(order_ids)
                    individual = tuple(order_ids)
                    pop.append(individual)
                    costs.append(float(objective(individual)))
                no_improve = 0

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "mu": self.mu,
            "lam": self.lam,
            "it_div": self.it_div,
            "n_best_ratio": self.n_best_ratio,
            "tournament_k": self.tournament_k,
            "n_moves": self.n_moves,
        }
