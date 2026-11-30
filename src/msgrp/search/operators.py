"""外层搜索共用的排列算子。

这一层是旧管线 ``search_algos.py`` 与 ``module3_*`` 里散落的邻域 / 交叉 / 选择
算子的统一移植版本，供 VRDABC、ABC、GA、KMCMSS(Dutta)、HGA、ACO 等共用。

与旧实现的三点差异（移植约定）
------------------------------
1. **序列类型**：统一用不可变 ``tuple[int, ...]``，而不是旧实现的 ``list``；
2. **随机数**：统一接受 ``numpy.random.Generator``（旧实现用 ``random.Random``），
   因此逐位复现旧结果不可能，算法结构与参数保持一致；
3. **预算**：旧实现在循环里轮询 ``budget.over()``；新框架由
   :meth:`msgrp.search.base.Objective` 在预算耗尽时抛 ``BudgetExhausted``，
   算子不做预算判断，异常直接冒泡到 :meth:`SearchAlgorithm.solve`。

所有算子都是纯函数：输入序列不被修改，返回新序列。
"""

from __future__ import annotations

from typing import Callable, Iterable, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "Permutation",
    "repair_permutation",
    "is_permutation",
    "swap_move",
    "insertion_move",
    "reverse_move",
    "or_opt_move",
    "random_swap",
    "random_insertion",
    "random_reverse",
    "random_or_opt",
    "random_neighbour",
    "shuffled",
    "order_crossover",
    "similar_tour_crossover",
    "tournament",
    "roulette",
    "local_search_permutation",
]

#: 一个零件排列。
Permutation = Tuple[int, ...]
ObjectiveFn = Callable[[Sequence[int]], float]


# --------------------------------------------------------------------------- #
# 校验与修补
# --------------------------------------------------------------------------- #
def is_permutation(sequence: Sequence[int], universe: Iterable[int]) -> bool:
    """``sequence`` 是否是 ``universe`` 的一个排列（无重复、无缺失）。"""
    return sorted(sequence) == sorted(universe)


def repair_permutation(sequence: Sequence[int], universe: Iterable[int]) -> Permutation:
    """把任意整数序列修成 ``universe`` 的一个排列：先按序去重，再补齐缺失项。

    移植自旧 ``search_algos._repair_perm``；GA/HGA 的交叉算子可能产生重复或缺失，
    用它保证候选解始终可行。
    """
    allowed = set(universe)
    seen: set = set()
    out: List[int] = []
    for item in sequence:
        if item in allowed and item not in seen:
            seen.add(item)
            out.append(item)
    for item in universe:
        if item not in seen:
            out.append(item)
    return tuple(out)


# --------------------------------------------------------------------------- #
# 确定性邻域算子
# --------------------------------------------------------------------------- #
def swap_move(sequence: Sequence[int], i: int, j: int) -> Permutation:
    """交换位置 ``i`` 与 ``j`` 上的元素（1-swap）。"""
    items = list(sequence)
    items[i], items[j] = items[j], items[i]
    return tuple(items)


def insertion_move(sequence: Sequence[int], source: int, target: int) -> Permutation:
    """把 ``source`` 处的元素取出并插入到 ``target`` 位置（1-shift / 插入算子）。

    注意 ``target`` 按"取出后"的序列下标解释；``target == source`` 或
    ``target == source + 1`` 都会得到原序列。
    """
    items = list(sequence)
    value = items.pop(source)
    items.insert(target, value)
    return tuple(items)


def reverse_move(sequence: Sequence[int], i: int, j: int) -> Permutation:
    """反转区间 ``[i, j]``（2-opt）。"""
    return tuple(sequence[:i]) + tuple(sequence[i : j + 1])[::-1] + tuple(sequence[j + 1 :])


def or_opt_move(
    sequence: Sequence[int], start: int, length: int, target: int
) -> Permutation:
    """把长度 ``length``、起点 ``start`` 的连续块搬到 ``target`` 位置（or-opt）。"""
    items = list(sequence)
    block = items[start : start + length]
    rest = items[:start] + items[start + length :]
    return tuple(rest[:target] + block + rest[target:])


# --------------------------------------------------------------------------- #
# 随机邻域算子（与旧实现同分布）
# --------------------------------------------------------------------------- #
def random_swap(sequence: Sequence[int], rng: np.random.Generator) -> Permutation:
    """随机交换两个不同位置（旧 ``_swap``）。"""
    n = len(sequence)
    if n < 2:
        return tuple(sequence)
    i = int(rng.integers(n))
    j = int(rng.integers(n))
    while j == i:
        j = int(rng.integers(n))
    return swap_move(sequence, i, j)


def random_insertion(sequence: Sequence[int], rng: np.random.Generator) -> Permutation:
    """随机插入（1-shift）：取一个元素插到另一个位置。"""
    n = len(sequence)
    if n < 2:
        return tuple(sequence)
    i, j = (int(v) for v in rng.choice(n, size=2, replace=False))
    return insertion_move(sequence, i, j)


def random_reverse(sequence: Sequence[int], rng: np.random.Generator) -> Permutation:
    """随机 2-opt：反转一个随机区间。"""
    n = len(sequence)
    if n < 2:
        return tuple(sequence)
    i, j = sorted(int(v) for v in rng.choice(n, size=2, replace=False))
    return reverse_move(sequence, i, j)


def random_or_opt(
    sequence: Sequence[int], rng: np.random.Generator, max_block: int = 3
) -> Permutation:
    """随机 or-opt：搬动一个长度 1..``max_block`` 的连续块。"""
    n = len(sequence)
    if n < 2:
        return tuple(sequence)
    length = int(rng.integers(1, min(max_block, n) + 1))
    start = int(rng.integers(0, n - length + 1))
    rest_len = n - length
    target = int(rng.integers(0, rest_len + 1))
    return or_opt_move(sequence, start, length, target)


def random_neighbour(sequence: Sequence[int], rng: np.random.Generator) -> Permutation:
    """在 2-opt / or-opt / 1-shift / 1-swap 四类算子中等概率取一个。

    与旧 ``search_algos._perm_local_search`` 的邻域构成一致
    （``kind = rng.randrange(4)``）。
    """
    kind = int(rng.integers(4))
    if kind == 0:
        return random_reverse(sequence, rng)
    if kind == 1:
        return random_or_opt(sequence, rng, max_block=3)
    if kind == 2:
        return random_insertion(sequence, rng)
    return random_swap(sequence, rng)


def shuffled(sequence: Sequence[int], rng: np.random.Generator) -> Permutation:
    """随机重排（旧 ``_shuffled``）。"""
    indices = rng.permutation(len(sequence))
    items = list(sequence)
    return tuple(items[int(index)] for index in indices)


# --------------------------------------------------------------------------- #
# 交叉算子
# --------------------------------------------------------------------------- #
def order_crossover(
    p1: Sequence[int], p2: Sequence[int], rng: np.random.Generator
) -> Permutation:
    """顺序交叉 OX：保留 ``p1`` 的一段连续基因，其余按 ``p2`` 的相对顺序补齐。

    移植自旧 ``search_algos._ox_crossover``。
    """
    n = len(p1)
    if n < 2:
        return tuple(p1)
    a, b = sorted(int(v) for v in rng.choice(n, size=2, replace=False))
    child: List[Optional[int]] = [None] * n
    child[a : b + 1] = list(p1[a : b + 1])
    taken = set(p1[a : b + 1])
    fill = [item for item in p2 if item not in taken]
    idx = 0
    for position in list(range(b + 1, n)) + list(range(0, a)):
        child[position] = fill[idx]
        idx += 1
    return tuple(int(value) for value in child)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# 选择算子
# --------------------------------------------------------------------------- #
def tournament(
    population: Sequence[Sequence[int]],
    costs: Sequence[float],
    rng: np.random.Generator,
    k: int = 3,
) -> int:
    """k 元锦标赛：返回胜者（成本最小者）在种群中的下标（旧 ``_tournament``）。"""
    indices = [int(rng.integers(len(population))) for _ in range(max(1, k))]
    return min(indices, key=lambda index: costs[index])


def roulette(weights: Sequence[float], rng: np.random.Generator) -> int:
    """轮盘赌选择：权重全为 0 时退化为均匀随机（旧 ``_roulette``）。"""
    total = float(sum(weights))
    if total <= 0.0:
        return int(rng.integers(len(weights)))
    threshold = float(rng.random()) * total
    accumulator = 0.0
    for index, weight in enumerate(weights):
        accumulator += float(weight)
        if accumulator >= threshold:
            return index
    return len(weights) - 1


# --------------------------------------------------------------------------- #
# 评估器驱动的局部搜索
# --------------------------------------------------------------------------- #
def local_search_permutation(
    sequence: Sequence[int],
    objective: ObjectiveFn,
    rng: np.random.Generator,
    n_moves: int = 6,
) -> Tuple[Permutation, float]:
    """随机邻域局部搜索：一次尝试 ``n_moves`` 个随机邻域，只接受改进解。

    移植自旧 ``search_algos._perm_local_search``：邻域构成为
    2-opt / or-opt(块长 1..3) / 1-shift / 1-swap，接受准则完全由注入的
    ``objective`` 决定（这保证消融全过程优化目标统一）。

    返回 ``(最优序列, 最优成本)``；预算耗尽时由 ``objective`` 抛出
    ``BudgetExhausted``，本函数不拦截。
    """
    current = tuple(sequence)
    current_cost = float(objective(current))
    for _ in range(max(0, n_moves)):
        candidate = random_neighbour(current, rng)
        cost = float(objective(candidate))
        if cost < current_cost - 1e-9:
            current, current_cost = candidate, cost
    return current, current_cost


# --------------------------------------------------------------------------- #
# 相似路径交叉（STX，HGA 专用）
# --------------------------------------------------------------------------- #
def similar_tour_crossover(
    p1: Sequence[int], p2: Sequence[int], rng: np.random.Generator
) -> Permutation:
    """相似路径交叉 STX：在"最相似"的两条子路径之间做两点交叉，再补全缺失基因。

    移植自旧 ``module3_HGA.similar_tour_crossover``（论文 Section 3.3）。旧实现
    的输入是两条父代的*子路径列表* ``parent1_routes`` / ``parent2_routes`` 加城市
    总数 ``n_total``；本模块的规范对象是**扁平排列**，因此这里把它当作"每条父代
    只有一条子路径"（即旧实现 ``m1 = m2 = 1`` 的退化情形）调用完全相同的流程：

    1. 从 ``p1`` 的子路径中随机取一条（此处即整条 ``p1``）；
    2. 在 ``p2`` 的子路径中找与之共享基因最多的那一条（此处即整条 ``p2``）；
    3. 两点交叉：在两者较短长度内随机取区间 ``[a, b]``，子路径 = 较短者的
       ``[a:b+1]`` + 较长者中不属于该区间的基因（保持原有相对顺序）；
    4. 重复直到子路径数达到 ``max(m1, m2)``（此处为一次）；
    5. 修复：保持顺序去重，缺失基因随机插入到最短的子路径中。

    第 1-2 步的"相似子路径配对"在扁平表示下必然退化，这是本算子只有三个参数
    （与 :func:`order_crossover` 等保持一致的风格）的直接结果；配对信息在旧实现里
    来自"按 ``seg_size`` 切分后的子路径"，而新框架把分组留给目标函数按容量切分，
    故不需要在此处出现。

    返回值是 ``p1`` 的一个排列；第 5 步的补全在正常输入下不会触发，调用方仍可用
    :func:`repair_permutation` 再校验一次。
    """
    if not p1 or not p2:
        return tuple(p1)

    parent1_routes: List[Permutation] = [tuple(p1)]
    parent2_routes: List[Permutation] = [tuple(p2)]
    m = max(len(parent1_routes), len(parent2_routes))

    available_r1 = [i for i, route in enumerate(parent1_routes) if route]
    available_r2 = [i for i, route in enumerate(parent2_routes) if route]
    if not available_r1 or not available_r2:
        return tuple(p1)

    child_routes: List[List[int]] = []
    while available_r1 and available_r2 and len(child_routes) < m:
        r1_idx = available_r1[int(rng.integers(len(available_r1)))]
        tour1 = parent1_routes[r1_idx]

        best_r2_idx = -1
        best_overlap = -1
        for r2_idx in available_r2:
            tour2 = parent2_routes[r2_idx]
            overlap = len(set(tour1) & set(tour2))
            if overlap > best_overlap:
                best_overlap, best_r2_idx = overlap, r2_idx
        if best_r2_idx == -1:
            break

        tour2 = parent2_routes[best_r2_idx]
        len1, len2 = len(tour1), len(tour2)
        min_len = min(len1, len2)
        if min_len <= 1:
            child_routes.append(list(tour1) if len1 <= len2 else list(tour2))
        else:
            a, b = sorted(int(v) for v in rng.choice(min_len, size=2, replace=False))
            if len1 <= len2:
                inner = list(tour1[a : b + 1])
                outer = [item for item in tour2 if item not in inner]
            else:
                inner = list(tour2[a : b + 1])
                outer = [item for item in tour1 if item not in inner]
            child_routes.append(inner + outer)

        available_r1.remove(r1_idx)
        available_r2.remove(best_r2_idx)

    if not child_routes:
        return tuple(p1)

    # 修复：去重，补全缺失基因
    seen: set = set()
    for route in child_routes:
        for item in route:
            seen.add(item)

    universe = {int(item) for item in p1} | {int(item) for item in p2}
    missing = list(universe - seen)
    rng.shuffle(missing)
    for item in missing:
        best_ri = 0
        best_len = float("inf")
        for ri, route in enumerate(child_routes):
            if len(route) < best_len:
                best_len, best_ri = len(route), ri
        position = int(rng.integers(0, len(child_routes[best_ri]) + 1))
        child_routes[best_ri].insert(position, item)

    flat = [item for route in child_routes if route for item in route]
    return tuple(int(item) for item in flat)
