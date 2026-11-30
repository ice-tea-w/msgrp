"""接缝感知的块级搜索（"边界缝合"）：``SEARCHERS["boundary_stitched"]``。

算法结构
--------
问题背景是 ``no_home`` 口径（一次性抓取、无复位点）。此时真实目标与分解目标的差额
**恰好是片段之间的衔接项**，而阶段 3 的精确分配器按构造完全不管衔接项——于是它成为
搜索唯一还没利用的空间。

四个阶段：

1. **建表**（不花评估预算）
   由聚类器给出基准划分（单一来源 ``objective.evaluator.clusterer``），再构建
   :class:`~msgrp.decomposition.boundary.BlockStructure`。
2. **块内构造**（不花预算）
   最近邻 + or-opt(1)，用零件对矩阵作代理。
3. **块顺序**（花预算）
   块数 ``K <= 6`` 时枚举全部等价块顺序（固定首块 + ``no_home`` 下打破整体反向），
   每个顺序用精确目标函数打分；否则退化为按片段重心的最近邻顺序。
4. **接缝精化**（花预算，主体）
   三轮递进（可用参数逐项关闭，以便做消融）：

   * ``realized_refresh``——**用实现位姿重建矩阵**。每轮从当前最优解读出每个零件
     实际被分配到的吸盘，于是 ``pair[p, q]`` 变成两个真实 TCP 位姿之间的距离，
     不再有"任选吸盘"的松弛。这是本算法质量的关键：松弛矩阵会把埋在簇内部的零件
     判成"贴着邻居"（实测端点到自己簇最近零件只有 2.8，而平均 205）。
   * ``exhaustive_endpoints``——端点候选**穷举**：把片段首/尾的锚点位置与块内其余
     每个零件逐一交换并精确评估，而不是先用（可能同样偏乐观的）代理筛掉。
   * ``joint_pairs``——**接缝级联合枚举**：对每个接缝按真实代价取前 k 个
     ``(左块端点, 右块端点)`` 组合，一次性把两侧端点都换掉再精确评估。
     单侧逐次爬山做不到这一点（两个端点常常必须一起动才有净收益）。

``legacy_window`` 保留旧的"首尾窗口邻域动作"（锚点交换 + 窗口反序 + 与内部互换），
仅用于复现改造前的行为做对照。

记账
----
所有候选都经由 :class:`msgrp.search.base.Objective`，因此评估次数、缓存命中、预算与
尝试次数闸门与其他算法完全一致，横向数值可直接比较。
"""

from __future__ import annotations

import itertools
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.types import CostRegime
from ..decomposition.boundary import (
    BlockStructure,
    build_block_structure,
    decode,
    select_endpoints,
)
from .base import SEARCHERS, Objective, SearchAlgorithm

__all__ = ["BoundaryStitchedSearch"]

#: 一个邻域动作：``("swap", i, j)`` 或 ``("reverse", low, high)``。
Move = Tuple[Any, ...]


# --------------------------------------------------------------------------- #
# 代理构造（不花评估预算）
# --------------------------------------------------------------------------- #
def _nn_order(structure: BlockStructure, block: int) -> List[int]:
    """片段内最近邻构造（用零件对矩阵，不用零件中心距离）。"""
    parts = [int(pid) for pid in structure.blocks[block]]
    if len(parts) <= 1:
        return parts
    rows = np.asarray([structure.row_of(pid) for pid in parts], dtype=int)
    internal = structure.pair_cost[np.ix_(rows, rows)].copy()
    np.fill_diagonal(internal, np.inf)
    first = int(np.argmin(internal.min(axis=1)))
    order = [first]
    remaining = [i for i in range(len(parts)) if i != first]
    while remaining:
        last_row = rows[order[-1]]
        best = min(remaining, key=lambda i: float(structure.pair_cost[last_row, rows[i]]))
        order.append(int(best))
        remaining.remove(int(best))
    return [parts[i] for i in order]


def _path_cost(structure: BlockStructure, sequence: Sequence[int]) -> float:
    """片段内的代理路径代价。"""
    return float(
        sum(structure.steps_between(a, b) for a, b in zip(sequence[:-1], sequence[1:]))
    )


def _or_opt(structure: BlockStructure, order: Sequence[int], passes: int) -> List[int]:
    """片段内 or-opt(1)（代理目标），不花评估预算。"""
    sequence = [int(pid) for pid in order]
    if len(sequence) < 3 or passes < 1:
        return sequence
    for _ in range(int(passes)):
        improved = False
        best_cost = _path_cost(structure, sequence)
        for i in range(len(sequence)):
            for j in range(len(sequence)):
                if i == j:
                    continue
                candidate = list(sequence)
                candidate.insert(j, candidate.pop(i))
                cost = _path_cost(structure, candidate)
                if cost < best_cost - 1e-12:
                    sequence, best_cost, improved = candidate, cost, True
                    break
            if improved:
                break
        if not improved:
            break
    return sequence


def _concatenate(block_order: Sequence[int], inner: Dict[int, Sequence[int]]) -> Tuple[int, ...]:
    """把各片段顺序按块序拼成扁平排列。"""
    flat: List[int] = []
    for block in block_order:
        flat.extend(int(pid) for pid in inner[int(block)])
    return tuple(flat)


def _moved_to(sequence: Sequence[int], part_id: int, position: str) -> List[int]:
    """把 ``part_id`` 移到片段的头部（``"head"``）或尾部（``"tail"``）。"""
    items = [int(pid) for pid in sequence]
    items.remove(int(part_id))
    if position == "head":
        items.insert(0, int(part_id))
    else:
        items.append(int(part_id))
    return items


@SEARCHERS("boundary_stitched")
class BoundaryStitchedSearch(SearchAlgorithm):
    """块内构造 + 块序枚举 + 接缝精化（接缝感知）。

    参数
    ----------
    u:
        每个接缝两端一共钉扎的零件数；实际每侧 ``u/2`` 个。``u = 0`` 关闭钉扎，
        退化为"块内构造 + 块序枚举"的基准臂。
    gamma:
        ``score = A[p, 邻居] + gamma * attach[p]`` 里"内部代价"的权重。
    max_sweeps:
        接缝精化的最大轮数（一轮无改进即提前结束）。``0`` 表示只做初始构造 + 钉扎。
    pi_mode:
        ``"auto"``（默认）、``"enumerate"``、``"greedy"``、``"fixed"``。
    intra_passes:
        块内 or-opt(1) 的轮数（代理目标，不花预算）。
    realized_refresh:
        每轮用当前最优解的**真实 (part, cup) 位姿**重建零件对矩阵（默认开）。
        关掉它就用"任选组内吸盘"的松弛，端点选择会明显变差。
    exhaustive_endpoints:
        端点候选穷举（默认开）。关掉则退回窗口内（前 ``u/2`` 个位置）。
    joint_pairs:
        接缝级联合枚举的候选个数（默认 3，``0`` 关闭）。
    max_swaps_per_side:
        每侧每轮最多试多少个锚点候选（``0`` = 全部）。用于在极小预算下控制开销。
    legacy_window:
        使用改造前的"首尾窗口邻域动作"（仅供 A/B 对照，默认关）。
    endpoint_criterion:
        端点"边缘性"的判据：``"centroid"``（默认，到邻居片段**簇心**的距离）
        或 ``"min_affinity"``（到邻居**最近零件**的距离）。
    endpoint_policy:
        **端点是在算成本之前就定死的，还是允许成本搜索改写它。**

        * ``"frozen"``（默认）——端点由几何判据决定后**锁死**：成本搜索只重排片段
          内部的零件，不得把别的零件挪到段首/段尾。于是"边缘零件"永远是
          ``(块序, 几何, 吸盘位姿)`` 的纯函数，与成本搜索无关。
        * ``"free"``——端点可被成本搜索改写（早期的行为）。因为块内代价占总目标
          94% 以上，实测 16 个端点位置里 12 个会被改掉，几何判据形同虚设。

    前提
    ----
    聚类器必须**使用传入的排列**（``Clusterer.uses_permutation``）。若配了
    ``balanced_kmeans`` 之类忽略排列的聚类器，本算法会直接报错。
    """

    name = "boundary_stitched"

    def __init__(
        self,
        u: int = 4,
        gamma: float = 0.1,
        max_sweeps: int = 3,
        pi_mode: str = "auto",
        intra_passes: int = 2,
        realized_refresh: bool = True,
        exhaustive_endpoints: bool = True,
        joint_pairs: int = 3,
        max_swaps_per_side: int = 0,
        legacy_window: bool = False,
        exact_internal: int = 6,
        endpoint_criterion: str = "centroid",
        endpoint_policy: str = "frozen",
        centroid_space: str = "tcp",
    ) -> None:
        if int(u) < 0 or int(u) % 2:
            raise ValueError("u must be a non-negative even number")
        if pi_mode not in ("auto", "enumerate", "greedy", "fixed"):
            raise ValueError("pi_mode must be auto / enumerate / greedy / fixed")
        if endpoint_criterion not in ("centroid", "min_affinity"):
            raise ValueError(
                "endpoint_criterion must be 'centroid' or 'min_affinity'"
            )
        if endpoint_policy not in ("frozen", "free"):
            raise ValueError("endpoint_policy must be 'frozen' or 'free'")
        if centroid_space not in ("tcp", "part"):
            raise ValueError("centroid_space must be 'tcp' or 'part'")
        self.u = int(u)
        self.gamma = float(gamma)
        self.max_sweeps = max(0, int(max_sweeps))
        self.pi_mode = pi_mode
        self.intra_passes = max(0, int(intra_passes))
        self.realized_refresh = bool(realized_refresh)
        self.exhaustive_endpoints = bool(exhaustive_endpoints)
        self.joint_pairs = max(0, int(joint_pairs))
        self.max_swaps_per_side = max(0, int(max_swaps_per_side))
        self.legacy_window = bool(legacy_window)
        self.exact_internal = max(0, int(exact_internal))
        self.endpoint_criterion = endpoint_criterion
        self.endpoint_policy = endpoint_policy
        self.centroid_space = centroid_space

    # ------------------------------------------------------------------ 主体
    def _run(self, instance, objective: Objective, rng: np.random.Generator) -> None:
        evaluator = objective.evaluator
        clusterer = evaluator.clusterer
        if not getattr(clusterer, "uses_permutation", True):
            raise ValueError(
                "boundary_stitched needs a clusterer that uses the permutation; "
                f"'{getattr(clusterer, 'name', type(clusterer).__name__)}' ignores it, "
                "which would make the objective constant. Use 'sequential' or "
                "'cluster_blocks'."
            )

        base = clusterer.partition(instance)
        blocks = tuple(tuple(int(pid) for pid in segment) for segment in base.segments)
        if len(blocks) < 2 or instance.n_parts < 2:
            objective(tuple(int(pid) for pid in instance.part_ids))
            return

        tables = evaluator.tables
        cost_model = evaluator.cost_model
        structure = build_block_structure(
            instance, cost_model, blocks, tables=tables,
            centroid_space=self.centroid_space,
        )
        inner = {index: self._initial_order(structure, index) for index in range(len(blocks))}
        u2 = self.u // 2

        permutable = bool(getattr(clusterer, "permutation_orders_blocks", False)) or (
            len(set(structure.sizes)) <= 1
        )
        block_order = self._block_order(
            structure, objective, inner, u2, evaluator.regime, permutable
        )

        endpoints = select_endpoints(structure, block_order, u2, gamma=self.gamma, criterion=self.endpoint_criterion)
        sequence = decode(structure, block_order, inner, endpoints)
        best = objective(sequence)
        inner = {
            block: [pid for pid in sequence if structure.labels[pid] == block]
            for block in block_order
        }
        if u2 < 1 or self.max_sweeps < 1:
            return

        def rebuild() -> Optional[BlockStructure]:
            """用当前最优解的真实 (part, cup) 重建零件对矩阵。"""
            solution = objective.best_solution
            if solution is None or not solution.feasible:
                return None
            part_cups: Dict[int, int] = {}
            for round_solution in solution.rounds:
                for part_id, cup_id in zip(round_solution.part_ids, round_solution.cup_ids):
                    part_cups[int(part_id)] = int(cup_id)
            if len(part_cups) != instance.n_parts:
                return None
            try:
                return build_block_structure(
                    instance,
                    cost_model,
                    blocks,
                    tables=tables,
                    part_cups=part_cups,
                    centroid_space=self.centroid_space,
                )
            except (ValueError, IndexError):
                return None

        for _sweep in range(self.max_sweeps):
            # ---- 阶段 1：用实现位姿重建矩阵，并据此重选端点 ----
            if self.realized_refresh:
                refreshed = rebuild()
                if refreshed is not None:
                    candidate = decode(
                        refreshed,
                        block_order,
                        inner,
                        select_endpoints(
                            refreshed,
                            block_order,
                            u2,
                            gamma=self.gamma,
                            criterion=self.endpoint_criterion,
                        ),
                    )
                    regrouped = {
                        block: [pid for pid in candidate if refreshed.labels[pid] == block]
                        for block in block_order
                    }
                    cost = objective(_concatenate(block_order, regrouped))
                    if cost < best - 1e-12:
                        best = cost
                        inner = regrouped
                        structure = refreshed
                    # 注意：**不接受时不替换结构**。否则"矩阵"会变成新的一份，而端点
                    # 顺序还是旧的——两者不一致，端点立刻不再是该矩阵下的最靠边零件
                    # （这正是"冻结了还是看起来不靠边"的一个来源）。

            improved = False
            # ---- 阶段 2/3 ----
            # 先修块内（占总目标 95% 以上），再动接缝：反过来会让贪心爬山为了几单位
            # 接缝收益接受一个块内更差的盆地。
            locked = u2 if self.endpoint_policy == "frozen" else 0
            if self.exact_internal and not self.legacy_window:
                for block in block_order:
                    changed, inner, best = self._improve_internal(
                        objective, structure, inner, block_order, best, block, locked=locked
                    )
                    improved = improved or changed
            if self.endpoint_policy == "frozen":
                # 端点由几何决定并锁死：成本搜索不得改写它，只优化块内顺序。
                if not improved:
                    break
                continue
            # 旧路径：按块顺序、每块 head 再 tail（与改造前的遍历顺序一致，便于对照）
            # 新路径：按"当前最贵的接缝"优先，先两侧逐次改进，再做接缝级联合枚举
            if self.legacy_window:
                targets = []
                for position, block in enumerate(block_order):
                    if position > 0:
                        targets.append((block, "head", block_order[position - 1]))
                    if position + 1 < len(block_order):
                        targets.append((block, "tail", block_order[position + 1]))
                for block, side, neighbour in targets:
                    changed, inner, best = self._improve_side(
                        objective, structure, inner, block_order, best, block, side, neighbour
                    )
                    improved = improved or changed
            else:
                for left, right in self._seams_by_cost(structure, block_order):
                    for block, side, neighbour in (
                        (left, "tail", right),
                        (right, "head", left),
                    ):
                        changed, inner, best = self._improve_side(
                            objective, structure, inner, block_order, best, block, side, neighbour
                        )
                        improved = improved or changed
                    if self.joint_pairs:
                        changed, inner, best = self._improve_joint(
                            objective, structure, inner, block_order, best, left, right
                        )
                        improved = improved or changed

            if not improved:
                break

    # ------------------------------------------------------------------ 构件
    def _initial_order(self, structure: BlockStructure, block: int) -> List[int]:
        """片段内初始顺序：最近邻 + or-opt(1)（都基于代理代价）。"""
        return _or_opt(structure, _nn_order(structure, block), self.intra_passes)

    def _block_order(
        self,
        structure: BlockStructure,
        objective: Objective,
        inner: Dict[int, List[int]],
        u2: int,
        regime,
        permutable: bool,
    ) -> List[int]:
        """确定块的访问顺序；可枚举时用精确目标函数逐个打分。"""
        identity = list(range(structure.n_blocks))
        if not permutable or self.pi_mode == "fixed":
            return identity

        mode = self.pi_mode
        if mode == "auto":
            mode = "enumerate" if structure.n_blocks <= 6 else "greedy"
        if mode == "greedy":
            return self._greedy_order(structure)

        candidates = self._order_candidates(structure, regime)
        best_order, best_cost = identity, float("inf")
        for order in candidates:
            endpoints = select_endpoints(structure, order, u2, gamma=self.gamma, criterion=self.endpoint_criterion)
            candidate = decode(structure, order, inner, endpoints)
            cost = objective(candidate)
            if cost < best_cost - 1e-12:
                best_order, best_cost = list(order), cost
        return best_order

    @staticmethod
    def _greedy_order(structure: BlockStructure) -> List[int]:
        """按片段重心的最近邻（贪心链）给出块序。"""
        centers = structure.centers
        remaining = list(range(1, structure.n_blocks))
        order = [0]
        while remaining:
            last = centers[order[-1]]
            nxt = min(remaining, key=lambda b: float(np.linalg.norm(centers[b] - last)))
            order.append(int(nxt))
            remaining.remove(int(nxt))
        return order

    @staticmethod
    def _order_candidates(structure: BlockStructure, regime) -> List[List[int]]:
        """候选块顺序：固定首块，``no_home`` 下再打破整体反向对称。"""
        n_blocks = structure.n_blocks
        if n_blocks < 2:
            return [[0]]
        if n_blocks > 6:
            return [BoundaryStitchedSearch._greedy_order(structure)]
        reversal_invariant = (
            regime is not None and CostRegime.from_value(regime) is CostRegime.NO_HOME
        )
        candidates: List[List[int]] = []
        for tail in itertools.permutations(range(1, n_blocks)):
            order = [0, *tail]
            if reversal_invariant and n_blocks >= 3 and order[1] > order[-1]:
                continue
            candidates.append(order)
        return candidates

    # ------------------------------------------------------------ 接缝精化
    @staticmethod
    def _seams_by_cost(
        structure: BlockStructure, block_order: Sequence[int]
    ) -> List[Tuple[int, int]]:
        """相邻块对，按"当前矩阵下该接缝的最小代价"从大到小排序。"""
        seams: List[Tuple[float, int, int]] = []
        for index in range(len(block_order) - 1):
            left, right = int(block_order[index]), int(block_order[index + 1])
            rows_l = np.asarray(structure.rows_of_block[left], dtype=int)
            rows_r = np.asarray(structure.rows_of_block[right], dtype=int)
            estimate = float(structure.pair_cost[np.ix_(rows_l, rows_r)].min())
            seams.append((estimate, left, right))
        seams.sort(key=lambda item: -item[0])
        return [(left, right) for _, left, right in seams]

    def _improve_side(
        self,
        objective: Objective,
        structure: BlockStructure,
        inner: Dict[int, List[int]],
        block_order: Sequence[int],
        best: float,
        block: int,
        side: str,
        neighbour: int,
    ) -> Tuple[bool, Dict[int, List[int]], float]:
        """把片段某一端的锚点位置与块内其它零件交换（穷举 / 窗口 / 旧动作集）。"""
        sequence = inner[block]
        if len(sequence) < 2:
            return False, inner, best
        anchor = 0 if side == "head" else len(sequence) - 1
        rows = [structure.row_of(pid) for pid in sequence]

        if self.legacy_window:
            for move in self._legacy_moves(sequence, anchor, side, structure):
                candidate = {b: list(seq) for b, seq in inner.items()}
                candidate[block] = self._legacy_apply(candidate[block], move)
                cost = objective(_concatenate(block_order, candidate))
                if cost < best - 1e-12:
                    return True, candidate, cost
            return False, inner, best

        if self.exhaustive_endpoints:
            positions = [j for j in range(len(sequence)) if j != anchor]
            if self.max_swaps_per_side:
                positions.sort(key=lambda j: structure.score_of(sequence[j], neighbour, self.endpoint_criterion))
                positions = positions[: self.max_swaps_per_side]
        else:
            width = max(1, self.u // 2)
            window = (
                list(range(0, min(width, len(sequence))))
                if side == "head"
                else list(range(max(0, len(sequence) - width), len(sequence)))
            )
            positions = [j for j in window if j != anchor]

        # 候选排序：朝邻居的实际亲和度升序（热启动矩阵下就是真实代价）
        positions.sort(key=lambda j: structure.score_of(sequence[j], neighbour, self.endpoint_criterion))

        for j in positions:
            candidate = {b: list(seq) for b, seq in inner.items()}
            # 关键：把候选"移到"端点，块内其余零件的相对顺序保持不变。
            # 用 swap 会把旧端点甩进程中间、顺带扰乱整条块内路径，于是"换端点"的
            # 内部代价被虚假放大，接缝收益根本显不出来。
            candidate[block] = _moved_to(candidate[block], sequence[j], side)
            cost = objective(_concatenate(block_order, candidate))
            if cost < best - 1e-12:
                return True, candidate, cost
        return False, inner, best

    def _improve_joint(
        self,
        objective: Objective,
        structure: BlockStructure,
        inner: Dict[int, List[int]],
        block_order: Sequence[int],
        best: float,
        left: int,
        right: int,
    ) -> Tuple[bool, Dict[int, List[int]], float]:
        """接缝级联合枚举：一次把两侧端点都换掉（单侧爬山做不到）。"""
        parts_left = inner[left]
        parts_right = inner[right]
        if not parts_left or not parts_right:
            return False, inner, best
        rows_left = [structure.row_of(pid) for pid in parts_left]
        rows_right = [structure.row_of(pid) for pid in parts_right]

        scored: List[Tuple[float, int, int]] = []
        for i, pid_left in enumerate(parts_left):
            for j, pid_right in enumerate(parts_right):
                scored.append(
                    (
                        float(structure.pair_cost[rows_left[i], rows_right[j]])
                        + self.gamma
                        * (structure.attach_of(pid_left) + structure.attach_of(pid_right)),
                        i,
                        j,
                    )
                )
        scored.sort(key=lambda item: item[0])

        for _, i, j in scored[: self.joint_pairs]:
            candidate = {b: list(seq) for b, seq in inner.items()}
            candidate[left] = _moved_to(candidate[left], parts_left[i], "tail")
            candidate[right] = _moved_to(candidate[right], parts_right[j], "head")
            cost = objective(_concatenate(block_order, candidate))
            if cost < best - 1e-12:
                return True, candidate, cost
        return False, inner, best

    def _improve_internal(
        self,
        objective: Objective,
        structure: BlockStructure,
        inner: Dict[int, List[int]],
        block_order: Sequence[int],
        best: float,
        block: int,
        locked: int = 0,
    ) -> Tuple[bool, Dict[int, List[int]], float]:
        """片段内 or-opt(1)，但用**精确目标函数**评估。

        为什么必须有这一环：``no_home`` 下块内代价占总目标的 95% 以上，而块内顺序
        一开始只用**代理**（零件对矩阵）构造过，此后从未被精确目标改进。只优化接缝
        会出现"接缝降一半、块内涨 8%"的净亏——这正是第一版的问题。

        候选按代理增量排序后只试前 ``exact_internal`` 个，因此评估开销可控。

        ``locked``：段首/段尾各有多少个位置**不许动**。``endpoint_policy="frozen"``
        时它就是 ``u/2``——端点由几何决定并锁死，成本搜索只能在内部重排。候选生成后
        还会再校验一次"锁定的两端逐位未变"，避免下标换算出错。
        """
        sequence = inner[block]
        n = len(sequence)
        if n < 3 or self.exact_internal < 1:
            return False, inner, best
        locked = max(0, min(int(locked), (n - 1) // 2))
        low, high = locked, n - locked  # 可动的内部区间 [low, high)
        if high - low < 2:
            return False, inner, best

        head_locked = tuple(sequence[:locked]) if locked else ()
        tail_locked = tuple(sequence[n - locked :]) if locked else ()

        base_cost = _path_cost(structure, sequence)
        scored: List[Tuple[float, int, int]] = []
        for i in range(low, high):
            for j in range(low, high + 1):  # j == high 表示插到锁定后缀之前
                if i == j:
                    continue
                trial = list(sequence)
                trial.insert(j, trial.pop(i))
                if locked:
                    if tuple(trial[:locked]) != head_locked:
                        continue
                    if tuple(trial[n - locked :]) != tail_locked:
                        continue
                scored.append(
                    (_path_cost(structure, trial) - base_cost, i, j)
                )
        scored.sort(key=lambda item: item[0])

        for _, i, j in scored[: self.exact_internal]:
            candidate = {b: list(seq) for b, seq in inner.items()}
            items = candidate[block]
            items.insert(j, items.pop(i))
            cost = objective(_concatenate(block_order, candidate))
            if cost < best - 1e-12:
                return True, candidate, cost
        return False, inner, best
    @staticmethod
    def _legacy_moves(
        sequence: Sequence[int],
        anchor: int,
        side: str,
        structure: BlockStructure,
    ) -> List[Move]:
        """改造前的动作集：窗口内提位 + 反序 + 与内部互换（按代理排序取前几个）。"""
        length = len(sequence)
        width = max(1, min(3, max(1, length - 1)))
        if side == "head":
            window = list(range(0, min(width, length)))
            interior = list(range(min(width, length), length))
        else:
            window = list(range(max(0, length - width), length))
            interior = list(range(0, max(0, length - width)))

        moves: List[Move] = []
        for position in window:
            if position != anchor:
                moves.append(("swap", anchor, position))
        if len(window) >= 2:
            moves.append(("reverse", window[0], window[-1]))
        if interior:
            rows = [structure.row_of(pid) for pid in sequence]
            ranked = sorted(
                interior, key=lambda p: float(structure.pair_cost[rows[anchor], rows[p]])
            )
            for position in ranked[: max(1, width)]:
                moves.append(("swap", window[0] if window else anchor, position))
        return moves[:6]

    @staticmethod
    def _legacy_apply(sequence: Sequence[int], move: Move) -> List[int]:
        items = [int(pid) for pid in sequence]
        if move[0] == "reverse":
            low, high = int(move[1]), int(move[2])
            items[low : high + 1] = list(reversed(items[low : high + 1]))
        else:
            i, j = int(move[1]), int(move[2])
            items[i], items[j] = items[j], items[i]
        return items

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "u": self.u,
            "gamma": self.gamma,
            "max_sweeps": self.max_sweeps,
            "pi_mode": self.pi_mode,
            "intra_passes": self.intra_passes,
            "realized_refresh": self.realized_refresh,
            "exhaustive_endpoints": self.exhaustive_endpoints,
            "joint_pairs": self.joint_pairs,
            "max_swaps_per_side": self.max_swaps_per_side,
            "legacy_window": self.legacy_window,
            "exact_internal": self.exact_internal,
            "endpoint_criterion": self.endpoint_criterion,
            "endpoint_policy": self.endpoint_policy,
            "centroid_space": self.centroid_space,
        }
