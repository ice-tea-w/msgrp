"""``block_islands`` 的全序 + UCB + 岛内重组版本（``block_islands_v2``）。

与 ``block_islands`` 的三处差别
-------------------------------
1. **块序候选是完整空间。** 原实现固定首块（``(0, *tail)``），``no_home`` 下只覆盖
   ``(K-1)!/2`` 个块序 —— 占全空间 ``K!/2`` 的 ``1/K``。本实现枚举全部 ``K!`` 个
   块序，``no_home`` 下按整体反向取规范形（``pi <= pi[::-1]``），因此覆盖
   ``K!/2``；``continuous`` 不做反向去重（首末 home 项不对称）。
   超过 :attr:`max_full_blocks` 个块时退化为恒等块序（避免 ``K!`` 爆炸）。
2. **岛规模按 UCB 分配**（``SIZING_POLICIES["ucb"]``）。探索期仍等额；开发期把
   ``state.slots`` 个槽位按 ``exploit + c·sqrt(ln T / n_i)`` 分配，弱岛被压到
   ``min_size`` 但不直接淘汰（保护期内不减）。
3. **岛内重组**。``_improve_island`` 以 ``crossover_rate`` 的概率在同岛两个个体之间
   做块内 OX 交叉（只换一个块的排列，保持块的零件集合不变），否则退化为普通变异。

与 ``block_islands`` 的共享部分（岛 = 块序、``Genome`` 与 π 正交、方向解析 DP、
出生 / 复活 / kick、统一记账）全部复用，不复制代码。

用法
----
::

    python -m msgrp search --instance data/one_pass_60.json \\
        --algorithm block_islands_v2 --regime no_home --clusterer cluster_blocks \\
        --evals 2000 --seeds 0 1 2 \\
        --params '{max_islands=60, evals_per_island=5, sizing=ucb, crossover_rate=0.3}'

参数 ``max_islands`` 需要显式调大才能让多个块序并存：默认的 ``island_cap`` 是
``min(max_islands, max(2, remaining // evals_per_island))``。

让每种块序保留 P 个个体
------------------------
``_run`` 按预算推导初始规模：``initial_size = min(max_size // 2, remaining // (8K))``。
所以把 ``max_size`` 设为 ``2P``（且 ``min_size <= P``）即可让每个块序恰好保留
``P`` 个个体；再配 ``sizing="equal"``，就是“10 个 123、10 个 132、10 个 213
作为一个结构化种群”的形态：

.. code-block:: console

    --params '{max_islands=3, max_size=20, sizing=equal}'

``sizing="sh"`` 在此形态上逐轮砍掉表现差的块序，幸存者仍保留多组个体；
``sizing="racing"`` 则按表现重新分配个体数（可能低于 P）。
"""

from __future__ import annotations

import itertools
import math
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from ..core.types import CostRegime
from .base import SEARCHERS
from .block_islands import (
    SIZING_POLICIES,
    BlockIslandSearch,
    Genome,
    Island,
    SizingPolicy,
    SizingState,
    _EPS,
    flatten,
)

__all__ = ["FullOrderIslandSearch", "UcbSizing", "SuccessiveHalvingSizing"]


# --------------------------------------------------------------------------- #
# 规模调度：UCB
# --------------------------------------------------------------------------- #
@SIZING_POLICIES("ucb")
class UcbSizing(SizingPolicy):
    """按 UCB 分数分配槽位（探索期等额，开发期按 ``exploit + 探索奖励``）。

    参数
    ----------
    c:
        探索系数（``c·sqrt(ln T / n_i)``）。越大越均匀，越小越集中。
    """

    name = "ucb"

    def __init__(self, c: float = 0.5) -> None:
        self.c = float(c)

    def rebalance(self, islands: Sequence[Island], state: SizingState) -> None:
        alive = [island for island in islands if island.alive and island.size > 0]
        if not alive:
            return
        if len(alive) < 2 or state.phase == "explore":
            for island in alive:
                island.size = max(int(state.min_size), int(state.initial_size))
            return

        ranked = sorted(alive, key=lambda island: (island.best_cost, island.pi))
        costs = [island.best_cost for island in ranked]
        lo, hi = min(costs), max(costs)
        span = max(hi - lo, 1e-9)
        total_evals = sum(max(1, island.evals) for island in ranked)

        scores: List[float] = []
        for island in ranked:
            exploit = 1.0 - (float(island.best_cost) - lo) / span
            bonus = self.c * math.sqrt(
                math.log(total_evals + 1.0) / max(1, island.evals)
            )
            scores.append(exploit + bonus)

        slots = max(int(state.slots), int(state.min_size) * len(ranked))
        alloc = {id(island): int(state.min_size) for island in ranked}
        for island in ranked:
            if island.evals < state.warmup_evals:
                alloc[id(island)] = max(int(state.min_size), int(state.initial_size))

        remaining = slots - sum(alloc.values())
        order = sorted(range(len(ranked)), key=lambda k: -scores[k])
        guard = 0
        while remaining > 0 and guard < 10 * (slots + len(ranked)):
            progressed = False
            for k in order:
                island = ranked[k]
                if alloc[id(island)] < int(state.max_size):
                    alloc[id(island)] += 1
                    remaining -= 1
                    progressed = True
                    if remaining <= 0:
                        break
            if not progressed:
                break
            guard += 1

        for island in islands:
            island.size = int(alloc.get(id(island), 0))


@SIZING_POLICIES("sh")
class SuccessiveHalvingSizing(SizingPolicy):
    """逐轮砍半 + 幸存者加深：先把预算摊到所有岛，再集中到少数好岛。

    这是"前期等规模、后期缩减"的直接实现（比 UCB 更激进：差的岛会被淘汰，
    而不是压到 ``min_size``）。保护期规则：任一同胞的 ``evals`` 低于
    ``state.warmup_evals`` 时本轮不缩减；存活岛数不低于 ``floor``。

    参数
    ----------
    floor:
        最少保留的岛数（默认 2）。
    """

    name = "sh"

    def __init__(self, floor: int = 2) -> None:
        self.floor = max(1, int(floor))

    def rebalance(self, islands: Sequence[Island], state: SizingState) -> None:
        alive = [island for island in islands if island.alive and island.size > 0]
        if not alive:
            return
        if state.phase == "explore":
            for island in alive:
                island.size = max(int(state.min_size), int(state.initial_size))
            return
        if len(alive) < 2:
            for island in alive:
                island.size = max(
                    int(state.min_size), min(int(state.max_size), int(state.slots))
                )
            return

        ranked = sorted(alive, key=lambda island: (island.best_cost, island.pi))
        if any(island.evals < state.warmup_evals for island in ranked):
            for island in ranked:
                island.size = max(int(state.min_size), int(state.initial_size))
            return

        keep = max(self.floor, len(ranked) // 2)
        if len(ranked) > keep:
            for island in ranked[keep:]:
                island.size = 0
                island.alive = False
            ranked = ranked[:keep]

        slots = max(int(state.slots), int(state.min_size) * len(ranked))
        per = max(
            int(state.min_size), min(int(state.max_size), slots // len(ranked))
        )
        for island in ranked:
            island.size = per
        remaining = slots - per * len(ranked)
        for island in ranked:
            if remaining <= 0:
                break
            add = min(int(state.max_size) - island.size, remaining)
            island.size += add
            remaining -= add
        for island in islands:
            if not island.alive:
                island.size = 0


# --------------------------------------------------------------------------- #
# 算法
# --------------------------------------------------------------------------- #
@SEARCHERS(
    "block_islands_v2",
    doc="块序全空间种群：完整块序 + UCB 规模分配 + 岛内 OX 重组",
)
class FullOrderIslandSearch(BlockIslandSearch):
    """完整块序空间上的岛模型（见模块 docstring 的三处差别）。

    额外参数
    ----------
    crossover_rate:
        每个个体以该概率改用"同岛另一成员"的块内 OX 交叉，而不是变异。
    crossover_min_block:
        块内零件数达到该值才允许交叉（过小的块交叉等价于随机交换）。
    max_full_blocks:
        完整枚举的上限；超过则改用"启发式 + 固定种子随机采样"得到候选池。
    max_pi_candidates:
        大 K 时采样池的上限（默认 64）。``K <= max_full_blocks`` 时忽略。
    pi_seed:
        采样用的固定种子，保证候选池可复现（默认 0）。

    其余参数与 :class:`~msgrp.search.block_islands.BlockIslandSearch` 相同。
    """

    name = "block_islands_v2"

    def __init__(
        self,
        *args: Any,
        crossover_rate: float = 0.3,
        crossover_min_block: int = 3,
        max_full_blocks: int = 7,
        max_pi_candidates: int = 64,
        pi_seed: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.crossover_rate = float(min(max(crossover_rate, 0.0), 1.0))
        self.crossover_min_block = max(2, int(crossover_min_block))
        self.max_full_blocks = max(2, int(max_full_blocks))
        self.max_pi_candidates = max(2, int(max_pi_candidates))
        self.pi_seed = int(pi_seed)

    # ------------------------------------------------------------------ 块序
    def _seam_scores(self, structure) -> dict:
        """块对之间的最小接缝代价（代理），只用于候选排序。"""
        K = structure.n_blocks
        seam = {}
        for a in range(K):
            for b in range(K):
                if a == b:
                    continue
                rows_a = np.asarray(structure.rows_of_block[a], dtype=int)
                rows_b = np.asarray(structure.rows_of_block[b], dtype=int)
                seam[(a, b)] = float(structure.pair_cost[np.ix_(rows_a, rows_b)].min())
        return seam

    def _pi_candidates(self, structure, regime) -> List[Tuple[int, ...]]:
        """块序候选：小 K 全枚举，大 K 启发式 + 固定种子采样，按代理接缝排序。"""
        K = structure.n_blocks
        identity = tuple(range(K))
        if K <= 1 or self.pi_mode == "single":
            return [identity]
        if K > self.max_full_blocks:
            return self._sampled_pi_candidates(structure, regime)

        candidates: List[Tuple[int, ...]] = []
        for pi in itertools.permutations(range(K)):
            if regime is CostRegime.NO_HOME and K >= 2 and pi > pi[::-1]:
                # 整体反向在 no_home 下成本相同（层内顺序可一并反向），只留一个代表。
                continue
            candidates.append(pi)

        seam = self._seam_scores(structure)
        candidates.sort(
            key=lambda order: (
                sum(seam[(order[k], order[k + 1])] for k in range(K - 1)),
                order,
            )
        )
        if identity not in candidates:
            candidates.append(identity)
        return candidates

    def _sampled_pi_candidates(self, structure, regime) -> List[Tuple[int, ...]]:
        """大 K 的候选池：恒等 + 每个起点一条簇心最近邻链 + 固定种子随机排列。

        池大小封顶 ``max_pi_candidates``；``no_home`` 下按整体反向取规范形去重。
        排序仍用接缝代理，因此前 ``max_islands`` 个进入种群。
        """
        K = structure.n_blocks
        cap = self.max_pi_candidates
        centers = np.asarray(structure.centers, dtype=float)
        pool: List[Tuple[int, ...]] = []
        seen: set = set()

        def add(order: Sequence[int]) -> None:
            pi = tuple(int(b) for b in order)
            if regime is CostRegime.NO_HOME and K >= 2 and pi > pi[::-1]:
                pi = pi[::-1]
            if pi not in seen:
                seen.add(pi)
                pool.append(pi)

        add(tuple(range(K)))
        # 每个起点一条"簇心最近邻"链，覆盖不同方位的最优可能。
        for start in range(K):
            order = [start]
            remaining = set(range(K)) - {start}
            while remaining:
                last = order[-1]
                nxt = min(
                    remaining,
                    key=lambda b: float(np.linalg.norm(centers[b] - centers[last])),
                )
                order.append(nxt)
                remaining.remove(nxt)
            add(order)
        # 固定种子随机排列补足池大小（可复现，不依赖运行时的 rng）。
        rng = np.random.default_rng(self.pi_seed)
        guard = 0
        while len(pool) < cap and guard < 100 * cap:
            guard += 1
            add(rng.permutation(K).tolist())

        seam = self._seam_scores(structure)
        pool.sort(
            key=lambda order: (
                sum(seam[(order[k], order[k + 1])] for k in range(K - 1)),
                order,
            )
        )
        return pool

    # ------------------------------------------------------------- 岛内重组
    @staticmethod
    def _ox_block(
        parent: Genome,
        donor: Genome,
        block: int,
        rng: np.random.Generator,
        min_block: int = 3,
    ) -> Optional[Genome]:
        """块内 OX 交叉：保留 parent 的一段，其余按 donor 的循环顺序填充。"""
        a = parent.inner[int(block)]
        b = donor.inner[int(block)]
        n = len(a)
        if n < max(3, min_block) or len(b) != n:
            return None
        i, j = sorted(int(v) for v in rng.choice(n, size=2, replace=False))
        if j - i < 1:
            return None

        child: List[Optional[int]] = [None] * n
        child[i : j + 1] = list(a[i : j + 1])
        used = set(child[i : j + 1])
        donor_order = [b[(j + 1 + k) % n] for k in range(n)]
        donor_order = [value for value in donor_order if value not in used]
        slots = [(j + 1 + k) % n for k in range(n) if child[(j + 1 + k) % n] is None]
        for position, value in zip(slots, donor_order):
            child[position] = value
        sequence = tuple(int(value) for value in child)
        if sequence == a:
            return None
        inner = list(parent.inner)
        inner[int(block)] = sequence
        return Genome(tuple(inner))

    def _improve_island(self, island, objective, ctx, acceptance_ctx) -> bool:  # type: ignore[override]
        """一个岛跑一代：每个个体出 1 个子代（交叉优先，否则变异）。"""
        self._sync_population(island, objective, ctx)
        improved = False
        wins = 0
        count = min(island.size, len(island.members))
        for index in range(count):
            parent = island.members[index]
            current = island.costs[index]
            child: Optional[Genome] = None
            if (
                self.crossover_rate > 0.0
                and count >= 2
                and float(ctx.rng.random()) < self.crossover_rate
            ):
                other = int(ctx.rng.integers(count - 1))
                if other >= index:
                    other += 1
                child = self._ox_block(
                    parent,
                    island.members[other],
                    int(ctx.pick_block()),
                    ctx.rng,
                    self.crossover_min_block,
                )
            if child is None or child == parent:
                child = self.mutator.propose(parent, ctx)
            if child is None or child == parent:
                continue

            cost = float(objective(flatten(island.pi, child)))
            island.evals += 1
            island.attempts += 1
            if self.acceptance.accept(current, cost, acceptance_ctx):
                island.members[index] = child
                island.costs[index] = cost
                if cost < island.best_cost - _EPS:
                    island.best_cost = cost
                    island.best_genome = child
                    island.wins += 1
                    wins += 1
                    improved = True

        rate = wins / max(1, island.size)
        if rate > 0.2:
            island.strength = min(4.0, island.strength * 1.2)
        else:
            island.strength = max(1.0, island.strength * 0.85)
        return improved

    # ------------------------------------------------------------------ 描述
    def describe(self) -> dict:
        data = super().describe()
        data.update(
            {
                "crossover_rate": self.crossover_rate,
                "crossover_min_block": self.crossover_min_block,
                "max_full_blocks": self.max_full_blocks,
                "pi_enumeration": "full" if self.pi_mode != "single" else "identity",
            }
        )
        return data

