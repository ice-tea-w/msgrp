"""块序种群（岛模型）：把「块顺序」显式提升为种群，块内顺序作为个体。

为什么需要它
------------
``no_home`` / ``continuous`` 口径下，块的**访问顺序**对目标函数有实质影响（实测
60 零件 / 5 块：全部 120 个块序的极差 14%，同一批解在层内顺序优化之后极差扩大到
28%），而且**块序与层内顺序强耦合**：同一组块序，按"簇内 id 序"排时排名第一的，
在层内序做 60 次爬山之后会掉到最末。因此"先用代理或初始成本给块序排名、只留一个"
是不可靠的 —— 必须让多个块序**并行地**各自优化自己的层内顺序，再按真实进度分配
预算。

搜索空间因此被精确划分（这是本模块的方法论前提）::

    S = Π × ∏_{k=1..K} I_k
    Π    = 块序，|Π| = (K-1)!（NoHome 下再破整体反向对称，减半）
    I_k  = 第 k 块的层内排列，|I_k| = |B_k|!

**岛 = Π 的一个元素。** 岛与岛互不重叠，因此"淘汰一个岛"不会丢掉别的岛也能找到
的解；反之，扁平排列表示下每次 swap 同时改动「分组 / 块序 / 层内序」三者，岛的身份
无法维持。第二个性质是 ``inner`` 与 π **正交**：``inner`` 以块 id 为键，与 π 无关，
因此同一个 ``Genome`` 在任意岛里都合法 —— 个体可以在岛之间自由迁移。

三个自由度的分工也正对应三套算子::

    π         决定「接缝拓扑」——哪两块相邻        ← 岛的身份，由迁移 / 出生改动
    b∈{0,1}^K 决定「接缝上站谁」——每块朝前还是朝后  ← 解析可解（方向通道）
    inner     决定「块内路径」——零件怎么走        ← 随机变异（本模块的个体算子）

可替换接口（全部经注册表，配置里按名字选）
------------------------------------------
* :data:`BLOCK_MUTATORS` —— 个体变异算子（``adjacent_swap`` / ``insertion`` /
  ``segment_move`` / ``reverse`` / ``seam_move`` / ``block_reverse`` / ``mixed``）；
* :data:`ORIENTATION_SOLVERS` —— 块方向求解（``exact`` 链状 DP / ``enumerate``
  穷举 / ``identity`` 关闭）；
* :data:`ACCEPTANCE_RULES` —— 个体接受准则（``elitist`` / ``threshold`` / ``sa``）；
* :data:`SIZING_POLICIES` —— 岛规模调度（``equal`` / ``racing`` / ``halving``）。

预算与记账
----------
所有候选都只经 :class:`~msgrp.search.base.Objective` 打分，因此评估计数、缓存、
预算与尝试次数闸门与其他算法完全一致，横向数值可直接比较。

一个实测得到的效率事实：本模块只改**一个块**的层内顺序，而
:class:`~msgrp.decomposition.assignment.LocalDPHungarianAssigner` 的 DP 记忆化以
``(段零件序列, 吸盘列, 口径)`` 为键，因此另外 ``K-1`` 段的键完全不变 —— 于是

* 冷启动（缓存全空）：约 97 ms / 次；
* 该块的新顺序首次出现：约 21 ms / 次（只重算这一个块的 5 个 DP 子问题）；
* 该块顺序已在缓存里（**不同岛共用同一块顺序时很常见**）：约 2 ms / 次。

多岛共享同一个 ``Evaluator``，因此第三种情形占比很高（实测 400 次唯一评估总耗时
0.76 s ≈ 1.9 ms/次）。这是"每个变异都精确评估、不做代理预筛"的依据。

口径与前提
----------
* ``per_round`` 下每段独立进出 home，块序对目标函数**恒等**（实测 120 个块序只有
  1 个成本）。此时本算法**自动降级为单岛**（只做层内搜索），并在 ``meta`` 里注明，
  而不是抛错 —— 否则现有的"每个注册算法都必须通过"的契约测试会失败。
* ``no_home`` 下要求片段数等于吸盘组数（片段 ↔ 组双射），否则全部候选不可行，属于
  配置错误，初始化时直接报错。
* 聚类器必须 ``uses_permutation=True``（``sequential`` / ``cluster_blocks``），否则
  目标函数恒定、搜索空转。
"""

from __future__ import annotations

import itertools
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.instance import Instance
from ..core.registry import Registry
from ..core.types import CostRegime
from ..decomposition.boundary import BlockStructure, build_block_structure
from .base import SEARCHERS, Objective, SearchAlgorithm

__all__ = [
    # 数据结构
    "Genome",
    "Island",
    "MutationContext",
    "AcceptanceContext",
    "SizingState",
    # 接口
    "BlockMutator",
    "OrientationSolver",
    "AcceptanceRule",
    "SizingPolicy",
    # 注册表
    "BLOCK_MUTATORS",
    "ORIENTATION_SOLVERS",
    "ACCEPTANCE_RULES",
    "SIZING_POLICIES",
    # 算法
    "BlockIslandSearch",
    # 工具
    "flatten",
    "orientation_cost",
]

_EPS = 1e-12


# --------------------------------------------------------------------------- #
# 基因型与岛
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Genome:
    """个体基因型：每个块的**零件 id 层内顺序**，与块顺序 π 正交。

    ``inner[b]`` 是块 ``b``（``blocks`` 元组里的下标，稳定不变）的访问顺序。
    与 π 组合后才能拼出一条完整排列（见 :func:`flatten`）。
    """

    inner: Tuple[Tuple[int, ...], ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "inner", tuple(tuple(int(p) for p in block) for block in self.inner)
        )


def flatten(pi: Sequence[int], genome: Genome) -> Tuple[int, ...]:
    """按块序 ``pi`` 把基因型拼成完整的零件排列（搜索的候选）。"""
    out: List[int] = []
    for block in pi:
        out.extend(genome.inner[int(block)])
    return tuple(out)


@dataclass
class Island:
    """一个块序 = 一个种群（岛）。"""

    pi: Tuple[int, ...]
    members: List[Genome] = field(default_factory=list)
    costs: List[float] = field(default_factory=list)
    best_cost: float = math.inf
    best_genome: Optional[Genome] = None
    size: int = 1
    evals: int = 0
    attempts: int = 0
    wins: int = 0
    stall: int = 0
    strength: float = 2.0
    alive: bool = True
    rng: Optional[np.random.Generator] = field(default=None, repr=False)

    @property
    def n_members(self) -> int:
        """当前个体数。"""
        return len(self.members)

    def worst_index(self) -> int:
        """成本最差的个体下标（用于替换）。"""
        return int(np.argmax(self.costs)) if self.costs else 0

    def summary(self) -> Dict[str, Any]:
        """可序列化的紧凑状态（写入结果的 ``meta``）。"""
        return {
            "pi": list(self.pi),
            "size": int(self.size),
            "members": int(len(self.members)),
            "evals": int(self.evals),
            "wins": int(self.wins),
            "alive": bool(self.alive),
            "best_cost": None if not math.isfinite(self.best_cost) else float(self.best_cost),
            "strength": round(float(self.strength), 3),
        }


# --------------------------------------------------------------------------- #
# 个体变异：上下文与算子
# --------------------------------------------------------------------------- #
@dataclass
class MutationContext:
    """一次变异所需的一切（避免算子去读算法内部状态）。"""

    structure: BlockStructure
    rng: np.random.Generator
    phase: str = "explore"
    weights: Optional[np.ndarray] = None
    strength: float = 2.0

    @property
    def n_blocks(self) -> int:
        """块数量。"""
        return self.structure.n_blocks

    def pick_block(self) -> int:
        """按块的权重抽一个块（权重由算法按 ``block_selection`` 给出）。"""
        n = self.n_blocks
        if self.weights is None:
            return int(self.rng.integers(n))
        p = np.asarray(self.weights, dtype=float)
        total = float(p.sum())
        if not np.isfinite(total) or total <= 0.0:
            return int(self.rng.integers(n))
        return int(self.rng.choice(n, p=p / total))

    def row(self, part_id: int) -> int:
        """零件 id 的矩阵行下标。"""
        return self.structure.row_of(int(part_id))

    def path_cost(self, sequence: Sequence[int]) -> float:
        """该块内顺序的**代理**路径代价（组受限零件对矩阵）。"""
        pair = self.structure.pair_cost
        rows = [self.row(pid) for pid in sequence]
        return float(sum(float(pair[a, b]) for a, b in zip(rows[:-1], rows[1:])))

    def commit(self, genome: Genome, block: int, sequence: Sequence[int]) -> Genome:
        """把块 ``block`` 的新顺序写回基因型。"""
        inner = list(genome.inner)
        inner[int(block)] = tuple(int(p) for p in sequence)
        return Genome(tuple(inner))


class BlockMutator(ABC):
    """个体变异算子：只改**一个块**的层内顺序，绝不跨块。"""

    name: ClassVar[str] = "mutator"

    @abstractmethod
    def propose(self, genome: Genome, ctx: MutationContext) -> Optional[Genome]:
        """返回一个子代基因型；没有合法移动时返回 ``None``。

        实现约定：

        * 返回的子代必须保持每个块的**零件集合不变**（只改顺序）；
        * **绝不能返回与输入相同的基因型**（恒等移动只会烧掉尝试次数闸门，不产生
          评估）；
        * 随机性只能来自 ``ctx.rng``，抽样顺序必须固定，否则同种子不可复现。
        """


#: 个体变异算子的注册表。
BLOCK_MUTATORS: Registry[BlockMutator] = Registry("block mutation operator")


def _distinct_positions(rng: np.random.Generator, n: int) -> Optional[Tuple[int, int]]:
    """均匀抽两个不同下标。"""
    if n < 2:
        return None
    i, j = (int(v) for v in rng.choice(n, size=2, replace=False))
    return i, j


@BLOCK_MUTATORS("adjacent_swap")
class AdjacentSwapMutator(BlockMutator):
    """交换块内相邻两个零件（最温和的算子，逼近时的细调）。"""

    name = "adjacent_swap"

    def propose(self, genome: Genome, ctx: MutationContext) -> Optional[Genome]:
        block = ctx.pick_block()
        sequence = list(genome.inner[block])
        n = len(sequence)
        if n < 2:
            return None
        i = int(ctx.rng.integers(n - 1))
        sequence[i], sequence[i + 1] = sequence[i + 1], sequence[i]
        return ctx.commit(genome, block, sequence)


@BLOCK_MUTATORS("insertion")
class InsertionMutator(BlockMutator):
    """把块内一个零件插到另一个位置（or-opt(1)），可选代理预筛。

    参数
    ----------
    screen:
        为 ``True``（默认）时枚举该块内全部非恒等插入、用组受限零件对矩阵打分，
        再在代理排名前 ``top`` 个里随机取一个。代理只用于**选哪个候选去精确评估**，
        不用于裁决 —— 实测代理在块内的判别力远好于跨块序。
    top:
        代理排名参与抽签的候选个数。默认 ``1``（取代理最优）：实测在
        60 零件 / 5 块上，``top=1`` 比 ``top=6`` 的最终解更好（1000 次评估：
        4809 vs 5146）且更快；调大它会换来个体间更大的多样性，适合做消融。
    max_candidates:
        块很大时限制枚举规模（超过则随机抽样），防止单次变异开销失控。
    """

    name = "insertion"

    def __init__(self, screen: bool = True, top: int = 1, max_candidates: int = 256) -> None:
        self.screen = bool(screen)
        self.top = max(1, int(top))
        self.max_candidates = max(4, int(max_candidates))

    def _ranked_moves(self, sequence: Sequence[int], ctx: MutationContext) -> List[Tuple[float, int, int]]:
        """全部非恒等插入的 ``(代理增量, source, target)``，按增量升序。"""
        n = len(sequence)
        base = ctx.path_cost(sequence)
        moves: List[Tuple[float, int, int]] = []
        for source in range(n):
            for target in range(n):
                if source == target:
                    continue
                trial = list(sequence)
                trial.insert(target, trial.pop(source))
                if tuple(trial) == tuple(sequence):
                    continue
                moves.append((ctx.path_cost(trial) - base, source, target))
        moves.sort(key=lambda item: item[0])
        if len(moves) > self.max_candidates:
            keep = np.asarray(
                ctx.rng.choice(len(moves), size=self.max_candidates, replace=False), dtype=int
            )
            moves = [moves[int(i)] for i in sorted(keep.tolist())]
            moves.sort(key=lambda item: item[0])
        return moves

    def propose(self, genome: Genome, ctx: MutationContext) -> Optional[Genome]:
        block = ctx.pick_block()
        sequence = list(genome.inner[block])
        n = len(sequence)
        if n < 2:
            return None
        if self.screen and n >= 3:
            moves = self._ranked_moves(sequence, ctx)
            if not moves:
                return None
            width = min(self.top, len(moves))
            _, source, target = moves[int(ctx.rng.integers(width))]
        else:
            pair = _distinct_positions(ctx.rng, n)
            if pair is None:
                return None
            source, target = pair
        trial = list(sequence)
        trial.insert(target, trial.pop(source))
        if tuple(trial) == tuple(sequence):
            return None
        return ctx.commit(genome, block, trial)


@BLOCK_MUTATORS("segment_move")
class SegmentMoveMutator(BlockMutator):
    """搬动块内一段长度 ``2..max_length`` 的连续子序列（or-opt(k)，跨步较大）。"""

    name = "segment_move"

    def __init__(self, max_length: int = 3) -> None:
        self.max_length = max(2, int(max_length))

    def propose(self, genome: Genome, ctx: MutationContext) -> Optional[Genome]:
        block = ctx.pick_block()
        sequence = list(genome.inner[block])
        n = len(sequence)
        limit = min(self.max_length, max(2, int(round(ctx.strength))), n - 1)
        if n < 3 or limit < 2:
            return None
        length = int(ctx.rng.integers(2, limit + 1))
        start = int(ctx.rng.integers(n - length + 1))
        block_slice = sequence[start : start + length]
        rest = sequence[:start] + sequence[start + length :]
        target = int(ctx.rng.integers(len(rest) + 1))
        trial = rest[:target] + block_slice + rest[target:]
        if trial == sequence:
            return None
        return ctx.commit(genome, block, trial)


@BLOCK_MUTATORS("reverse")
class ReverseMutator(BlockMutator):
    """反转块内一个子区间（2-opt）：对称代价下只改两条边。"""

    name = "reverse"

    def propose(self, genome: Genome, ctx: MutationContext) -> Optional[Genome]:
        block = ctx.pick_block()
        sequence = list(genome.inner[block])
        n = len(sequence)
        if n < 3:
            return None
        for _ in range(4):
            i, j = sorted(int(v) for v in ctx.rng.choice(n, size=2, replace=False))
            if j - i < 2:
                continue
            sequence[i : j + 1] = sequence[i : j + 1][::-1]
            return ctx.commit(genome, block, sequence)
        return None


@BLOCK_MUTATORS("seam_move")
class SeamMoveMutator(BlockMutator):
    """把一个内部零件挪到块首或块尾（大跨步，直接改接缝端点）。"""

    name = "seam_move"

    def propose(self, genome: Genome, ctx: MutationContext) -> Optional[Genome]:
        block = ctx.pick_block()
        sequence = list(genome.inner[block])
        n = len(sequence)
        if n < 3:
            return None
        position = int(ctx.rng.integers(1, n - 1))
        value = sequence.pop(position)
        if bool(ctx.rng.random() < 0.5):
            sequence.insert(0, value)
        else:
            sequence.append(value)
        return ctx.commit(genome, block, sequence)


@BLOCK_MUTATORS("block_reverse")
class BlockReverseMutator(BlockMutator):
    """翻转整块（纯接缝坐标：对称代价下块内路径长度不变）。

    保留它是为了消融"随机翻转"与"方向 DP"的差别；正常使用请交给
    :data:`ORIENTATION_SOLVERS` 的 ``exact``（解析最优），而不是随机抽。
    """

    name = "block_reverse"

    def propose(self, genome: Genome, ctx: MutationContext) -> Optional[Genome]:
        block = ctx.pick_block()
        sequence = list(genome.inner[block])
        if len(sequence) < 2:
            return None
        return ctx.commit(genome, block, sequence[::-1])


@BLOCK_MUTATORS("mixed")
class MixedMutator(BlockMutator):
    """按阶段加权的算子组合（默认算子）。

    探索阶段偏大跨步（``insertion`` / ``seam_move`` / ``reverse``），开发阶段偏细调
    （``adjacent_swap`` / ``insertion``）。权重按 ``{算子名: 权重}`` 给出，名字取自
    :data:`BLOCK_MUTATORS`；某一算子在当前块上无合法移动时会自动换下一个。
    """

    name = "mixed"

    def __init__(
        self,
        explore: Optional[Dict[str, float]] = None,
        exploit: Optional[Dict[str, float]] = None,
        params: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        self.explore = dict(
            explore
            or {
                "insertion": 0.45,
                "seam_move": 0.20,
                "reverse": 0.15,
                "segment_move": 0.12,
                "adjacent_swap": 0.08,
            }
        )
        self.exploit = dict(
            exploit or {"insertion": 0.45, "adjacent_swap": 0.30, "seam_move": 0.25}
        )
        #: 传给被组合算子的构造参数，例如 ``{"insertion": {"top": 1}}``。
        self.params = {name: dict(value) for name, value in dict(params or {}).items()}
        self._resolved: Dict[str, List[Tuple[BlockMutator, float]]] = {}

    def _operators(self, phase: str) -> List[Tuple[BlockMutator, float]]:
        table = self.exploit if phase == "exploit" else self.explore
        key = str(sorted(table.items()))
        cached = self._resolved.get(key)
        if cached is not None:
            return cached
        operators: List[Tuple[BlockMutator, float]] = []
        for name, weight in table.items():
            if name == self.name or float(weight) <= 0.0:
                continue
            options = dict(self.params.get(name, {}))
            operators.append((BLOCK_MUTATORS.create(name, **options), float(weight)))
        self._resolved[key] = operators
        return operators

    def propose(self, genome: Genome, ctx: MutationContext) -> Optional[Genome]:
        operators = self._operators(ctx.phase)
        if not operators:
            return None
        weights = np.asarray([w for _, w in operators], dtype=float)
        weights = weights / float(weights.sum())
        order = ctx.rng.choice(len(operators), size=len(operators), replace=False, p=weights)
        for index in order:
            candidate = operators[int(index)][0].propose(genome, ctx)
            if candidate is not None and candidate != genome:
                return candidate
        return None

    def describe(self) -> Dict[str, Any]:
        """本次使用的权重表（写入结果）。"""
        return {"name": self.name, "explore": dict(self.explore), "exploit": dict(self.exploit)}


# --------------------------------------------------------------------------- #
# 方向通道：块方向（整块反转）的解析求解
# --------------------------------------------------------------------------- #
def _head_tail(genome: Genome, block: int) -> Tuple[int, int]:
    """块 ``block`` 在"不反转"下的 ``(首件, 末件)``。"""
    sequence = genome.inner[block]
    return int(sequence[0]), int(sequence[-1])


def orientation_cost(
    structure: BlockStructure,
    pi: Sequence[int],
    genome: Genome,
    bits: Sequence[int],
    home_costs: Optional[np.ndarray] = None,
) -> float:
    """方向位 ``bits`` 下的**预测**总代价（接缝 + 可选的 home 出入项）。

    预测只用 :attr:`BlockStructure.pair_cost`（与接缝同空间），不含块内路径 ——
    因为对称代价下整块反转不改变块内路径长度（实测极差 0.0）。
    """
    K = len(pi)
    if K == 0:
        return 0.0
    pair = structure.pair_cost
    rows = [structure.rows_of_block[int(block)] for block in pi]
    total = 0.0
    heads: List[int] = []
    tails: List[int] = []
    for index, block in enumerate(pi):
        head, tail = _head_tail(genome, int(block))
        if bits[index]:
            head, tail = tail, head
        heads.append(structure.row_of(head))
        tails.append(structure.row_of(tail))
    for k in range(K - 1):
        total += float(pair[tails[k], heads[k + 1]])
    if home_costs is not None:
        total += float(home_costs[heads[0]]) + float(home_costs[tails[-1]])
    return float(total)


class OrientationSolver(ABC):
    """块方向（每块朝前 / 朝后）的求解接口。

    输入 ``(structure, pi, genome)``，输出长度 ``K`` 的 0/1 序列 —— 第 ``k`` 位为
    1 表示块 ``pi[k]`` 的层内顺序取反。
    """

    name: ClassVar[str] = "orientation"

    @abstractmethod
    def solve(
        self,
        structure: BlockStructure,
        pi: Sequence[int],
        genome: Genome,
        *,
        home_costs: Optional[np.ndarray] = None,
    ) -> Tuple[int, ...]:
        """返回方向位；无改进空间时返回全 0。"""


#: 块方向求解器的注册表。
ORIENTATION_SOLVERS: Registry[OrientationSolver] = Registry("block orientation solver")


@ORIENTATION_SOLVERS("exact")
class ExactOrientation(OrientationSolver):
    """二元链状 MRF 的精确 DP。

    ``min Σ u_k(b_k) + Σ s_k(b_k, b_{k+1})``：``s_k`` 是接缝代价，``u_k`` 是首块
    进入 / 末块退出的 home 项（仅 ``continuous`` 需要，``no_home`` 下为 0）。
    状态只有 2 个，复杂度 ``O(K)``。
    """

    name = "exact"

    def solve(
        self,
        structure: BlockStructure,
        pi: Sequence[int],
        genome: Genome,
        *,
        home_costs: Optional[np.ndarray] = None,
    ) -> Tuple[int, ...]:
        K = len(pi)
        if K <= 1:
            return tuple(0 for _ in range(K))
        pair = structure.pair_cost
        rows = [structure.rows_of_block[int(block)] for block in pi]
        heads = [[0, 0] for _ in range(K)]
        tails = [[0, 0] for _ in range(K)]
        for index, block in enumerate(pi):
            head, tail = _head_tail(genome, int(block))
            heads[index] = [structure.row_of(head), structure.row_of(tail)]
            tails[index] = [structure.row_of(tail), structure.row_of(head)]

        seam = np.zeros((K - 1, 2, 2))
        for k in range(K - 1):
            for a in (0, 1):
                for b in (0, 1):
                    seam[k, a, b] = float(pair[tails[k][a], heads[k + 1][b]])
        unary = np.zeros((K, 2))
        if home_costs is not None:
            unary[0, 0] = float(home_costs[heads[0][0]])
            unary[0, 1] = float(home_costs[heads[0][1]])
            unary[K - 1, 0] = float(home_costs[tails[K - 1][0]])
            unary[K - 1, 1] = float(home_costs[tails[K - 1][1]])

        dp = unary[0].copy()
        back = np.zeros((K, 2), dtype=np.int64)
        for k in range(1, K):
            current = np.full(2, np.inf)
            for now in (0, 1):
                best, best_prev = np.inf, 0
                for prev in (0, 1):
                    value = float(dp[prev]) + float(seam[k - 1, prev, now])
                    if value < best:
                        best, best_prev = value, prev
                current[now] = best + float(unary[k, now])
                back[k, now] = best_prev
            dp = current
        last = int(np.argmin(dp))
        if not np.isfinite(dp[last]):
            return tuple(0 for _ in range(K))
        bits = [0] * K
        bits[K - 1] = last
        for k in range(K - 1, 0, -1):
            bits[k - 1] = int(back[k, bits[k]])
        return tuple(bits)


@ORIENTATION_SOLVERS("enumerate")
class EnumerateOrientation(OrientationSolver):
    """穷举 ``2^K`` 种方向组合（测试用的参考实现，也是 ``exact`` 的对拍 oracle）。"""

    name = "enumerate"

    def __init__(self, max_blocks: int = 16) -> None:
        self.max_blocks = int(max_blocks)

    def solve(
        self,
        structure: BlockStructure,
        pi: Sequence[int],
        genome: Genome,
        *,
        home_costs: Optional[np.ndarray] = None,
    ) -> Tuple[int, ...]:
        K = len(pi)
        if K <= 1:
            return tuple(0 for _ in range(K))
        if K > self.max_blocks:
            raise ValueError(
                f"enumerate orientation is limited to {self.max_blocks} blocks, got {K}"
            )
        best_bits, best = tuple(0 for _ in range(K)), math.inf
        for mask in range(1 << K):
            bits = tuple((mask >> k) & 1 for k in range(K))
            value = orientation_cost(structure, pi, genome, bits, home_costs)
            if value < best - _EPS:
                best, best_bits = value, bits
        return best_bits


@ORIENTATION_SOLVERS("identity")
class IdentityOrientation(OrientationSolver):
    """关闭方向通道（消融用）：永远不做反转。"""

    name = "identity"

    def solve(
        self,
        structure: BlockStructure,
        pi: Sequence[int],
        genome: Genome,
        *,
        home_costs: Optional[np.ndarray] = None,
    ) -> Tuple[int, ...]:
        return tuple(0 for _ in range(len(pi)))


# --------------------------------------------------------------------------- #
# 接受准则
# --------------------------------------------------------------------------- #
@dataclass
class AcceptanceContext:
    """接受准则的上下文。"""

    rng: np.random.Generator
    temperature: float = 0.0
    tolerance: float = 1e-12


class AcceptanceRule(ABC):
    """子代替换父代的判据。"""

    name: ClassVar[str] = "acceptance"

    @abstractmethod
    def accept(self, current: float, candidate: float, ctx: AcceptanceContext) -> bool:
        """``candidate`` 能否替换成本为 ``current`` 的父代。"""


#: 接受准则的注册表。
ACCEPTANCE_RULES: Registry[AcceptanceRule] = Registry("acceptance rule")


@ACCEPTANCE_RULES("elitist")
class ElitistAcceptance(AcceptanceRule):
    """严格改进才接受（默认；与框架里其他算法的首次改进语义一致）。"""

    name = "elitist"

    def accept(self, current: float, candidate: float, ctx: AcceptanceContext) -> bool:
        return bool(candidate < current - ctx.tolerance)


@ACCEPTANCE_RULES("threshold")
class ThresholdAcceptance(AcceptanceRule):
    """允许小幅变差的阈值接受（``tau`` 相对容差，按概率接受）。

    参数
    ----------
    tau:
        允许的相对劣化（默认 0.01，即 1%）。
    probability:
        劣化被接受的概率（默认 0.3）。
    """

    name = "threshold"

    def __init__(self, tau: float = 0.01, probability: float = 0.3) -> None:
        self.tau = float(tau)
        self.probability = float(probability)

    def accept(self, current: float, candidate: float, ctx: AcceptanceContext) -> bool:
        if candidate < current - ctx.tolerance:
            return True
        if not math.isfinite(current):
            return False
        limit = current * (1.0 + self.tau)
        return bool(candidate <= limit and ctx.rng.random() < self.probability)


@ACCEPTANCE_RULES("sa")
class SimulatedAnnealingAcceptance(AcceptanceRule):
    """Metropolis 准则；温度由算法按阶段给（探索高、开发低）。"""

    name = "sa"

    def accept(self, current: float, candidate: float, ctx: AcceptanceContext) -> bool:
        delta = candidate - current
        if delta <= ctx.tolerance:
            return True
        if ctx.temperature <= 0.0:
            return False
        return bool(ctx.rng.random() < math.exp(-delta / ctx.temperature))


# --------------------------------------------------------------------------- #
# 规模调度
# --------------------------------------------------------------------------- #
@dataclass
class SizingState:
    """一次规模调度的输入（全部由算法提供，策略不改它）。"""

    phase: str = "explore"
    initial_size: int = 2
    min_size: int = 1
    max_size: int = 8
    alpha: float = 0.25
    gamma: float = 0.25
    shrink: float = 0.5
    warmup_evals: int = 8
    generation: int = 0
    slots: int = 0


class SizingPolicy(ABC):
    """岛的规模调度：只改 ``island.size`` / ``island.alive``，不碰个体内容。"""

    name: ClassVar[str] = "sizing"

    @abstractmethod
    def rebalance(self, islands: Sequence[Island], state: SizingState) -> None:
        """就地调整规模；``state.slots`` 是允许占用的总槽位。"""


#: 规模调度的注册表。
SIZING_POLICIES: Registry[SizingPolicy] = Registry("population sizing policy")


def _alive(islands: Sequence[Island]) -> List[Island]:
    return [island for island in islands if island.alive and island.size > 0]


def _refill(ranked: Sequence[Island], target: int, state: SizingState) -> None:
    """把槽位补到 ``target``，优先给排名靠前的岛（不超过 ``max_size``）。"""
    used = sum(island.size for island in ranked)
    cursor = 0
    guard = 0
    while used < target and ranked and guard < 10 * (target + len(ranked)):
        island = ranked[cursor % len(ranked)]
        if island.alive and island.size < state.max_size:
            island.size += 1
            used += 1
        cursor += 1
        guard += 1
        if all(island.size >= state.max_size for island in ranked if island.alive):
            break


@SIZING_POLICIES("equal")
class EqualSizing(SizingPolicy):
    """固定规模：始终保持与初始一致（消融用，隔离"规模自适应"的贡献）。"""

    name = "equal"

    def rebalance(self, islands: Sequence[Island], state: SizingState) -> None:
        for island in _alive(islands):
            island.size = int(state.initial_size)


@SIZING_POLICIES("racing")
class RacingSizing(SizingPolicy):
    """两阶段 + 保护期 + 腾挪槽位。

    * **探索阶段**（``state.phase == "explore"``）：所有岛规模一致，严格等额；
    * **开发阶段**：按 ``best_cost`` 排名，前 ``alpha`` 各得 1 个槽位，后 ``gamma``
      规模按 ``shrink`` 缩减、低于 ``min_size`` 判定休眠；腾出的槽位全部补给排名靠前
      的岛（直到 ``max_size``）。
    * **保护期**：累计尝试少于 ``warmup_evals`` 的岛不参与缩减 —— 否则 24 个个体各
      跑一次就淘汰一半，等于按噪声决策（实测块序排名会被层内顺序翻转，必须给它时间）。
    """

    name = "racing"

    def rebalance(self, islands: Sequence[Island], state: SizingState) -> None:
        alive = _alive(islands)
        if len(alive) < 2:
            return
        if state.phase == "explore":
            for island in alive:
                island.size = max(int(state.min_size), int(state.initial_size))
            return

        ranked = sorted(alive, key=lambda island: (island.best_cost, island.pi))
        count = len(ranked)
        n_win = max(1, int(math.ceil(state.alpha * count)))
        n_lose = max(1, int(math.ceil(state.gamma * count)))
        winners = ranked[:n_win]
        # 只剩两个岛时不允许"淘汰"（只缩减）：那不是"缩减效果差的种群"，而是把探索
        # 直接掐死。实测在 2 岛配置下无条件淘汰会让完整臂反而输给 equal 臂。
        can_kill = count >= 3
        losers = [
            island
            for island in ranked[-n_lose:]
            if island.evals >= state.warmup_evals
        ]

        for island in winners:
            island.size = min(int(state.max_size), island.size + 1)
        for island in losers:
            if can_kill and island.size <= state.min_size:
                island.size = 0
                island.alive = False
                continue
            island.size = max(int(state.min_size), int(math.ceil(island.size * state.shrink)))
        _refill(ranked, int(state.slots), state)


@SIZING_POLICIES("halving")
class HalvingSizing(SizingPolicy):
    """每轮砍掉排名后一半的岛，把槽位全部给幸存者（激进的 racing，消融用）。"""

    name = "halving"

    def rebalance(self, islands: Sequence[Island], state: SizingState) -> None:
        alive = _alive(islands)
        if len(alive) < 3:
            return
        ranked = sorted(alive, key=lambda island: (island.best_cost, island.pi))
        keep = max(1, len(ranked) // 2)
        for island in ranked[keep:]:
            island.size = 0
            island.alive = False
        survivors = ranked[:keep]
        for island in survivors:
            island.size = min(int(state.max_size), int(state.initial_size))
        _refill(survivors, int(state.slots), state)


# --------------------------------------------------------------------------- #
# 主算法
# --------------------------------------------------------------------------- #
@SEARCHERS(
    "block_islands",
    doc="块序种群（岛模型）：块序并行 + 层内变异 + 方向解析 + 自适应规模",
)
class BlockIslandSearch(SearchAlgorithm):
    """块序种群 + 层内个体变异 + 自适应规模。

    参数
    ----------
    mutator:
        :data:`BLOCK_MUTATORS` 里的名字（默认 ``mixed``）。个体变异策略。
    orientation:
        :data:`ORIENTATION_SOLVERS` 里的名字（默认 ``exact``）。块方向求解。
    acceptance:
        :data:`ACCEPTANCE_RULES` 里的名字（默认 ``elitist``）。
    sizing:
        :data:`SIZING_POLICIES` 里的名字（默认 ``racing``）。
    initial_size, min_size, max_size:
        每岛初始 / 最小 / 最大个体数。
    max_islands:
        同时存活的岛数上限（也是 ``Π`` 的采样上限）。
    pi_mode:
        ``"proxy"``（默认，按接缝代理给全部块序打分，取前 ``max_islands`` 个）、
        ``"all"``（全部块序，仍受 ``max_islands`` 限制）、``"single"``（只留恒等块序，
        用于消融"块序多样性"的贡献）。
    block_selection:
        变异选块的权重：``"size"``（默认，块越大越可能被选）、``"uniform"``、
        ``"proxy_internal"``（按代理块内路径代价加权）。
    explore_ratio:
        探索阶段占评估预算的比例（超过后进入开发阶段，规模策略开始生效）。
    adapt_every, orient_every, birth_every, revive_every:
        规模调度 / 方向通道 / 出生 / 复活的周期（单位：代）。
    warmup_evals:
        保护期：累计尝试不足此数的岛不允许被缩减。
    warmup_generations:
        保护期：前若干代不做任何缩减。
    birth, revive:
        是否允许"死岛腾出的槽位孕育新块序"、"复活此前被淘汰的最优块序"。
    stop_after_stall:
        连续多少代没有任何改进就提前结束。
    max_generations:
        代数硬上限（时间预算下防止无界运行）。

    记账
    ----
    所有候选都经 ``objective(flat)`` 打分；初始化只花 ``岛数 × 初始规模`` 次评估
    （每个不同的 ``(π, inner)`` 一次），其余全部用于变异。``per_round`` 下自动降级为
    单岛（块序恒定），``meta.runtime.degraded_reason`` 记录原因。
    """

    name = "block_islands"

    def __init__(
        self,
        mutator: Any = "mixed",
        orientation: Any = "exact",
        acceptance: Any = "elitist",
        sizing: Any = "racing",
        *,
        initial_size: int = 2,
        min_size: int = 1,
        max_size: int = 8,
        max_islands: int = 12,
        evals_per_island: int = 200,
        pi_mode: str = "proxy",
        block_selection: str = "size",
        explore_ratio: float = 0.3,
        adapt_every: int = 1,
        orient_every: int = 5,
        birth_every: int = 5,
        revive_every: int = 20,
        warmup_evals: int = 8,
        warmup_generations: int = 2,
        birth: bool = True,
        revive: bool = True,
        stop_after_stall: int = 8,
        kick_on_stall: bool = True,
        max_kicks: int = 4,
        max_generations: int = 500,
        centroid_space: str = "tcp",
    ) -> None:
        if pi_mode not in ("proxy", "all", "single"):
            raise ValueError("pi_mode must be 'proxy' / 'all' / 'single'")
        if block_selection not in ("size", "uniform", "proxy_internal"):
            raise ValueError("block_selection must be 'size' / 'uniform' / 'proxy_internal'")
        if centroid_space not in ("tcp", "part"):
            raise ValueError("centroid_space must be 'tcp' or 'part'")
        self.mutator_spec = mutator
        self.orientation_spec = orientation
        self.acceptance_spec = acceptance
        self.sizing_spec = sizing
        self.mutator: BlockMutator = BLOCK_MUTATORS.build(mutator)
        self.orientation: OrientationSolver = ORIENTATION_SOLVERS.build(orientation)
        self.acceptance: AcceptanceRule = ACCEPTANCE_RULES.build(acceptance)
        self.sizing: SizingPolicy = SIZING_POLICIES.build(sizing)
        self.initial_size = max(1, int(initial_size))
        self.min_size = max(1, int(min_size))
        self.max_size = max(self.min_size, int(max_size))
        self.max_islands = max(1, int(max_islands))
        self.evals_per_island = max(0, int(evals_per_island))
        self.pi_mode = pi_mode
        self.block_selection = block_selection
        self.explore_ratio = float(min(max(explore_ratio, 0.0), 1.0))
        self.adapt_every = max(1, int(adapt_every))
        self.orient_every = max(0, int(orient_every))
        self.birth_every = max(1, int(birth_every))
        self.revive_every = max(1, int(revive_every))
        self.warmup_evals = max(0, int(warmup_evals))
        self.warmup_generations = max(0, int(warmup_generations))
        self.birth_enabled = bool(birth)
        self.revive_enabled = bool(revive)
        self.stop_after_stall = max(1, int(stop_after_stall))
        self.kick_on_stall = bool(kick_on_stall)
        self.max_kicks = max(0, int(max_kicks))
        self.max_generations = max(1, int(max_generations))
        self.centroid_space = centroid_space

        self._islands: List[Island] = []
        self._archive: Dict[Tuple[int, ...], Tuple[float, Genome]] = {}
        self._runtime: Dict[str, Any] = {}

    # ------------------------------------------------------------------ 构造
    @staticmethod
    def _proxy_path(structure: BlockStructure, sequence: Sequence[int]) -> float:
        """块内代理路径代价（零件对矩阵）。"""
        pair = structure.pair_cost
        rows = [structure.row_of(int(pid)) for pid in sequence]
        return float(sum(float(pair[a, b]) for a, b in zip(rows[:-1], rows[1:])))

    def _initial_order(self, structure: BlockStructure, block: int) -> Tuple[int, ...]:
        """块内初始顺序：最近邻 + 代理 or-opt(1)，不花任何评估。"""
        parts = list(structure.blocks[block])
        rows = list(structure.rows_of_block[block])
        n = len(parts)
        if n <= 1:
            return tuple(parts)
        pair = structure.pair_cost
        internal = np.array(pair[np.ix_(rows, rows)], dtype=float)
        np.fill_diagonal(internal, np.inf)
        first = int(np.argmin(internal.min(axis=1)))
        order = [first]
        remaining = [i for i in range(n) if i != first]
        while remaining:
            last = rows[order[-1]]
            nxt = min(remaining, key=lambda i: float(pair[last, rows[i]]))
            order.append(int(nxt))
            remaining.remove(int(nxt))
        sequence = [parts[i] for i in order]
        for _ in range(2):
            base = self._proxy_path(structure, sequence)
            best_move: Optional[List[int]] = None
            best_cost = base
            for i in range(n):
                for j in range(n):
                    if i == j:
                        continue
                    trial = list(sequence)
                    trial.insert(j, trial.pop(i))
                    if trial == sequence:
                        continue
                    cost = self._proxy_path(structure, trial)
                    if cost < best_cost - _EPS:
                        best_cost, best_move = cost, trial
            if best_move is None:
                break
            sequence = best_move
        return tuple(int(pid) for pid in sequence)

    def _pi_candidates(self, structure: BlockStructure, regime: CostRegime) -> List[Tuple[int, ...]]:
        """块序候选：全枚举 → 代理打分 → 排序（``max_islands`` 在上层截断）。"""
        K = structure.n_blocks
        if K <= 1:
            return [tuple(range(K))]
        candidates: List[Tuple[int, ...]] = []
        reversal_invariant = regime is CostRegime.NO_HOME and K >= 3
        for tail in itertools.permutations(range(1, K)):
            order = (0, *tail)
            if reversal_invariant and order[1] > order[-1]:
                continue
            candidates.append(order)
        if self.pi_mode == "single":
            return [tuple(range(K))]
        if self.pi_mode == "all":
            return candidates
        seam: Dict[Tuple[int, int], float] = {}
        for a in range(K):
            for b in range(K):
                if a == b:
                    continue
                rows_a = np.asarray(structure.rows_of_block[a], dtype=int)
                rows_b = np.asarray(structure.rows_of_block[b], dtype=int)
                seam[(a, b)] = float(structure.pair_cost[np.ix_(rows_a, rows_b)].min())
        identity = tuple(range(K))
        scored = sorted(
            candidates,
            key=lambda order: (
                sum(seam[(order[k], order[k + 1])] for k in range(K - 1)),
                order,
            ),
        )
        if identity not in scored:
            scored.append(identity)
        return scored

    def _block_weights(self, structure: BlockStructure, genome: Genome) -> Optional[np.ndarray]:
        """变异选块的权重。"""
        K = structure.n_blocks
        sizes = np.asarray([len(block) for block in structure.blocks], dtype=float)
        uniform = np.full(K, 1.0 / K)
        if self.block_selection == "uniform":
            return uniform
        if self.block_selection == "proxy_internal":
            proxy = np.asarray(
                [max(self._proxy_path(structure, genome.inner[b]), 1e-9) for b in range(K)],
                dtype=float,
            )
            proxy = proxy / proxy.sum()
            return 0.5 * proxy + 0.5 * uniform
        weighted = sizes / sizes.sum() if sizes.sum() > 0 else uniform
        return 0.5 * weighted + 0.5 * uniform

    def _remaining(self, objective: Objective) -> Optional[int]:
        budget = objective.budget
        if budget is None or budget.max_evaluations is None:
            return None
        return max(0, int(budget.max_evaluations) - int(objective.n_evaluations))

    def _phase(self, objective: Objective, generation: int) -> str:
        remaining = self._remaining(objective)
        if remaining is None:
            return "explore" if generation < max(1, int(20 * self.explore_ratio)) else "exploit"
        budget = objective.budget
        assert budget is not None and budget.max_evaluations is not None
        limit = self.explore_ratio * float(budget.max_evaluations)
        return "explore" if float(objective.n_evaluations) < limit else "exploit"

    # ------------------------------------------------------------------ 主循环
    def _run(self, instance: Instance, objective: Objective, rng: np.random.Generator) -> None:
        self._islands = []
        self._archive = {}
        self._runtime = {"generations": 0, "orientation_steps": 0, "births": 0, "revivals": 0}

        if instance.n_parts < 2:
            return
        evaluator = objective.evaluator
        clusterer = evaluator.clusterer
        if not getattr(clusterer, "uses_permutation", True):
            raise ValueError(
                "block_islands needs a clusterer that uses the permutation; "
                f"'{getattr(clusterer, 'name', type(clusterer).__name__)}' ignores it, "
                "which would make the objective constant. Use 'sequential' or "
                "'cluster_blocks'."
            )
        regime = evaluator.regime
        blocks = tuple(
            tuple(int(pid) for pid in segment)
            for segment in clusterer.partition(instance).segments
            if len(segment) > 0
        )
        if not blocks:
            return
        if regime is CostRegime.NO_HOME and len(blocks) != instance.n_groups:
            raise ValueError(
                "no_home needs one segment per cup group (a bijection), got "
                f"{len(blocks)} segments for {instance.n_groups} groups"
            )
        structure = build_block_structure(
            instance,
            evaluator.cost_model,
            blocks,
            tables=evaluator.tables,
            centroid_space=self.centroid_space,
        )
        base_genome = Genome(tuple(self._initial_order(structure, b) for b in range(len(blocks))))

        degraded: Optional[str] = None
        island_cap = self.max_islands
        if regime is CostRegime.PER_ROUND:
            island_cap = 1
            degraded = (
                "per_round: block order does not change the objective (each round "
                "returns home), so the island layer is disabled and only intra-block "
                "search runs"
            )
        home_costs = self._home_costs(instance, evaluator, regime)
        remaining = self._remaining(objective)

        candidates = self._pi_candidates(structure, regime)
        if remaining is not None and self.evals_per_island > 0:
            # 预算越少，并行的岛越少：否则每个岛只摊到十几次评估，等于谁都没搜索。
            island_cap = min(
                island_cap, max(2, int(remaining // self.evals_per_island))
            )
        candidates = candidates[: island_cap]

        # ---- 预算感知的初始规模：25 次评估也必须收敛 ----
        if remaining is not None:
            candidates = candidates[: max(1, min(len(candidates), remaining // 4))]
        initial_size = self.initial_size
        if remaining is not None:
            # 目标：把预算摊到至少 ~8 代，否则"两阶段 + 规模缩减"根本来不及发生；
            # 同时不超过 max_size 的一半，给"赢家长大"留出空间（否则 racing 与
            # equal 会给出完全一样的结果，规模自适应就成了摆设）。
            cap = max(self.min_size, self.max_size // 2)
            initial_size = max(
                self.min_size,
                min(cap, int(remaining // max(1, 8 * len(candidates)))),
            )

        for index, pi in enumerate(candidates):
            island = Island(
                pi=tuple(int(b) for b in pi),
                size=initial_size,
                rng=np.random.default_rng(int(rng.integers(0, 2**31 - 1))),
            )
            self._seed_island(island, base_genome, structure, objective)
            self._islands.append(island)
        slots = sum(island.size for island in self._islands)

        self._runtime.update(
            {
                "n_blocks": len(blocks),
                "n_pi_candidates": len(candidates),
                "initial_size": initial_size,
                "slots": slots,
                "degraded_reason": degraded,
                "regime": regime.value,
            }
        )
        if not self._islands:
            return

        state = SizingState(
            initial_size=initial_size,
            min_size=self.min_size,
            max_size=self.max_size,
            warmup_evals=self.warmup_evals,
            slots=slots,
        )
        acceptance_ctx = AcceptanceContext(rng=rng)

        # ---- 代数循环 ----
        stall = 0
        kicks = 0
        for generation in range(1, self.max_generations + 1):
            self._runtime["generations"] = generation
            phase = self._phase(objective, generation)
            state.phase = phase
            state.generation = generation
            acceptance_ctx.temperature = (
                0.02 * self._reference_cost() if phase == "explore" else 0.002 * self._reference_cost()
            )

            improved_any = False
            for island in list(self._islands):
                if not island.alive or island.size < 1:
                    continue
                weights = self._block_weights(structure, island.best_genome or base_genome)
                ctx = MutationContext(
                    structure=structure,
                    rng=island.rng if island.rng is not None else rng,
                    phase=phase,
                    weights=weights,
                    strength=island.strength,
                )
                improved = self._improve_island(
                    island, objective, ctx, acceptance_ctx
                )
                improved_any = improved_any or improved
                island.stall = 0 if improved else island.stall + 1

            stall = 0 if improved_any else stall + 1

            if self.orient_every and generation % self.orient_every == 0:
                if regime is not CostRegime.PER_ROUND:
                    self._orientation_step(
                        objective, instance, blocks, structure, home_costs
                    )

            if generation % self.adapt_every == 0 and generation > self.warmup_generations:
                self.sizing.rebalance(self._islands, state)
                self._retire_dead()

            if self.birth_enabled and generation % self.birth_every == 0:
                self._maybe_birth(objective, structure, base_genome, rng)

            if self.revive_enabled and generation % self.revive_every == 0:
                self._maybe_revive(objective, structure)

            if not _alive(self._islands):
                break
            if stall >= self.stop_after_stall:
                # 不要因为"连续几代没有改进"就扔掉剩余预算：先踢一脚（用最优解重启
                # 该岛并做大幅扰动），实在踢不动再结束。
                if (
                    self.kick_on_stall
                    and kicks < self.max_kicks
                    and self._kick(objective, structure, base_genome, rng)
                ):
                    kicks += 1
                    stall = 0
                    continue
                break

    # ------------------------------------------------------------------ 组件
    def _reference_cost(self) -> float:
        """当前最优解的成本（用于 SA 温度的尺度）。"""
        best = min(
            (island.best_cost for island in self._islands if island.best_cost < math.inf),
            default=1.0,
        )
        return float(best) if math.isfinite(best) and best > 0 else 1.0

    def _home_costs(
        self, instance: Instance, evaluator: Any, regime: CostRegime
    ) -> Optional[np.ndarray]:
        """每个零件从 home 出发的最便宜进入代价（仅 ``continuous`` 用得上）。"""
        if regime is not CostRegime.CONTINUOUS:
            return None
        tables = evaluator.tables
        raw = np.asarray(
            evaluator.cost_model.step(
                tables.home_position, tables.home_yaw, tables.positions, tables.yaws
            ),
            dtype=float,
        )
        masked = np.where(tables.allowed, raw, np.inf)
        costs = masked.min(axis=1)
        return None if not np.isfinite(costs).all() else costs

    def _seed_island(
        self,
        island: Island,
        base_genome: Genome,
        structure: BlockStructure,
        objective: Objective,
    ) -> None:
        """初始化一个岛的个体：第 0 个用共享初始解，其余各做一次变异以产生多样性。"""
        island.members = [base_genome]
        island.costs = [float(objective(flatten(island.pi, base_genome)))]
        island.best_cost = island.costs[0]
        island.best_genome = base_genome
        island.evals = 1
        ctx = MutationContext(
            structure=structure,
            rng=island.rng if island.rng is not None else np.random.default_rng(0),
            phase="explore",
            weights=self._block_weights(structure, base_genome),
            strength=2.0,
        )
        guard = 0
        while len(island.members) < island.size and guard < 8 * island.size:
            guard += 1
            candidate = self.mutator.propose(island.members[-1], ctx)
            if candidate is None or candidate == island.members[-1]:
                continue
            cost = float(objective(flatten(island.pi, candidate)))
            island.members.append(candidate)
            island.costs.append(cost)
            island.evals += 1
            if cost < island.best_cost - _EPS:
                island.best_cost = cost
                island.best_genome = candidate
        island.size = len(island.members)

    def _improve_island(
        self,
        island: Island,
        objective: Objective,
        ctx: MutationContext,
        acceptance_ctx: AcceptanceContext,
    ) -> bool:
        """一个岛跑一代：每个个体出 1 个变异子代。返回本代是否有改进。"""
        self._sync_population(island, objective, ctx)
        improved = False
        wins = 0
        for index in range(min(island.size, len(island.members))):
            parent = island.members[index]
            current = island.costs[index]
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

    def _kick(
        self,
        objective: Objective,
        structure: BlockStructure,
        base_genome: Genome,
        rng: np.random.Generator,
    ) -> bool:
        """停滞时踢一脚：用全局最优解做大幅扰动，重启表现最差的存活岛。

        没有这一步，``stop_after_stall`` 会把剩余预算整块扔掉（实测单岛臂只用掉
        52/400 次评估），消融之间就不可比了。
        """
        alive = _alive(self._islands)
        if not alive:
            return False
        target = min(alive, key=lambda island: island.best_cost)
        seed_genome = target.best_genome or base_genome
        ctx = MutationContext(
            structure=structure,
            rng=rng,
            phase="explore",
            weights=self._block_weights(structure, seed_genome),
            strength=4.0,
        )
        members: List[Genome] = []
        costs: List[float] = []
        for _ in range(max(self.min_size, int(target.size), 1)):
            candidate = seed_genome
            for _ in range(4):
                mutated = self.mutator.propose(candidate, ctx)
                if mutated is not None and mutated != candidate:
                    candidate = mutated
            cost = float(objective(flatten(target.pi, candidate)))
            members.append(candidate)
            costs.append(cost)
        target.members = members
        target.costs = costs
        best = int(np.argmin(costs))
        if costs[best] < target.best_cost - _EPS:
            target.best_cost = costs[best]
            target.best_genome = members[best]
        target.stall = 0
        self._runtime["kicks"] = int(self._runtime.get("kicks", 0)) + 1
        return True

    def _sync_population(
        self, island: Island, objective: Objective, ctx: MutationContext
    ) -> None:
        """让个体数与 ``island.size`` 对齐：缩减时丢最差的，扩张时用最优解的变异副本补。

        规模调度只改 ``size``；若不在这里对齐，扩张出来的槽位永远不会被用到（
        ``_improve_island`` 按 ``min(size, len(members))`` 迭代），"把资源给好岛"就
        成了一句空话。补进来的个体各花 1 次评估，与"规模 = 预算份额"的语义一致。
        """
        if not island.alive:
            return
        target = max(0, int(island.size))
        while len(island.members) > target:
            worst = island.worst_index()
            island.members.pop(worst)
            island.costs.pop(worst)
        if not island.members:
            return
        guard = 0
        while len(island.members) < target and guard < 4 * target + 4:
            guard += 1
            base = island.best_genome or island.members[0]
            child = self.mutator.propose(base, ctx)
            if child is None or child == base:
                child = base
            cost = float(objective(flatten(island.pi, child)))
            island.evals += 1
            island.members.append(child)
            island.costs.append(cost)
            if cost < island.best_cost - _EPS:
                island.best_cost = cost
                island.best_genome = child

    def _orientation_step(
        self,
        objective: Objective,
        instance: Instance,
        blocks: Sequence[Sequence[int]],
        structure: BlockStructure,
        home_costs: Optional[np.ndarray],
    ) -> None:
        """对每个岛用它自己最优解的真实位姿重建矩阵，再解析求最优块方向。"""
        if not objective.cache_enabled:
            return
        evaluator = objective.evaluator
        for island in _alive(self._islands):
            if island.best_genome is None:
                continue
            sequence = flatten(island.pi, island.best_genome)
            try:
                solution = objective.solution(sequence)
            except KeyError:  # pragma: no cover - 缓存被外部清空的防御分支
                continue
            if solution is None or not solution.feasible:
                continue
            part_cups = {
                int(part): int(cup)
                for round_solution in solution.rounds
                for part, cup in zip(round_solution.part_ids, round_solution.cup_ids)
            }
            if len(part_cups) != instance.n_parts:
                continue
            try:
                local = build_block_structure(
                    instance,
                    evaluator.cost_model,
                    blocks,
                    tables=evaluator.tables,
                    part_cups=part_cups,
                    centroid_space=self.centroid_space,
                )
            except (ValueError, IndexError):
                continue
            bits = self.orientation.solve(
                local, island.pi, island.best_genome, home_costs=home_costs
            )
            self._runtime["orientation_checks"] = int(
                self._runtime.get("orientation_checks", 0)
            ) + 1
            if not any(bits):
                continue
            inner = list(island.best_genome.inner)
            for index, block in enumerate(island.pi):
                if bits[index]:
                    inner[int(block)] = tuple(inner[int(block)][::-1])
            candidate = Genome(tuple(inner))
            self._runtime["orientation_steps"] += 1
            cost = float(objective(flatten(island.pi, candidate)))
            island.evals += 1
            if cost < island.best_cost - _EPS:
                island.best_cost = cost
                island.best_genome = candidate
                worst = island.worst_index()
                if island.members:
                    island.members[worst] = candidate
                    island.costs[worst] = cost

    def _retire_dead(self) -> None:
        """把休眠岛的最优解转入档案（供复活用）。"""
        for island in self._islands:
            if island.alive or island.best_genome is None:
                continue
            key = island.pi
            previous = self._archive.get(key)
            if previous is None or island.best_cost < previous[0]:
                self._archive[key] = (island.best_cost, island.best_genome)

    def _maybe_birth(
        self,
        objective: Objective,
        structure: BlockStructure,
        base_genome: Genome,
        rng: np.random.Generator,
    ) -> None:
        """死岛腾出的槽位孕育新块序（π-move + 用父岛最优解播种）。"""
        alive = _alive(self._islands)
        if not alive or len(alive) >= self.max_islands:
            return
        used = {island.pi for island in alive} | set(self._archive)
        remaining_pi = [
            tuple(int(b) for b in pi)
            for pi in self._pi_candidates(structure, objective.evaluator.regime)
            if tuple(int(b) for b in pi) not in used
        ]
        if not remaining_pi:
            return
        parent = min(alive, key=lambda island: island.best_cost)
        if parent.best_genome is None:
            return
        pi = remaining_pi[int(rng.integers(len(remaining_pi)))]
        island = Island(
            pi=pi,
            size=max(self.min_size, self.initial_size // 2),
            rng=np.random.default_rng(int(rng.integers(0, 2**31 - 1))),
        )
        self._seed_island(island, parent.best_genome, structure, objective)
        self._islands.append(island)
        self._runtime["births"] += 1

    def _maybe_revive(
        self,
        objective: Objective,
        structure: BlockStructure,
    ) -> None:
        """复活档案里比当前最差存活岛更好的块序。"""
        if not self._archive or not _alive(self._islands):
            return
        alive = _alive(self._islands)
        worst = max(alive, key=lambda island: island.best_cost)
        best_pi, (best_cost, best_genome) = min(
            self._archive.items(), key=lambda item: item[1][0]
        )
        if best_cost >= worst.best_cost - _EPS:
            return
        for island in self._islands:
            if not island.alive and island.pi == best_pi:
                island.alive = True
                island.size = max(self.min_size, self.initial_size)
                island.best_cost = best_cost
                island.best_genome = best_genome
                island.members = [best_genome]
                island.costs = [best_cost]
                island.stall = 0
                self._archive.pop(best_pi, None)
                self._runtime["revivals"] += 1
                self._seed_island(island, best_genome, structure, objective)
                return

    # ------------------------------------------------------------------ 描述
    def describe(self) -> Dict[str, Any]:
        """参数 + 本次运行的岛状态（写入结果的 ``meta``）。"""
        data: Dict[str, Any] = {
            "name": self.name,
            "mutator": self.mutator_spec if isinstance(self.mutator_spec, str) else "custom",
            "orientation": self.orientation.name,
            "acceptance": self.acceptance.name,
            "sizing": self.sizing.name,
            "initial_size": self.initial_size,
            "min_size": self.min_size,
            "max_size": self.max_size,
            "max_islands": self.max_islands,
            "pi_mode": self.pi_mode,
            "block_selection": self.block_selection,
            "explore_ratio": self.explore_ratio,
            "orient_every": self.orient_every,
            "birth": self.birth_enabled,
            "revive": self.revive_enabled,
            "warmup_evals": self.warmup_evals,
        }
        if hasattr(self.mutator, "describe"):
            data["mutator_weights"] = self.mutator.describe()
        if self._runtime:
            alive = _alive(self._islands)
            best = min(
                (island.best_cost for island in self._islands if island.best_cost < math.inf),
                default=None,
            )
            data["runtime"] = {
                **{k: v for k, v in self._runtime.items() if k != "final"},
                "islands": [island.summary() for island in self._islands][: self.max_islands],
                "final": {
                    "alive": len(alive),
                    "dead": len(self._archive),
                    "best": None if best is None else float(best),
                },
            }
        return data
