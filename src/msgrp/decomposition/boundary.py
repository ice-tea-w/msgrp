"""阶段 1/2 之间的"接缝"结构：零件对代价矩阵、首尾端点指派、幂等解码器。

问题背景
--------
在 ``no_home`` 口径下，全部零件由一条连续轨迹一次性抓完，划分出的片段只是这条轨迹
上的几段。分解把"片段到吸盘组"的指派精确求解了，但**片段之间的衔接项**（接缝）在
分解目标里根本不存在——于是它占了真实目标与分解目标之间全部的差额。

这个模块提供把接缝"看得见"所需的三件东西：

1. :class:`BlockStructure`
   一张 ``(N, N)`` 的**零件对代价矩阵**：``pair[p, q]`` 是"零件 p 用自己片段所属组
   的吸盘、零件 q 用自己片段所属组的吸盘"时，两个 TCP 位姿之间的最小单步代价。
   它在实例/划分/组映射固定后是**静态的**，算一次即可复用（60 零件、5x12 吸盘约
   0.16 s）。

   注意两件事：

   * **必须组受限**。若让每个零件都能用工具上的全部吸盘，``min`` 会把几何"吃掉"
     （实测中位数从 200 降到 7.8），矩阵失去判别力。
   * 它**不是**可认证下界用的那张矩阵。下界要求对"任意组分配"都成立，因此必须用
     全吸盘松弛（见 :class:`msgrp.evaluation.bounds.NoHomeMstBound`）。两张矩阵
     用途不同，混用会让下界失效或让搜索失去判别力。

2. :func:`select_endpoints`
   用"互斥约束下的指派问题"为每个片段的头/尾各挑 ``u/2`` 个零件：
   ``min sum(A[p, 邻居] + gamma * attach[p])``，其中 ``A[p, B] = min_{q in B} pair[p, q]``。
   用 :func:`msgrp.decomposition.assignment.hungarian_assign` 求解，因此天然保证
   "同一个零件不会被两个方向同时选中"。

   **它精确求解的是什么**：给定 ``gamma``，它给出**互斥约束下使"各方向亲和度之和"
   最小**的端点指派。由此得到两条结论：

   * 两个方向的"最优零件"互不相同时（常见情形），每个方向都拿到自己的最优，于是
     每个接缝都取到其全局最优值；
   * 两个方向抢同一个零件时，指派把它判给"收益更大"的一侧，另一侧退到次优。此时的
     损失至多是"次优与最优之差"，而不是任意大。

   这是"一个零件只能待在一端"这一结构约束带来的必然代价，不是实现缺陷。
   ``gamma > 0`` 再叠加一层折中：用一点点接缝最优性换更小的内部代价（实测
   ``gamma = 0.1`` 在接缝仍最优的同时把 attach 降低约三分之一）。

3. :func:`decode`
   把结构化基因型 ``(块顺序, 块内顺序, 端点集合)`` 解成一条扁平排列。它是**幂等**的：
   端点集合只依赖"块与它的邻居"，与块内顺序无关，因此重复解码不会漂移。

   块 c 的 head 取朝前驱 pred 选出的 ``u/2`` 个，tail 取朝后继 succ 选出的 ``u/2``
   个。块顺序一变，pred/succ 就变，头尾零件的位置随之互换——这正是"聚类顺序改变时
   首尾零件需要换位置"的实现方式。

   首块没有 pred、末块没有 succ：``no_home`` 下两个端点自由，因此它们**不钉扎**。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.cost_models import CostModel
from ..core.instance import Instance
from ..core.types import CostRegime
from .assignment import PoseTables, build_pose_tables, hungarian_assign

__all__ = [
    "BlockStructure",
    "build_block_structure",
    "select_endpoints",
    "decode",
    "block_windows",
    "regime_is_single_pass",
]


@dataclass(frozen=True)
class BlockStructure:
    """片段划分上的静态接缝结构。

    属性
    ----------
    blocks:
        第 ``b`` 个片段的零件 id；顺序不重要（结构只关心集合）。
    rows_of_block:
        同一片段的**行下标**（``instance.part_index``），用于索引矩阵。
    pair_cost:
        ``(N, N)`` 组受限的零件对最小单步代价，按行下标索引。
    affinity:
        ``(N, K)``：``affinity[p_row, b] = min_{q in block b} pair_cost[p_row, q]``。
    attach:
        ``(N,)``：``min_{q in 同一片段, q != p} pair_cost[p_row, q]``，即"从 p 接回
        自己片段"的代价，用于衡量钉在端点的内部代价。
    """

    instance_name: str
    n_parts: int
    blocks: Tuple[Tuple[int, ...], ...]
    rows_of_block: Tuple[Tuple[int, ...], ...]
    labels: Dict[int, int]
    row_of_part: Dict[int, int]
    pair_cost: np.ndarray
    affinity: np.ndarray
    centroid_distance: np.ndarray
    attach: np.ndarray
    centers: np.ndarray
    nominal_groups: Tuple[int, ...]
    tcp_positions: Optional[np.ndarray] = None

    @property
    def n_blocks(self) -> int:
        """片段数量。"""
        return len(self.blocks)

    @property
    def sizes(self) -> Tuple[int, ...]:
        """各片段的零件数。"""
        return tuple(len(block) for block in self.blocks)

    def row_of(self, part_id: int) -> int:
        """零件 id 的矩阵行下标。"""
        return int(self.row_of_part[int(part_id)])

    def affinity_of(self, part_id: int, block: int) -> float:
        """``A[p, B] = min_{q in B} pair[p, q]``（"离对方最近的零件"）。"""
        return float(self.affinity[self.row_of(part_id), int(block)])

    def centroid_distance_of(self, part_id: int, block: int) -> float:
        """``p`` 到片段 ``B`` 的**簇心**的距离。

        有实现位姿时是 TCP 空间的真实质心距离；否则退化为零件空间的质心距离。
        与 :meth:`affinity_of` 的区别很重要：``affinity`` 问"离对方最近的那个零件
        多远"（会被对方任何一个贴近边界的零件带偏），而簇心距离问"离对方这一坨的
        重心多远"——后者对单个零件的位置噪声不敏感。
        """
        return float(self.centroid_distance[self.row_of(part_id), int(block)])

    def score_of(self, part_id: int, block: int, criterion: str = "centroid") -> float:
        """按指定判据给出 ``p`` 朝 ``block`` 方向的"边缘性"分数（越小越靠边）。"""
        if criterion == "centroid":
            return self.centroid_distance_of(part_id, block)
        if criterion == "min_affinity":
            return self.affinity_of(part_id, block)
        raise ValueError(
            f"unknown endpoint criterion '{criterion}'; "
            "allowed: centroid / min_affinity"
        )

    def attach_of(self, part_id: int) -> float:
        """``attach[p]``：从该零件接回自己片段的代价。"""
        return float(self.attach[self.row_of(part_id)])

    def steps_between(self, part_id: int, other_id: int) -> float:
        """两个零件之间的组受限最小单步代价。"""
        return float(self.pair_cost[self.row_of(part_id), self.row_of(other_id)])

    def describe(self) -> Dict[str, object]:
        """可序列化摘要（写入结果的 ``meta``）。"""
        return {
            "blocks": [list(block) for block in self.blocks],
            "sizes": list(self.sizes),
            "nominal_groups": list(self.nominal_groups),
            "centers": [[float(c[0]), float(c[1])] for c in self.centers],
        }


# --------------------------------------------------------------------------- #
# 结构构建
# --------------------------------------------------------------------------- #
def _nominal_groups(
    instance: Instance,
    blocks: Sequence[Sequence[int]],
    group_of_block: Optional[Sequence[int]],
) -> Tuple[int, ...]:
    """给每个片段指定一个"名义"吸盘组，仅用于构建静态矩阵。

    * 显式给出 ``group_of_block`` 时直接使用；
    * 片段数等于组数时按序号对应；
    * 否则按"片段重心到组中心"的最近关系贪心分配。

    名义映射只影响**代理几何的取值**，不决定最终解——真正的组指派仍由阶段 3 的
    Hungarian 精确求解。
    """
    if group_of_block is not None:
        groups = tuple(int(g) for g in group_of_block)
        if len(groups) != len(blocks):
            raise ValueError("group_of_block must have one entry per block")
        return groups
    if len(blocks) == instance.n_groups:
        return tuple(range(instance.n_groups))
    centers = np.array(
        [g.center if g.center else (0.0, 0.0) for g in instance.cup_groups], dtype=float
    )
    out: List[int] = []
    for block in blocks:
        rows = [instance.part_index(pid) for pid in block]
        centroid = instance.part_positions[rows][:, :2].mean(axis=0)
        out.append(int(np.argmin(np.linalg.norm(centers - centroid, axis=1))))
    return tuple(out)


def build_block_structure(
    instance: Instance,
    cost_model: CostModel,
    blocks: Sequence[Sequence[int]],
    *,
    tables: Optional[PoseTables] = None,
    group_of_block: Optional[Sequence[int]] = None,
    part_cups: Optional[Dict[int, int]] = None,
    centroid_space: str = "tcp",
) -> BlockStructure:
    """构建 :class:`BlockStructure`（零件对矩阵 + 亲和度 + attach）。

    两种矩阵口径，用途不同：

    ``part_cups=None``（默认）
        组受限的 **min 松弛**：每个零件可以任选自己片段的组内的吸盘。它是构建阶段的
        廉价代理，**但会系统性偏乐观**——实测它会把"埋在簇内部"的零件也判成"贴着
        邻居"。只适合在还没有任何解的时候做初始构造。

    ``part_cups={part_id: cup_id}``（**热启动**）
        每个零件固定使用当前最优解里实际分配到的吸盘，于是
        ``pair[p, q] = C(X_p, X_q)`` 是**两个真实 TCP 位姿之间的距离，没有任何松弛**。
        它才是"这个零件到底靠不靠边 / 换掉端点能省多少"的忠实度量。
        代价极低（``O(N^2)`` 一次向量化），因此可以每轮重建。

    ``centroid_space``：**"簇心"在哪个空间里算**。这一点对本问题的观感影响极大。

    ``"tcp"``（默认）
        簇心 = 该片段各零件**被抓住时的 TCP 位姿**的均值。它衡量"工具要跑到离对方
        多近"，与真正的代价同空间。但工具很大时，同一个零件的 TCP 会相对零件位置
        平移上百（本实例吸盘偏移 x∈[-160,160]、y∈[-120,200]，实测平移 ~200），
        于是"TCP 空间里最靠边"的零件在**零件空间**里可能排在很后面（实测有过
        rank 1 vs rank 10 的极端例子）。
    ``"part"``
        簇心 = 该片段各**零件位置**的均值。这就是人眼看图时的"边缘"，与图形一致；
        但它忽略吸盘补偿，代价会略差。
    """
    if centroid_space not in ("tcp", "part"):
        raise ValueError("centroid_space must be 'tcp' or 'part'")
    blocks = tuple(tuple(int(pid) for pid in block) for block in blocks)
    if not blocks:
        raise ValueError("blocks must not be empty")
    tables = tables or build_pose_tables(instance)
    n_parts = instance.n_parts
    n_blocks = len(blocks)
    nominal = _nominal_groups(instance, blocks, group_of_block)

    labels: Dict[int, int] = {}
    row_of_part: Dict[int, int] = {}
    rows_of_block: List[Tuple[int, ...]] = []
    for index, block in enumerate(blocks):
        rows = tuple(instance.part_index(pid) for pid in block)
        rows_of_block.append(rows)
        for pid, row in zip(block, rows):
            labels[pid] = index
            row_of_part[pid] = row

    cup_cols = []
    for index in range(n_blocks):
        group = instance.cup_groups[nominal[index]]
        cup_cols.append(
            np.asarray([instance.cup_index(cid) for cid in group.cup_ids], dtype=int)
        )

    pair = np.zeros((n_parts, n_parts))
    tcp_positions: Optional[np.ndarray] = None
    if part_cups is not None:
        # ---- 实现位姿矩阵（热启动）----
        # 每个零件固定使用它在当前最优解里**实际被分配到的那个吸盘**。于是
        # ``pair[p, q]`` 是 p、q 两个真实 TCP 位姿之间的距离，**不再有任何松弛**：
        # 它既能反映"这个零件到底靠不靠边"，也能反映"换掉端点零件到底省多少"。
        # 代价：``O(N^2)`` 次向量化求值（60 零件约 1 ms），可以每轮重建。
        col_of_row = np.full(n_parts, -1, dtype=int)
        for part_id, cup_id in part_cups.items():
            row = instance.part_index(int(part_id))
            col_of_row[row] = instance.cup_index(int(cup_id))
        if (col_of_row < 0).any():
            missing = [
                instance.parts[row].id for row in np.nonzero(col_of_row < 0)[0]
            ]
            raise ValueError(
                f"part_cups does not cover every part (missing: {missing[:5]}...)"
            )
        rows_all = np.arange(n_parts, dtype=int)
        pos = tables.positions[rows_all, col_of_row]
        yaw = tables.yaws[rows_all, col_of_row]
        tcp_positions = pos
        pair = np.asarray(
            cost_model.step(
                pos[:, None, :], yaw[:, None], pos[None, :, :], yaw[None, :]
            ),
            dtype=float,
        )
        np.fill_diagonal(pair, 0.0)
    else:
        # ---- 组受限的 min 松弛（无需热启动）----
        for a in range(n_blocks):
            rows_a = np.asarray(rows_of_block[a], dtype=int)
            cols_a = cup_cols[a]
            pos_a = tables.positions[np.ix_(rows_a, cols_a)]
            yaw_a = tables.yaws[np.ix_(rows_a, cols_a)]
            allow_a = tables.allowed[np.ix_(rows_a, cols_a)]
            for b in range(n_blocks):
                rows_b = np.asarray(rows_of_block[b], dtype=int)
                cols_b = cup_cols[b]
                pos_b = tables.positions[np.ix_(rows_b, cols_b)]
                yaw_b = tables.yaws[np.ix_(rows_b, cols_b)]
                allow_b = tables.allowed[np.ix_(rows_b, cols_b)]
                steps = np.asarray(
                    cost_model.step(
                        pos_a[:, None, :, None, :],
                        yaw_a[:, None, :, None],
                        pos_b[None, :, None, :, :],
                        yaw_b[None, :, None, :],
                    ),
                    dtype=float,
                )
                valid = allow_a[:, None, :, None] & allow_b[None, :, None, :]
                if not valid.any():
                    raise ValueError(
                        f"blocks {a} and {b} share no feasible (part, cup) pair; "
                        "check instance.feasible_mask"
                    )
                pair[np.ix_(rows_a, rows_b)] = np.where(valid, steps, np.inf).min(
                    axis=(2, 3)
                )

    attach = np.full(n_parts, np.inf)
    for rows in rows_of_block:
        if len(rows) <= 1:
            attach[list(rows)] = 0.0
            continue
        idx = np.asarray(rows, dtype=int)
        block_pairs = pair[np.ix_(idx, idx)].copy()
        np.fill_diagonal(block_pairs, np.inf)
        attach[idx] = block_pairs.min(axis=1)
    attach = np.where(np.isfinite(attach), attach, 0.0)

    affinity = np.full((n_parts, n_blocks), np.inf)
    for b, rows in enumerate(rows_of_block):
        idx = np.asarray(rows, dtype=int)
        affinity[:, b] = pair[:, idx].min(axis=1)
        affinity[idx, b] = np.inf  # 自己所在片段不参与"边缘性"判断

    # ---- 到各片段"簇心"的距离（每个零件 vs 每个簇）----
    # 有实现位姿时用 TCP 空间的真实质心；否则用零件空间的质心。
    # 与 `affinity`（min over 对方零件）相比，它对"对方某一个零件刚好贴近边界"这种
    # 偶然情况不敏感，衡量的是"离对方那一坨的重心有多远"。
    centroid_distance = np.full((n_parts, n_blocks), np.inf)
    for b, rows in enumerate(rows_of_block):
        idx = np.asarray(rows, dtype=int)
        if tcp_positions is not None and centroid_space == "tcp":
            points = tcp_positions
            centroid = points[idx].mean(axis=0)
            centroid_distance[:, b] = np.linalg.norm(points - centroid, axis=1)
        else:
            planar = instance.part_positions[:, :2]
            centroid = planar[idx].mean(axis=0)
            centroid_distance[:, b] = np.linalg.norm(planar - centroid, axis=1)
        centroid_distance[idx, b] = np.inf

    centers = np.array(
        [
            instance.part_positions[np.asarray(rows, dtype=int)][:, :2].mean(axis=0)
            for rows in rows_of_block
        ],
        dtype=float,
    )
    structure = BlockStructure(
        instance_name=instance.name,
        n_parts=n_parts,
        blocks=blocks,
        rows_of_block=tuple(rows_of_block),
        labels=labels,
        row_of_part=row_of_part,
        pair_cost=pair,
        affinity=affinity,
        centroid_distance=centroid_distance,
        attach=attach,
        centers=centers,
        nominal_groups=nominal,
        tcp_positions=tcp_positions,
    )
    return structure


# --------------------------------------------------------------------------- #
# 端点指派
# --------------------------------------------------------------------------- #
def select_endpoints(
    structure: BlockStructure,
    block_order: Sequence[int],
    u2: int,
    *,
    gamma: float = 0.1,
    criterion: str = "centroid",
) -> Dict[int, Tuple[Tuple[int, ...], Tuple[int, ...]]]:
    """为每个片段的头/尾各选 ``u2`` 个端点零件（互斥，指派问题精确解）。

    返回 ``{块下标: (head 零件 id 元组, tail 零件 id 元组)}``：

    * ``head`` 按"朝前驱的分数"升序——**最靠前的排在最前**，它才是真正贴着接缝的那个；
    * ``tail`` 按"朝后继的分数"升序后**倒序**——最靠近后继的排在最后。

    ``criterion`` 决定"朝某个邻居的分数"怎么算：

    * ``"centroid"``（默认）——``p`` 到**邻居片段簇心**的距离。簇心是该片段所有零件
      位姿的质心（有实现位姿时用 TCP 空间，否则用零件空间）。它对"对方某个零件刚好
      擦到边界"这种偶然情况不敏感，衡量的是"离对方那一坨的重心有多远"。
    * ``"min_affinity"``——``min over q in B of pair[p, q]``，即"离对方最近的那个零件
      多远"。

    片段太小、或某个方向没有可行配对时退化为不钉扎（返回空元组），而不是抛异常。
    """
    order = [int(b) for b in block_order]
    u2 = int(u2)
    if u2 < 1 or len(order) < 2:
        return {b: ((), ()) for b in order}
    if criterion not in ("centroid", "min_affinity"):
        raise ValueError(
            f"unknown endpoint criterion '{criterion}'; "
            "allowed: centroid / min_affinity"
        )

    out: Dict[int, Tuple[Tuple[int, ...], Tuple[int, ...]]] = {}
    for position, block in enumerate(order):
        pred = order[position - 1] if position > 0 else None
        succ = order[position + 1] if position + 1 < len(order) else None
        rows = np.asarray(structure.rows_of_block[block], dtype=int)
        parts = list(structure.blocks[block])
        slots = min(u2, max(0, (len(rows) - 1) // 2))
        if slots < 1 or (pred is None and succ is None):
            out[block] = ((), ())
            continue

        score_rows: List[np.ndarray] = []
        owner: List[str] = []
        for name, neighbour in (("head", pred), ("tail", succ)):
            if neighbour is None:
                continue
            base = (
                structure.centroid_distance[rows, neighbour]
                if criterion == "centroid"
                else structure.affinity[rows, neighbour]
            )
            score = base + gamma * structure.attach[rows]
            for _ in range(slots):
                score_rows.append(score)
                owner.append(name)
        if not score_rows:
            out[block] = ((), ())
            continue

        result = hungarian_assign(np.vstack(score_rows))
        if not result.feasible:
            out[block] = ((), ())
            continue

        heads: List[int] = []
        tails: List[int] = []
        for row, col in result.pairs():
            part_id = int(parts[int(col)])
            (heads if owner[int(row)] == "head" else tails).append(part_id)
        if pred is not None:
            heads.sort(key=lambda pid: structure.score_of(pid, pred, criterion))
        if succ is not None:
            tails.sort(
                key=lambda pid: structure.score_of(pid, succ, criterion), reverse=True
            )
        out[block] = (tuple(heads), tuple(tails))
    return out


# --------------------------------------------------------------------------- #
# 解码与窗口
# --------------------------------------------------------------------------- #
def decode(
    structure: BlockStructure,
    block_order: Sequence[int],
    inner: Dict[int, Sequence[int]],
    endpoints: Dict[int, Tuple[Sequence[int], Sequence[int]]],
) -> Tuple[int, ...]:
    """结构化基因型 -> 扁平零件排列（**幂等**）。

    片段内被钉扎的零件放到两端，其余零件保持 ``inner[block]`` 里的相对顺序。
    因为"哪些零件被钉扎"只取决于块与它的两个邻居，与块内顺序无关，所以对结果再
    解码一次不会变化——这一点由 ``tests/test_boundary_encoding.py`` 断言。
    """
    flat: List[int] = []
    for block in block_order:
        head, tail = endpoints.get(block, ((), ()))
        pinned = set(int(p) for p in head) | set(int(p) for p in tail)
        middle = [int(p) for p in inner.get(block, ()) if int(p) not in pinned]
        flat.extend(int(p) for p in head)
        flat.extend(middle)
        flat.extend(int(p) for p in tail)
    return tuple(flat)


def block_windows(
    order_of_block: Dict[int, Sequence[int]], window: int
) -> Dict[int, Tuple[Tuple[int, ...], Tuple[int, ...]]]:
    """把已解码的块内顺序切成"首窗口 / 尾窗口"。

    返回 ``{块下标: (首窗口位置下标, 尾窗口位置下标)}``，供邻域动作在其中做
    "换人 / 换序"。位置下标作用于该片段当前的访问顺序。
    """
    width = max(0, int(window))
    out: Dict[int, Tuple[Tuple[int, ...], Tuple[int, ...]]] = {}
    for block, sequence in order_of_block.items():
        length = len(sequence)
        if width == 0 or length == 0:
            out[block] = ((), ())
            continue
        width_eff = min(width, length)
        out[block] = (
            tuple(range(0, width_eff)),
            tuple(range(length - width_eff, length)),
        )
    return out


def regime_is_single_pass(regime: "CostRegime | str | None") -> bool:
    """该口径是否为"一次性抓取、无复位点"。"""
    if regime is None:
        return False
    return CostRegime.from_value(regime) is CostRegime.NO_HOME
