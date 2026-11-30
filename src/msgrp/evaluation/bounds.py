"""MSGRP 目标函数的可认证下界。

下界正是把启发式结果转变为*可认证*结果的关键：评审真正想看的是那句结论——
"当前最优 = Z，可认证间隙 <= (Z - LB) / LB"。这里实现了两个下界，二者对于
**给定的轮次划分**（若同时给出轮次到吸盘组的映射，则对该映射）都有效，因此既可
用于单个候选方案，也可用作全局下界。

``trivial``
    对每一轮，取最便宜的进入加上最便宜的退出，中间的运动记为 0。下界很弱，但
    计算免费。
``mst_relaxation``
    对每一轮，在轮内零件上构造完全图，两个零件之间的边权取**所有允许吸盘对**上
    TCP 单步代价的最小值，然后用
    ``MST(parts) + cheapest entry + cheapest exit`` 给出该轮的界。

    *有效性。* 一个可行的轮次是经过 ``home`` 与轮内零件的回路。从该回路中删除
    ``home``，剩下的是轮内零件上的一条哈密顿路径，其权重不小于零件图的 MST 权重；
    被删除的两条边分别是从 ``home`` 进入第一个零件的进入边和从最后一个零件返回
    ``home`` 的退出边，它们的代价分别不小于在所有零件与吸盘上取最小的进入代价与
    退出代价。除此之外，吸盘的单射（互斥）约束被丢弃，于是每个零件都可以独立地
    使用对它最优的吸盘。三步都是单调松弛，因此对轮次划分的**每一种**可行完成方式
    都有 ``bound <= true round cost``。

扩展点：更强的下界（分配松弛、1-tree、对吸盘约束做拉格朗日松弛）只需实现
:class:`LowerBound` 并注册即可——参见 ``docs/extension_points.md``。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.cost_models import CostModel
from ..core.instance import Instance
from ..core.registry import Registry
from ..core.types import CostRegime
from ..decomposition.assignment import PoseTables, build_pose_tables
from .common import as_partition

__all__ = [
    "BoundResult",
    "LowerBound",
    "TrivialBound",
    "MstRelaxationBound",
    "NoHomeMstBound",
    "LOWER_BOUNDS",
    "mst_weight",
]


@dataclass
class BoundResult:
    """一个可认证下界及其逐轮分解结果。"""

    value: float
    method: str
    per_round: Tuple[float, ...] = ()
    valid: bool = True
    notes: Dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:  # pragma: no cover - 仅用于展示
        return f"BoundResult(value={self.value:.4f}, method={self.method!r}, valid={self.valid})"


def mst_weight(weights: np.ndarray) -> float:
    """稠密对称权重矩阵的 MST 权重（Prim 算法，``O(n^2)``）。

    ``+inf`` 项会被忽略，除非它们使图不连通——此时结果取 ``+inf``。
    """
    matrix = np.asarray(weights, dtype=float)
    n = matrix.shape[0]
    if n <= 1:
        return 0.0
    in_tree = np.zeros(n, dtype=bool)
    best = matrix[0].copy()
    in_tree[0] = True
    total = 0.0
    for _ in range(n - 1):
        candidates = np.where(in_tree, np.inf, best)
        node = int(np.argmin(candidates))
        edge = float(candidates[node])
        if not np.isfinite(edge):
            return float("inf")
        total += edge
        in_tree[node] = True
        best = np.minimum(best, matrix[node])
    return total


class LowerBound(ABC):
    """可认证下界的接口。"""

    name: ClassVar[str] = "bound"

    @abstractmethod
    def compute(
        self,
        instance: Instance,
        cost_model: CostModel,
        partition,
        *,
        group_ids: Optional[Sequence[int]] = None,
        tables: Optional[PoseTables] = None,
        regime: Optional["CostRegime | str"] = None,
    ) -> BoundResult:
        """对 ``partition`` 的最优完成方式给出下界。

        参数
        ----------
        partition:
            一个 :class:`~msgrp.decomposition.interfaces.PartitionResult`，或用
            零件序列构成的普通序列表示的轮次划分。
        group_ids:
            可选的轮次到吸盘组映射。给出它会把下界限制为使用这些吸盘组的方案，
            从而使下界*更紧*，同时仍然有效。
            **不传时会自动采用 ``partition`` 自带的 ``PartitionResult.group_ids``**
            （若划分携带该字段）：直接把手上的方案划分传进来即可得到最紧的界，
            无需把映射再抄一遍参数。传 ``None`` 且划分也不带映射时，该轮对全部
            吸盘取最小——界更松但仍然有效。
        tables:
            可选、已构建好的位姿表（避免每次调用都重新构建）。
        regime:
            可选的成本口径。**必须传**才能让界与目标函数匹配：``no_home`` 下没有
            复位位，任何含有"进入/退出"项的下界都会失效（LB > OPT）。不传时按
            ``per_round`` 处理，因此只为后者提供界。
        """

    def describe(self) -> Dict[str, Any]:
        """可序列化的描述。"""
        return {"name": self.name}


#: 可认证下界的注册表。
LOWER_BOUNDS: Registry[LowerBound] = Registry("lower bound")


def _resolved_group_ids(
    result: Any, group_ids: Optional[Sequence[int]]
) -> Optional[Sequence[int]]:
    """确定该下界"针对哪些吸盘组"来条件化。

    优先级：**显式传入的 ``group_ids``** > **划分对象自带的
    ``PartitionResult.group_ids``** > ``None``（不限制，对该轮使用全部吸盘）。

    为什么要有这条回退：界对"轮次→吸盘组"映射条件化时更紧（该轮可用的吸盘子集
    更小，最小进入/退出/MST 都只在该子集上取），而调用方经常直接把手上的
    ``PartitionResult`` 传进来——此时它自带的映射理应被采用。早期版本忽略了这个
    字段，导致同一划分在"显式传 group_ids"与"依赖划分自带映射"两种调用下得到
    不同（前者更紧）的界，CLI 的 gap 因此被系统性放大。
    """
    if group_ids is not None:
        return group_ids
    return getattr(result, "group_ids", None)


def _home_bounds_allowed(regime: Optional["CostRegime | str"]) -> bool:
    """含"进入/退出"项的下界是否适用于该口径。

    只有 ``no_home`` 会让这两个项完全消失（两个端点自由），此时把
    ``最便宜进入 + 最便宜退出`` 加进去会把界推到真实代价之上——界随之失效。
    """
    if regime is None:
        return True
    return CostRegime.from_value(regime) is not CostRegime.NO_HOME


@LOWER_BOUNDS("trivial")
class TrivialBound(LowerBound):
    """各轮最便宜进入代价加最便宜退出代价之和。"""

    name = "trivial"

    def compute(
        self,
        instance: Instance,
        cost_model: CostModel,
        partition,
        *,
        group_ids: Optional[Sequence[int]] = None,
        tables: Optional[PoseTables] = None,
        regime: Optional["CostRegime | str"] = None,
    ) -> BoundResult:
        if not _home_bounds_allowed(regime):
            return BoundResult(
                float("-inf"),
                self.name,
                valid=False,
                notes={
                    "reason": "trivial bound needs home entry/exit costs; "
                    "it is not a lower bound under the no_home regime — "
                    "use 'no_home_mst' instead"
                },
            )
        result = as_partition(partition)
        segments = result.segments
        groups = _resolved_group_ids(result, group_ids)
        tables = tables or build_pose_tables(instance)
        per_round: List[float] = []
        for index, segment in enumerate(segments):
            if len(segment) == 0:
                per_round.append(0.0)
                continue
            cup_cols = _cup_columns(instance, groups, index)
            if len(segment) > len(cup_cols):
                return BoundResult(
                    float("inf"),
                    self.name,
                    valid=False,
                    notes={"reason": f"round {index} exceeds its cup capacity"},
                )
            positions = _round_positions(instance, tables, segment, cup_cols)
            yaws = _round_yaws(instance, tables, segment, cup_cols)
            allowed = tables.allowed[np.ix_([instance.part_index(p) for p in segment], cup_cols)]
            enter, exit_costs = _entry_exit_costs(
                cost_model, tables, positions, yaws, allowed
            )
            if not np.isfinite(enter).any() or not np.isfinite(exit_costs).any():
                return BoundResult(float("inf"), self.name, valid=False)
            per_round.append(float(enter.min() + exit_costs.min()))
        value = float(sum(per_round))
        return BoundResult(value, self.name, tuple(per_round), True)


@LOWER_BOUNDS("mst_relaxation")
class MstRelaxationBound(LowerBound):
    """在 ``{home} ∪ parts`` 上、以吸盘松弛边权构造的 MST（见模块 docstring）。"""

    name = "mst_relaxation"

    def compute(
        self,
        instance: Instance,
        cost_model: CostModel,
        partition,
        *,
        group_ids: Optional[Sequence[int]] = None,
        tables: Optional[PoseTables] = None,
        regime: Optional["CostRegime | str"] = None,
    ) -> BoundResult:
        if not _home_bounds_allowed(regime):
            return BoundResult(
                float("-inf"),
                self.name,
                valid=False,
                notes={
                    "reason": "mst_relaxation adds cheapest home entry/exit terms; "
                    "it is not a lower bound under the no_home regime — "
                    "use 'no_home_mst' instead"
                },
            )
        result = as_partition(partition)
        segments = result.segments
        groups = _resolved_group_ids(result, group_ids)
        tables = tables or build_pose_tables(instance)
        per_round: List[float] = []
        notes: Dict[str, Any] = {"rounds_with_relaxation": 0}

        for index, segment in enumerate(segments):
            if len(segment) == 0:
                per_round.append(0.0)
                continue
            cup_cols = _cup_columns(instance, groups, index)
            rows = [instance.part_index(pid) for pid in segment]
            if len(segment) > len(cup_cols):
                return BoundResult(
                    float("inf"),
                    self.name,
                    valid=False,
                    notes={"reason": f"round {index} exceeds its cup capacity"},
                )
            positions = tables.positions[np.ix_(rows, cup_cols)]
            yaws = tables.yaws[np.ix_(rows, cup_cols)]
            allowed = tables.allowed[np.ix_(rows, cup_cols)]
            n, m = positions.shape[0], positions.shape[1]
            if not allowed.any(axis=1).all():
                return BoundResult(float("inf"), self.name, valid=False)

            enter, exit_costs = _entry_exit_costs(
                cost_model, tables, positions, yaws, allowed
            )
            if not np.isfinite(enter).any() or not np.isfinite(exit_costs).any():
                return BoundResult(float("inf"), self.name, valid=False)

            # 仅在零件上取 MST：从可行轮次中删除 ``home`` 后，剩下的是一条经过
            # 轮内零件的哈密顿路径，其权重不小于 MST。被删除的两条边分别是进入边
            # 与退出边，它们由最便宜的进入代价与最便宜的退出代价给出界。
            size = n
            weights = np.full((size, size), np.inf)
            np.fill_diagonal(weights, 0.0)
            for i in range(n):
                for j in range(i + 1, n):
                    steps = np.asarray(
                        cost_model.step(
                            positions[i][:, None, :],
                            yaws[i][:, None],
                            positions[j][None, :, :],
                            yaws[j][None, :],
                        ),
                        dtype=float,
                    )
                    feasible_edges = allowed[i][:, None] & allowed[j][None, :]
                    if not feasible_edges.any():
                        weights[i, j] = weights[j, i] = float("inf")
                        continue
                    value = float(np.min(np.where(feasible_edges, steps, np.inf)))
                    weights[i, j] = weights[j, i] = value
            bound = mst_weight(weights) + float(enter.min()) + float(exit_costs.min())
            per_round.append(bound)
            if not np.isfinite(bound):
                notes["rounds_with_relaxation"] += 1

        value = float(sum(per_round))
        return BoundResult(value, self.name, tuple(per_round), True, notes)

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "relaxations": [
                "cup injectivity dropped",
                "cycle = path over parts + cheapest entry + cheapest exit",
            ],
        }


# --------------------------------------------------------------------------- #
# no_home 口径专用下界
# --------------------------------------------------------------------------- #
#: ``no_home`` 松弛零件对矩阵的记忆化（实例静态，构建一次约 0.1–1 s）。
_RELAXED_PAIR_CACHE: "OrderedDict[Tuple[Any, ...], Tuple[Any, np.ndarray]]" = OrderedDict()
_RELAXED_PAIR_CACHE_LIMIT = 8


def _cup_columns_per_part(
    instance: Instance, groups: Optional[Sequence[int]], segment_of_part: Sequence[int]
) -> List[Tuple[int, ...]]:
    """每个零件可用的吸盘下标；``groups`` 为空时给全部吸盘。"""
    if groups is None:
        all_cols = tuple(range(instance.n_cups))
        return [all_cols] * instance.n_parts
    cache: Dict[int, Tuple[int, ...]] = {}
    out: List[Tuple[int, ...]] = []
    for part_row in range(instance.n_parts):
        segment = segment_of_part[part_row]
        if segment not in cache:
            cache[segment] = tuple(
                int(c) for c in _cup_columns(instance, groups, segment)
            )
        out.append(cache[segment])
    return out


def _relaxed_pair_matrix(
    instance: Instance,
    cost_model: CostModel,
    tables: PoseTables,
    columns_per_part: Sequence[Sequence[int]],
) -> np.ndarray:
    """``w[i, j] = min over 允许吸盘对 of C(X_ia, X_jb)``（吸盘单射性被丢弃）。

    这是把"覆盖全部 ``(零件, 吸盘)`` 配对的路径"松弛为"零件上的哈密顿路径"时所用
    的边权，因此对任何完成方式都成立。结果按实例/代价模型/吸盘列集合记忆化。
    """
    key = (
        id(instance),
        repr(sorted(cost_model.describe().items(), key=lambda kv: kv[0])),
        tuple(tuple(int(c) for c in cols) for cols in columns_per_part),
    )
    hit = _RELAXED_PAIR_CACHE.get(key)
    if hit is not None and hit[0] is instance:
        _RELAXED_PAIR_CACHE.move_to_end(key)
        return hit[1]

    n = instance.n_parts
    matrix = np.full((n, n), np.inf)
    # 按"吸盘列集合"分组，使同一类零件对只需广播一次
    classes: Dict[Tuple[int, ...], List[int]] = {}
    for part_row, cols in enumerate(columns_per_part):
        classes.setdefault(tuple(int(c) for c in cols), []).append(part_row)

    for cols_a, rows_a in classes.items():
        a = np.asarray(rows_a, dtype=int)
        ca = np.asarray(cols_a, dtype=int)
        pos_a = tables.positions[np.ix_(a, ca)]
        yaw_a = tables.yaws[np.ix_(a, ca)]
        allowed_a = tables.allowed[np.ix_(a, ca)]
        for cols_b, rows_b in classes.items():
            b = np.asarray(rows_b, dtype=int)
            cb = np.asarray(cols_b, dtype=int)
            pos_b = tables.positions[np.ix_(b, cb)]
            yaw_b = tables.yaws[np.ix_(b, cb)]
            allowed_b = tables.allowed[np.ix_(b, cb)]
            steps = np.asarray(
                cost_model.step(
                    pos_a[:, None, :, None, :],
                    yaw_a[:, None, :, None],
                    pos_b[None, :, None, :, :],
                    yaw_b[None, :, None, :],
                ),
                dtype=float,
            )
            valid = allowed_a[:, None, :, None] & allowed_b[None, :, None, :]
            values = np.where(valid, steps, np.inf).min(axis=(2, 3))
            matrix[np.ix_(a, b)] = values

    np.fill_diagonal(matrix, 0.0)
    if len(_RELAXED_PAIR_CACHE) >= _RELAXED_PAIR_CACHE_LIMIT:
        _RELAXED_PAIR_CACHE.popitem(last=False)
    _RELAXED_PAIR_CACHE[key] = (instance, matrix)
    return matrix


@LOWER_BOUNDS("no_home_mst")
class NoHomeMstBound(LowerBound):
    """``no_home`` 口径的可认证下界：全局 MST 与逐片段 MST 之和取大者。

    **全局项** ``MST(全部零件, w)``
        整条解是一条覆盖全部 ``(零件, 吸盘)`` 配对的哈密顿路径；把它投影到零件上，
        得到零件上的一条哈密顿路径，且每条投影边的真实代价 ≥ ``w_ij``（吸盘松弛），
        因此路径权重 ≥ 零件图的 MST。**这一项不依赖轮次划分**，所以它是"全局"界，
        而不是"以所报方案的划分为条件"的界——这正好补上了 ``mst_relaxation`` 的
        可解释性弱点。

    **分项** ``Σ_r MST(片段 r 的零件, w)``
        每个片段的内部路径是片段零件上的一条哈密顿路径，故 ≥ 其 MST；衔接项非负，
        求和即得。这一项在三种口径下都有效。

    两者都有效，取 ``max`` 仍然有效，且通常比任一单项更紧。

    **适用性**：只在 ``no_home``（或未指定口径）下有效。``per_round``/``continuous``
    下全局项不成立（那些口径里片段之间并不相连），此时返回 ``valid=False``。
    """

    name = "no_home_mst"

    def compute(
        self,
        instance: Instance,
        cost_model: CostModel,
        partition,
        *,
        group_ids: Optional[Sequence[int]] = None,
        tables: Optional[PoseTables] = None,
        regime: Optional["CostRegime | str"] = None,
    ) -> BoundResult:
        if regime is not None and CostRegime.from_value(regime) is not CostRegime.NO_HOME:
            return BoundResult(
                float("-inf"),
                self.name,
                valid=False,
                notes={
                    "reason": "no_home_mst is only valid under the no_home regime; "
                    f"got '{CostRegime.from_value(regime).value}' — "
                    "use 'mst_relaxation' for the home-based regimes"
                },
            )

        result = as_partition(partition)
        segments = result.segments
        groups = _resolved_group_ids(result, group_ids)
        tables = tables or build_pose_tables(instance)

        if not segments:
            return BoundResult(0.0, self.name, (), True, {"reason": "empty partition"})

        segment_of_part = [0] * instance.n_parts
        for index, segment in enumerate(segments):
            for part_id in segment:
                segment_of_part[instance.part_index(part_id)] = index
        columns = _cup_columns_per_part(instance, groups, segment_of_part)
        matrix = _relaxed_pair_matrix(instance, cost_model, tables, columns)

        if not np.isfinite(matrix).any(axis=1).all():
            return BoundResult(
                float("inf"),
                self.name,
                valid=False,
                notes={"reason": "a part has no feasible cup at all"},
            )

        per_round: List[float] = []
        for segment in segments:
            rows = [instance.part_index(pid) for pid in segment]
            if len(rows) <= 1:
                per_round.append(0.0)
                continue
            per_round.append(mst_weight(matrix[np.ix_(rows, rows)]))
        segmented = float(sum(per_round))
        if not np.isfinite(segmented):
            return BoundResult(
                float("inf"),
                self.name,
                valid=False,
                notes={"reason": "the per-segment part graph is disconnected"},
            )

        whole = mst_weight(matrix)
        value = float(max(whole, segmented))
        notes = {
            "global_mst": whole,
            "segmented_mst": segmented,
            "tightest": "global" if whole >= segmented else "segmented",
            "conditional_on": (
                "nothing beyond the instance for the global term; the reported "
                "partition (and its cup-group map, if given) for the segmented term"
            ),
        }
        return BoundResult(value, self.name, tuple(per_round), True, notes)

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "relaxations": [
                "cup injectivity dropped",
                "segment boundaries dropped (global term only needs a path covering all parts)",
                "no home entry/exit terms (the regime has none)",
            ],
        }


# --------------------------------------------------------------------------- #
# 内部辅助函数
# --------------------------------------------------------------------------- #
def _cup_columns(
    instance: Instance, group_ids: Optional[Sequence[int]], index: int
) -> np.ndarray:
    """该轮次可使用的吸盘下标：其被分配的吸盘组，或全部吸盘。"""
    if group_ids is not None:
        group_id = group_ids[index]
        return np.asarray(
            [instance.cup_index(c) for c in instance.cup_ids_of_group(group_id)], dtype=int
        )
    return np.arange(instance.n_cups, dtype=int)


def _round_positions(
    instance: Instance, tables: PoseTables, segment: Sequence[int], cup_cols: np.ndarray
) -> np.ndarray:
    rows = [instance.part_index(pid) for pid in segment]
    return tables.positions[np.ix_(rows, cup_cols)]


def _round_yaws(
    instance: Instance, tables: PoseTables, segment: Sequence[int], cup_cols: np.ndarray
) -> np.ndarray:
    rows = [instance.part_index(pid) for pid in segment]
    return tables.yaws[np.ix_(rows, cup_cols)]


def _entry_exit_costs(
    cost_model: CostModel,
    tables: PoseTables,
    positions: np.ndarray,
    yaws: np.ndarray,
    allowed: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """每个零件在其允许吸盘上最便宜的进入代价与退出代价。

    参数
    ----------
    positions, yaws:
        该轮次的 ``(n, m, 3)`` / ``(n, m)`` TCP 位姿。
    allowed:
        ``(n, m)`` 可行性掩码。

    返回
    -------
    (enter, exit_costs):
        两个 ``(n,)`` 数组；``enter[i]`` 给出运动 ``home -> 第 i 个零件`` 代价的
        下界，``exit_costs[i]`` 给出运动 ``第 i 个零件 -> home`` 代价的下界。
    """
    raw_entry = np.asarray(
        cost_model.step(tables.home_position, tables.home_yaw, positions, yaws),
        dtype=float,
    )
    raw_exit = np.asarray(
        cost_model.step(positions, yaws, tables.home_position, tables.home_yaw),
        dtype=float,
    )
    enter = np.where(allowed, raw_entry, np.inf).min(axis=1)
    exit_costs = np.where(allowed, raw_exit, np.inf).min(axis=1)
    return enter, exit_costs
