"""三步分解的抽象接口。

.. code-block:: text

    parts
      │
      ├─► [Clusterer]：阶段 1，聚类 / 轮次划分 —— 产出轮次（片段）
      ├─► [Orderer]  ：阶段 2，零件吸取规划   —— 产出访问顺序
      └─► [Assigner] ：阶段 3，吸盘分配       —— 产出 (零件, 吸盘) 配对

每个阶段都是一个抽象类，并配有已注册的实现，因此新增策略只需继承该抽象类，
再用相应注册表的装饰器注册即可 —— 研究想法与这些扩展点之间的对应关系见
``docs/extension_points.md``。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..core.cost_models import CostModel
from ..core.instance import Instance
from ..core.registry import Registry
from ..core.types import CostRegime

__all__ = [
    "PartitionResult",
    "AssignmentResult",
    "Clusterer",
    "Orderer",
    "Assigner",
    "CLUSTERERS",
    "ORDERERS",
    "ASSIGNERS",
]


@dataclass
class PartitionResult:
    """阶段 1 输出：每个抓取轮次的零件有序序列。

    ``segments[k]`` 是轮次 ``k`` 中零件的访问顺序。只产生*集合*的聚类策略可以
    按任意顺序返回，再交由 :class:`Orderer` 细化；而对全局排列做切分的策略
    （经典做法）则直接按切片返回。
    """

    segments: Tuple[Tuple[int, ...], ...]
    group_ids: Optional[Tuple[int, ...]] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.segments = tuple(tuple(segment) for segment in self.segments)
        if self.group_ids is not None:
            self.group_ids = tuple(int(g) for g in self.group_ids)
            if len(self.group_ids) != len(self.segments):
                raise ValueError(
                    "PartitionResult: group_ids must have one entry per segment"
                )
        self.meta = dict(self.meta)

    @property
    def n_segments(self) -> int:
        """轮次数量。"""
        return len(self.segments)

    @property
    def sizes(self) -> Tuple[int, ...]:
        """每个轮次的规模。"""
        return tuple(len(segment) for segment in self.segments)

    @property
    def part_ids(self) -> Tuple[int, ...]:
        """跨所有轮次展平后的零件序列。"""
        return tuple(part for segment in self.segments for part in segment)

    def is_capacity_feasible(self, instance: Instance) -> bool:
        """若每个轮次都能装入最大的吸盘组，则为 ``True``。"""
        return all(size <= instance.capacity for size in self.sizes)

    def describe(self) -> Dict[str, Any]:
        """用于日志的紧凑摘要。"""
        return {
            "n_segments": self.n_segments,
            "sizes": list(self.sizes),
            "group_ids": list(self.group_ids) if self.group_ids else None,
        }


@dataclass
class AssignmentResult:
    """阶段 3 输出：哪个吸盘组服务哪个轮次，以及使用哪些吸盘。

    ``group_ids[k]`` 是分配给片段 ``k`` 的吸盘组，``cup_ids[k][i]`` 是服务该
    片段第 ``i`` 个零件的吸盘。``local_costs[k]`` 是在求解器被调用时所用的
    成本口径下各轮次的精确成本，即它所求解的分配问题的矩阵元。
    """

    group_ids: Tuple[int, ...]
    cup_ids: Tuple[Tuple[int, ...], ...]
    local_costs: Tuple[float, ...]
    feasible: bool = True
    cost_matrix: Optional[np.ndarray] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def decomposed_objective(self) -> float:
        """已求解的分配矩阵元之和（即分解后的目标函数）。"""
        return float(sum(self.local_costs))

    def sequence(self) -> List[Tuple[int, int]]:
        """展平后的 ``(part_id, cup_id)`` 配对 —— 由评估器填充。"""
        return list(self.meta.get("sequence", []))


class Clusterer(ABC):
    """阶段 1：把零件划分为抓取轮次（聚类 / 轮次划分）。"""

    name: ClassVar[str] = "clusterer"

    #: 该聚类器是否**使用**传入的访问顺序。
    #:
    #: 空间聚类策略（k-means 系列）忽略它：划分只由零件位置决定。此时搜索对排列的
    #: 任何改动都不改变目标函数，算法会空转（参照实现把该已知行为固定为测试）。
    #: 需要"固定空间划分 + 搜索顺序"时，应使用按排列切段的聚类器。
    uses_permutation: ClassVar[bool] = True

    #: 该聚类器是否让**排列决定片段顺序**（而不仅是片段内部的顺序）。
    #:
    #: ``True`` 表示把排列切成"连续同标签段"：段的顺序 = 各簇在排列中首次出现的
    #: 顺序。只有这样的聚类器才让搜索能够重排"块/轮次的访问顺序"。
    permutation_orders_blocks: ClassVar[bool] = False

    @abstractmethod
    def partition(
        self, instance: Instance, ordered_part_ids: Optional[Sequence[int]] = None
    ) -> PartitionResult:
        """返回每个轮次的零件有序序列。

        参数
        ----------
        instance:
            问题实例（容量、吸盘组与几何信息都在这里）。
        ordered_part_ids:
            搜索给出的全局访问顺序；对序列做切分的聚类策略会使用它，
            空间聚类策略则可以忽略。
        """

    def describe(self) -> Dict[str, Any]:
        """随每个结果一同保存的可序列化说明。"""
        return {"name": self.name}

    def __repr__(self) -> str:  # pragma: no cover - 仅作展示
        return f"{type(self).__name__}()"


class Orderer(ABC):
    """阶段 2：确定零件的访问顺序（零件吸取规划）。"""

    name: ClassVar[str] = "orderer"

    @abstractmethod
    def order(
        self, instance: Instance, part_ids: Sequence[int], **context: Any
    ) -> Tuple[int, ...]:
        """返回 ``part_ids`` 的一个排列。

        若有 ``context['cost_model']`` / ``context['evaluator']``，实现可以使用
        它们；纯几何的排序策略必须在其 docstring 中声明所用的代理目标，因为
        它会改变所报告结果的含义。
        """

    def describe(self) -> Dict[str, Any]:
        """随每个结果一同保存的可序列化说明。"""
        return {"name": self.name}

    def __repr__(self) -> str:  # pragma: no cover - 仅作展示
        return f"{type(self).__name__}()"


class Assigner(ABC):
    """阶段 3：求解吸盘分配。"""

    name: ClassVar[str] = "assigner"

    def prepare(self, instance: Instance, cost_model: CostModel) -> Any:
        """可选钩子，在首次调用 :meth:`assign` 之前被调用一次。

        求解器应利用它缓存实例级表（TCP 位姿、成本矩阵等）。默认为空操作。
        """
        return None

    @abstractmethod
    def assign(
        self,
        instance: Instance,
        cost_model: CostModel,
        segments: Sequence[Sequence[int]],
        *,
        regime: CostRegime = CostRegime.PER_ROUND,
    ) -> AssignmentResult:
        """为每个轮次中的每个零件分配吸盘。

        实现必须遵守 ``instance.feasible_mask``，并在不存在可行分配时报告
        ``feasible=False``（而不是抛出异常），以便搜索把这样的候选视为无穷差。
        """

    def describe(self) -> Dict[str, Any]:
        """随每个结果一同保存的可序列化说明。"""
        return {"name": self.name}

    def __repr__(self) -> str:  # pragma: no cover - 仅作展示
        return f"{type(self).__name__}()"


#: 聚类策略的注册表。
CLUSTERERS: Registry[Clusterer] = Registry("clusterer")

#: 排序策略的注册表。
ORDERERS: Registry[Orderer] = Registry("orderer")

#: 吸盘分配求解器的注册表。
ASSIGNERS: Registry[Assigner] = Registry("assigner")
