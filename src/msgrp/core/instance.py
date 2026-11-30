"""问题实例：零件、工具、吸盘组、home 位姿与可行性掩码。

实例是流水线各阶段唯一读取的对象；它在语义上不可变（各字段在 ``__post_init__`` 中
被规范化为元组），并缓存向量化内核所需的数组。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .geometry import Pose
from .types import Cup, CupGroup, MotionConfig, Part

__all__ = ["Instance", "InstanceError"]


class InstanceError(ValueError):
    """当实例在结构上不自洽时抛出。"""


@dataclass(eq=False)  # eq=False：实例持有数组，此处按标识比较才是预期行为
class Instance:
    """一个完整的 MSGRP 实例。

    参数
    ----------
    name:
        便于人阅读的实例标签，会被复制到每个结果文件中。
    parts, cups, cup_groups:
        模型实体。``cup_groups`` 必须构成吸盘集合的一个划分。
    home:
        一个轮次开始时的 TCP 位姿，并且在 ``PER_ROUND`` 口径下也是轮次结束时的
        TCP 位姿。
    motion:
        交给基于时间的代价模型的运动/工艺参数。
    field_size:
        可选的工作区域 ``(length, width)``（长度、宽度），供生成器与绘图使用。
    forbidden:
        可选布尔掩码，形状为 ``(n_parts, n_cups)``，其中 ``True`` 标记物理上不可行
        的 ``(part, cup)`` 配对（吸盘不可达、碰撞、禁止吸附区域等）。``None`` 表示
        "所有配对均可行"。精确分配求解器会遵守该掩码，因此增加可达性约束无需改动
        算法。
    meta:
        自由格式的来源信息：生成器名称、随机种子、布局参数。
    """

    name: str
    parts: Sequence[Part]
    cups: Sequence[Cup]
    cup_groups: Sequence[CupGroup]
    home: Pose
    motion: MotionConfig = field(default_factory=MotionConfig)
    field_size: Optional[Tuple[float, float]] = None
    forbidden: Optional[np.ndarray] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ 构建
    def __post_init__(self) -> None:
        self.parts = tuple(self.parts)
        self.cups = tuple(self.cups)
        self.cup_groups = tuple(self.cup_groups)
        self.meta = dict(self.meta)

        self._part_index: Dict[int, int] = {p.id: i for i, p in enumerate(self.parts)}
        self._cup_index: Dict[int, int] = {c.id: j for j, c in enumerate(self.cups)}

        if self.forbidden is not None:
            mask = np.asarray(self.forbidden, dtype=bool)
            if mask.shape != (len(self.parts), len(self.cups)):
                raise InstanceError(
                    f"instance '{self.name}': forbidden mask has shape {mask.shape}, "
                    f"expected {(len(self.parts), len(self.cups))}"
                )
            self.forbidden = mask

        self._invalidate_cache()

    def _invalidate_cache(self) -> None:
        self._part_positions: Optional[np.ndarray] = None
        self._part_yaws: Optional[np.ndarray] = None

    # ------------------------------------------------------------- 规模与维度
    @property
    def n_parts(self) -> int:
        """零件的数量。"""
        return len(self.parts)

    @property
    def n_cups(self) -> int:
        """吸盘的数量。"""
        return len(self.cups)

    @property
    def n_groups(self) -> int:
        """吸盘组的数量。"""
        return len(self.cup_groups)

    @property
    def part_ids(self) -> Tuple[int, ...]:
        """按实例顺序排列的零件标识符。"""
        return tuple(p.id for p in self.parts)

    @property
    def cup_ids(self) -> Tuple[int, ...]:
        """按实例顺序排列的吸盘标识符。"""
        return tuple(c.id for c in self.cups)

    @property
    def max_group_size(self) -> int:
        """最大的组大小：单个轮次可抓取零件数量的上界。"""
        return max((g.size for g in self.cup_groups), default=0)

    @property
    def min_group_size(self) -> int:
        """最小的组大小：聚类时采用的保守容量。"""
        return min((g.size for g in self.cup_groups), default=0)

    @property
    def capacity(self) -> int:
        """聚类所使用的容量：即最大的组大小。"""
        return self.max_group_size

    @property
    def min_rounds(self) -> int:
        """仅由容量推出的轮次数量下界。"""
        capacity = max(self.capacity, 1)
        return int(math.ceil(self.n_parts / capacity))

    @property
    def fits_single_pass(self) -> bool:
        """所有零件能否被工具一次性吸起（``n_parts <= n_cups``）。

        ``no_home`` 口径（一次性抓取、无复位点）要求该性质成立。它**不是**实例
        合法性的必要条件（``per_round`` 下 30 个零件配 30 个吸盘也能分 5 轮抓），
        因此没有放进 :meth:`problems`，只在需要它的口径里检查。
        """
        return self.n_parts <= self.n_cups

    @property
    def single_pass_segment_capacity(self) -> int:
        """``no_home`` 口径下每个片段可用的零件数上界。

        取 ``min(最小组大小, ceil(n_parts / n_groups))``：前者保证"片段 <= 组"的
        双射一定存在，后者保证所有吸盘组都能被用上（而不是只切出前几组）。
        """
        groups = max(self.n_groups, 1)
        balanced = int(math.ceil(self.n_parts / groups))
        if self.min_group_size <= 0:
            return balanced
        return min(self.min_group_size, balanced)

    @property
    def has_multi_cup_demand(self) -> bool:
        """若存在任何零件需要同时使用多个吸盘，则为 ``True``。"""
        return any(p.demand_cups > 1 for p in self.parts)

    # ---------------------------------------------------------------- 索引查询
    def part_index(self, part_id: int) -> int:
        """零件的 id 在数组中的下标。"""
        try:
            return self._part_index[part_id]
        except KeyError:
            raise InstanceError(f"unknown part id {part_id}") from None

    def cup_index(self, cup_id: int) -> int:
        """吸盘的 id 在数组中的下标。"""
        try:
            return self._cup_index[cup_id]
        except KeyError:
            raise InstanceError(f"unknown cup id {cup_id}") from None

    def group_index(self, group_id: int) -> int:
        """吸盘组的 id 在数组中的下标。"""
        for index, group in enumerate(self.cup_groups):
            if group.id == group_id:
                return index
        raise InstanceError(f"unknown cup group id {group_id}")

    def cup_ids_of_group(self, group_id: int) -> Tuple[int, ...]:
        """属于某个组的吸盘 id。"""
        return self.cup_groups[self.group_index(group_id)].cup_ids

    def group_id_of_cup(self, cup_id: int) -> int:
        """拥有某个吸盘的组 id。"""
        return self.cups[self.cup_index(cup_id)].group_id

    def group_sizes(self) -> Tuple[int, ...]:
        """所有组的大小，按实例顺序排列。"""
        return tuple(g.size for g in self.cup_groups)

    # -------------------------------------------------------------- 几何信息
    @property
    def part_positions(self) -> np.ndarray:
        """形状为 ``(P, 3)`` 的零件位置。"""
        if self._part_positions is None:
            self._part_positions = np.array([p.pose.position for p in self.parts])
        return self._part_positions

    @property
    def part_yaws(self) -> np.ndarray:
        """形状为 ``(P,)`` 的零件偏航角，单位为弧度。"""
        if self._part_yaws is None:
            self._part_yaws = np.array([p.pose.yaw for p in self.parts])
        return self._part_yaws

    @property
    def part_xy(self) -> np.ndarray:
        """形状为 ``(P, 2)`` 的零件平面位置，供聚类使用。"""
        return self.part_positions[:, :2]

    def cup_offsets(self) -> List[Pose]:
        """各吸盘在 TCP 坐标系下的安装偏移位姿。"""
        return [c.offset for c in self.cups]

    def part_poses(self) -> List[Pose]:
        """零件的抓取位姿。"""
        return [p.pose for p in self.parts]

    # ---------------------------------------------------------- 可行性约束
    @property
    def feasible_mask(self) -> np.ndarray:
        """形状为 ``(P, M)`` 的布尔掩码，配对被允许处为 ``True``。"""
        if self.forbidden is None:
            return np.ones((self.n_parts, self.n_cups), dtype=bool)
        return ~self.forbidden

    def is_pair_allowed(self, part_id: int, cup_id: int) -> bool:
        """单个 ``(part, cup)`` 配对的可行性。"""
        if self.forbidden is None:
            return True
        return not bool(self.forbidden[self.part_index(part_id), self.cup_index(cup_id)])

    def forbidden_pairs(self) -> List[Tuple[int, int]]:
        """所有禁忌的 ``(part_id, cup_id)`` 配对列表。"""
        if self.forbidden is None:
            return []
        rows, cols = np.nonzero(self.forbidden)
        return [(self.parts[i].id, self.cups[j].id) for i, j in zip(rows, cols)]

    # ------------------------------------------------------------ 结构校验
    def problems(self) -> List[str]:
        """返回全部结构性问题；列表为空表示实例合法。

        检查内容依次为：零件/吸盘/吸盘组的 id 是否唯一、三类实体是否非空、
        各吸盘组所引用的吸盘是否存在、每个吸盘是否恰好被一个组收录（既不允许被多个
        组同时收录，也不允许未被任何组收录）、吸盘声明的 ``group_id`` 与其所在组是否
        一致、组大小是否足以满足零件的 ``demand_cups`` 需求，以及在给定 ``forbidden``
        掩码时是否存在完全找不到可行吸盘的零件。
        """
        issues: List[str] = []

        part_ids = [p.id for p in self.parts]
        cup_ids = [c.id for c in self.cups]
        group_ids = [g.id for g in self.cup_groups]

        if len(set(part_ids)) != len(part_ids):
            issues.append("duplicate part ids")
        if len(set(cup_ids)) != len(cup_ids):
            issues.append("duplicate cup ids")
        if len(set(group_ids)) != len(group_ids):
            issues.append("duplicate cup-group ids")
        if not self.parts:
            issues.append("instance contains no parts")
        if not self.cups:
            issues.append("instance contains no cups")
        if not self.cup_groups:
            issues.append("instance contains no cup groups")

        known_cups = set(cup_ids)
        known_groups = set(group_ids)
        seen: Dict[int, int] = {}
        for group in self.cup_groups:
            for cup_id in group.cup_ids:
                if cup_id not in known_cups:
                    issues.append(f"group {group.id} references unknown cup {cup_id}")
                seen[cup_id] = seen.get(cup_id, 0) + 1
        duplicated = sorted(c for c, n in seen.items() if n > 1)
        if duplicated:
            issues.append(f"cups assigned to several groups: {duplicated}")
        missing = sorted(known_cups - set(seen))
        if missing:
            issues.append(f"cups not assigned to any group: {missing}")
        for cup in self.cups:
            if cup.group_id not in known_groups:
                issues.append(f"cup {cup.id} references unknown group {cup.group_id}")
            elif cup.id not in self.cup_ids_of_group(cup.group_id):
                issues.append(
                    f"cup {cup.id} declares group {cup.group_id} but is not listed in it"
                )

        if self.capacity and self.capacity < 1:
            issues.append("a cup group is empty")
        for part in self.parts:
            if part.demand_cups > self.capacity:
                issues.append(
                    f"part {part.id} needs {part.demand_cups} cups but the largest "
                    f"group holds {self.capacity}"
                )

        if self.forbidden is not None:
            if not self.feasible_mask.any(axis=1).all():
                bad = [
                    self.parts[i].id
                    for i in range(self.n_parts)
                    if not self.feasible_mask[i].any()
                ]
                issues.append(f"parts with no feasible cup at all: {bad}")

        return issues

    def validate(self) -> "Instance":
        """若实例不自洽则抛出 :class:`InstanceError`。"""
        issues = self.problems()
        if issues:
            raise InstanceError(
                f"instance '{self.name}' is inconsistent:\n  - " + "\n  - ".join(issues)
            )
        return self

    # ------------------------------------------------------------------ 输出
    def describe(self) -> Dict[str, Any]:
        """供日志与 CLI 使用的紧凑摘要。"""
        return {
            "name": self.name,
            "n_parts": self.n_parts,
            "n_cups": self.n_cups,
            "n_groups": self.n_groups,
            "group_sizes": list(self.group_sizes()),
            "capacity": self.capacity,
            "min_rounds": self.min_rounds,
            "home": [self.home.x, self.home.y, self.home.z],
            "forbidden_pairs": 0 if self.forbidden is None else int(self.forbidden.sum()),
            "max_demand_cups": max((p.demand_cups for p in self.parts), default=0),
            "field_size": list(self.field_size) if self.field_size else None,
        }

    def __repr__(self) -> str:  # pragma: no cover - 仅用于展示
        return (
            f"Instance(name={self.name!r}, parts={self.n_parts}, cups={self.n_cups}, "
            f"groups={self.n_groups}, capacity={self.capacity})"
        )
