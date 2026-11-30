"""核心数据模型：零件、吸盘、吸盘组、运动参数与成本口径。

单位
----
本框架不限定具体单位，但要求单位保持*一致*：距离使用实例自身的单位（旧版数据集
采用厘米），角度在内部统一使用弧度。以时间为量纲的代价模型把 ``v_linear`` /
``v_angular`` 解释为"每秒距离单位" / "每秒弧度"。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Mapping, Optional, Tuple

from .geometry import Pose

__all__ = ["Part", "Cup", "CupGroup", "MotionConfig", "CostRegime"]


class CostRegime(str, Enum):
    """一次抓取轮次的成本是如何计算的。

    ``PER_ROUND``
        机械臂在每一轮结束后都返回 home 位（先卸载，再重新开始）。因此单轮成本为
        ``d(home, first) + internal + d(last, home)``，这使得"片段到吸盘组"的分配
        代价是*精确*的：分解后的目标函数等于完整目标函数，因此 Hungarian 步骤对
        整个解都是最优的，而不只是对分解代理最优。
    ``CONTINUOUS``
        机械臂在相邻轮次之间不返回 home 位。单轮成本为 ``internal + connection``，
        其中 connection 是自上一轮最后一个 TCP 位姿出发的运动；只有最开始的一次
        进入与最后的一次返回才涉及 ``home``。此时分解后的目标函数与真实成本之间
        存在非零间隙（在旧版流水线中实测约为 28%）。
    ``NO_HOME``
        工具**一次性抓取全部零件**，没有复位位。一个片段只是整条连续轨迹中的一段，
        单段成本为 ``internal + connection``（首个片段没有 connection），首片入口与
        末片出口都为 0。因此整条解是一条覆盖全部 ``(零件, 吸盘)`` 配对的**开放
        哈密顿路径**，两个端点自由。它要求 ``n_parts <= n_cups``，且片段数与吸盘组数
        相等（片段到组必须构成双射）。

        两个直接推论：**(a)** 整条路径整体倒序后成本不变，解空间有一半是镜像重复；
        **(b)** 该口径下的分解间隙**恰好等于**片段之间衔接项之和——于是搜索所忽略的
        全部代价都可归因到"接缝"这一项上。

    同时支持三种口径，是因为该选择会改变分解的最优性结构，而这本身就是一个研究
    问题。
    """

    PER_ROUND = "per_round"
    CONTINUOUS = "continuous"
    NO_HOME = "no_home"

    @classmethod
    def from_value(cls, value: "CostRegime | str") -> "CostRegime":
        """把字符串或枚举值转换为 :class:`CostRegime`。"""
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value).strip().lower())
        except ValueError:
            allowed = ", ".join(item.value for item in cls)
            raise ValueError(f"unknown cost regime '{value}'; allowed: {allowed}") from None


@dataclass(eq=True)
class Part:
    """待抓取的零件。

    属性
    ----------
    id:
        唯一标识符；对 :class:`~msgrp.core.instance.Instance` 数组的索引遵循实例中
        的排列顺序，而不是 id 的取值。
    pose:
        零件在世界坐标系下的抓取位姿。
    demand_cups:
        需要同时抓取该零件的吸盘数量。``1`` 是经典假设；取值 ``> 1`` 用于建模对细长
        或重型零件的多吸盘协同抓取（预留扩展点，见 ``docs/extension_points.md``
        —— 当前分配阶段对这类实例会抛出明确的错误）。
    weight:
        零件重量，供可靠性/负载相关的扩展使用；默认无量纲。
    meta:
        零件级的自由格式附加信息（吸附面积、优先级等）。
    """

    id: int
    pose: Pose
    demand_cups: int = 1
    weight: float = 1.0
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.demand_cups < 1:
            raise ValueError(f"part {self.id}: demand_cups must be >= 1")


@dataclass(eq=True)
class Cup:
    """工具上的单个吸盘。

    ``offset`` 是表示在 TCP 坐标系下的吸盘安装位姿，也就是在
    :mod:`msgrp.core.geometry` 的式 (1) 中取逆后作用于零件位姿的那个位姿。旧版数据集
    以 ``local_x`` / ``local_y`` / ``rz`` 存储同一信息。
    """

    id: int
    offset: Pose
    group_id: int
    max_load: float = 1.0
    reliability: float = 1.0
    meta: Mapping[str, Any] = field(default_factory=dict)


@dataclass(eq=True)
class CupGroup:
    """一组可以共同服务某一个轮次的吸盘。

    在旧版数据集中，这些组是物理上相互分离的吸盘簇，因此一个轮次恰好由一个组服务，
    组的大小限定了每个轮次可抓取零件的数量上界。
    """

    id: int
    cup_ids: Tuple[int, ...]
    center: Optional[Tuple[float, float]] = None
    meta: Mapping[str, Any] = field(default_factory=dict)

    @property
    def size(self) -> int:
        """组内吸盘的数量。"""
        return len(self.cup_ids)


@dataclass
class MotionConfig:
    """机械臂的运动与工艺参数。

    只有被所选代价模型使用的参数才会起作用；其余参数一并携带，以便在不改动实例文件
    的前提下替换代价模型。
    """

    v_linear: float = 1.0
    v_angular: float = 1.0
    a_linear: float = 1.0
    a_angular: float = 1.0
    t_suction: float = 0.0
    t_release: float = 0.0
    safety_height: float = 0.0
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """可序列化的表示形式。"""
        return {
            "v_linear": self.v_linear,
            "v_angular": self.v_angular,
            "a_linear": self.a_linear,
            "a_angular": self.a_angular,
            "t_suction": self.t_suction,
            "t_release": self.t_release,
            "safety_height": self.safety_height,
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, data: Optional[Mapping[str, Any]]) -> "MotionConfig":
        """由（可能不完整的）映射构建实例。"""
        data = dict(data or {})
        extra = dict(data.pop("extra", {}) or {})
        known = {
            key: value
            for key, value in data.items()
            if key in cls.__dataclass_fields__ and key != "extra"
        }
        unknown = {k: v for k, v in data.items() if k not in cls.__dataclass_fields__}
        extra.update(unknown)
        return cls(**known, extra=extra)
