"""可插拔的 TCP 运动代价模型——框架中的“路径长度”。

每个模型只回答一个问题：*给定一个 (零件, 吸盘) 配对所需的 TCP 位姿以及紧接
其后的配对所需的位姿，这一次移动有多昂贵？* 答案可以用模型自行选择的单位表示
（距离、时间、能量），因为搜索始终只在同一实例上比较候选移动。

由于分配求解器需要成千上万次此类求值，各模型都是**向量化的**：
:meth:`CostModel.step` 接受可广播的数组，也是新模型唯一必须实现的方法。

更换代价模型
------------
已注册的模型可以在配置文件中按名称选用::

    {"name": "motion_time", "params": {"v_linear": 500.0, "v_angular": 1.5}}

新增一个模型只需改两行：继承 :class:`CostModel`，再用
``@COST_MODELS("my_model")`` 装饰。参见 ``docs/extension_points.md``
（条目 *P5*）。
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any, ClassVar, Dict, Optional

import numpy as np

from .geometry import angular_distance
from .registry import Registry
from .types import MotionConfig

__all__ = [
    "CostModel",
    "EuclideanCost",
    "MotionTimeCost",
    "WeightedTimeCost",
    "TrapezoidalTimeCost",
    "COST_MODELS",
]

#: 代价模型注册表，以 :attr:`CostModel.name` 为键。
COST_MODELS: Registry[CostModel] = Registry("cost model")


class CostModel(ABC):
    """所有 TCP 运动代价模型的基类。"""

    #: 注册名称；必须在 :data:`COST_MODELS` 内唯一。
    name: ClassVar[str] = "cost"

    # ---------------------------------------------------------------- 内核
    def distance(self, pos_a, pos_b) -> np.ndarray:
        """TCP 位置之间的欧氏位移（支持广播）。"""
        return np.linalg.norm(
            np.asarray(pos_a, dtype=float) - np.asarray(pos_b, dtype=float), axis=-1
        )

    def rotation_delta(self, yaw_a, yaw_b) -> np.ndarray:
        """两个 TCP 偏航角之间的最短角度距离，单位为弧度。"""
        return angular_distance(yaw_a, yaw_b)

    @abstractmethod
    def step(self, pos_a, yaw_a, pos_b, yaw_b) -> np.ndarray:
        """从 TCP 位姿 ``a`` 移动到 TCP 位姿 ``b`` 的代价。

        四个参数都是可广播的数组；返回值具有广播之后的形状。
        """

    # ------------------------------------------------------------- 生命周期
    def bind(self, motion: MotionConfig) -> "CostModel":
        """施加实例级的运动参数。

        参数可选的模型会覆盖本方法，以回退到实例的
        :class:`~msgrp.core.types.MotionConfig`。默认实现是恒等映射，因此
        无状态模型无需覆盖。
        """
        return self

    def describe(self) -> Dict[str, Any]:
        """可序列化的描述，与每条结果一同保存。"""
        return {"name": self.name}

    def __repr__(self) -> str:  # pragma: no cover - 仅用于展示
        params = {k: v for k, v in self.describe().items() if k != "name"}
        return f"{type(self).__name__}({params})"


@COST_MODELS("euclidean")
class EuclideanCost(CostModel):
    """普通的 3 维欧氏 TCP 位移（旧有流水线使用的代价）。"""

    name = "euclidean"

    def step(self, pos_a, yaw_a, pos_b, yaw_b) -> np.ndarray:
        return self.distance(pos_a, pos_b)


@COST_MODELS("motion_time")
class MotionTimeCost(CostModel):
    """``max(t_translation, t_rotation)``——平移与旋转同时进行的时间。

    ``t_translation = ||dp|| / v_linear``，
    ``t_rotation = angular_distance / v_angular``。二者假定并发执行，因此较慢
    的一方决定总时间。``v_linear`` 与 ``v_angular`` 保持为 ``None`` 时取实例
    的运动配置。
    """

    name = "motion_time"

    def __init__(
        self, v_linear: Optional[float] = None, v_angular: Optional[float] = None
    ) -> None:
        self.v_linear = v_linear
        self.v_angular = v_angular

    def bind(self, motion: MotionConfig) -> "MotionTimeCost":
        return MotionTimeCost(
            v_linear=self.v_linear if self.v_linear is not None else motion.v_linear,
            v_angular=self.v_angular if self.v_angular is not None else motion.v_angular,
        )

    def step(self, pos_a, yaw_a, pos_b, yaw_b) -> np.ndarray:
        if self.v_linear is None or self.v_angular is None:
            raise ValueError(
                "MotionTimeCost needs v_linear and v_angular: pass them explicitly "
                "or call bind(instance.motion) first"
            )
        t_trans = self.distance(pos_a, pos_b) / float(self.v_linear)
        t_rot = self.rotation_delta(yaw_a, yaw_b) / float(self.v_angular)
        return np.maximum(t_trans, t_rot)

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "v_linear": self.v_linear,
            "v_angular": self.v_angular,
        }


@COST_MODELS("weighted_time")
class WeightedTimeCost(MotionTimeCost):
    """加权和 ``w_trans * t_translation + w_rot * t_rotation``。

    当平移与旋转无法重叠时（例如控制器把它们串行执行），或者当某项研究希望
    在二者之间做权衡时，可以使用本模型。
    """

    name = "weighted_time"

    def __init__(
        self,
        v_linear: Optional[float] = None,
        v_angular: Optional[float] = None,
        w_trans: float = 1.0,
        w_rot: float = 1.0,
    ) -> None:
        super().__init__(v_linear=v_linear, v_angular=v_angular)
        self.w_trans = float(w_trans)
        self.w_rot = float(w_rot)

    def bind(self, motion: MotionConfig) -> "WeightedTimeCost":
        return WeightedTimeCost(
            v_linear=self.v_linear if self.v_linear is not None else motion.v_linear,
            v_angular=self.v_angular if self.v_angular is not None else motion.v_angular,
            w_trans=self.w_trans,
            w_rot=self.w_rot,
        )

    def step(self, pos_a, yaw_a, pos_b, yaw_b) -> np.ndarray:
        if self.v_linear is None or self.v_angular is None:
            raise ValueError(
                "WeightedTimeCost needs v_linear and v_angular: pass them "
                "explicitly or call bind(instance.motion) first"
            )
        t_trans = self.distance(pos_a, pos_b) / float(self.v_linear)
        t_rot = self.rotation_delta(yaw_a, yaw_b) / float(self.v_angular)
        return self.w_trans * t_trans + self.w_rot * t_rot

    def describe(self) -> Dict[str, Any]:
        data = super().describe()
        data.update({"w_trans": self.w_trans, "w_rot": self.w_rot})
        return data


@COST_MODELS("trapezoidal_time")
class TrapezoidalTimeCost(CostModel):
    """加速度受限下单轴梯形速度曲线的最短时间。

    对于位移 ``d``，最大速度 ``v_max`` 与最大加速度 ``a_max``，最快的对称
    曲线耗时为

    * ``2 * sqrt(d / a_max)``                       当 ``d <= v_max^2 / a_max``
      （三角形曲线，始终未达到巡航速度），否则为
    * ``d / v_max + v_max / a_max``                 （梯形曲线）。

    单步代价为 ``max(t_linear, t_angular)``。所有参数默认取实例的运动配置。
    当加速度不可忽略时，这是 :class:`MotionTimeCost` 的直接替代品
    （扩展 *P5*）。
    """

    name = "trapezoidal_time"

    def __init__(
        self,
        v_max: Optional[float] = None,
        a_max: Optional[float] = None,
        w_max: Optional[float] = None,
        alpha_max: Optional[float] = None,
    ) -> None:
        self.v_max = v_max
        self.a_max = a_max
        self.w_max = w_max
        self.alpha_max = alpha_max

    def bind(self, motion: MotionConfig) -> "TrapezoidalTimeCost":
        return TrapezoidalTimeCost(
            v_max=self.v_max if self.v_max is not None else motion.v_linear,
            a_max=self.a_max if self.a_max is not None else motion.a_linear,
            w_max=self.w_max if self.w_max is not None else motion.v_angular,
            alpha_max=self.alpha_max if self.alpha_max is not None else motion.a_angular,
        )

    @staticmethod
    def profile_time(distance, v_max: float, a_max: float) -> np.ndarray:
        """对称梯形速度曲线的最短时间（向量化）。"""
        if v_max <= 0.0 or a_max <= 0.0:
            raise ValueError("v_max and a_max must be positive")
        d = np.abs(np.asarray(distance, dtype=float))
        d_acc = v_max * v_max / a_max
        triangular = 2.0 * np.sqrt(d / a_max)
        trapezoidal = d / v_max + v_max / a_max
        return np.where(d <= d_acc, triangular, trapezoidal)

    def step(self, pos_a, yaw_a, pos_b, yaw_b) -> np.ndarray:
        if None in (self.v_max, self.a_max, self.w_max, self.alpha_max):
            raise ValueError(
                "TrapezoidalTimeCost needs v_max/a_max/w_max/alpha_max: pass them "
                "explicitly or call bind(instance.motion) first"
            )
        t_lin = self.profile_time(
            self.distance(pos_a, pos_b), float(self.v_max), float(self.a_max)
        )
        t_ang = self.profile_time(
            self.rotation_delta(yaw_a, yaw_b), float(self.w_max), float(self.alpha_max)
        )
        return np.maximum(t_lin, t_ang)

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "v_max": self.v_max,
            "a_max": self.a_max,
            "w_max": self.w_max,
            "alpha_max": self.alpha_max,
        }
