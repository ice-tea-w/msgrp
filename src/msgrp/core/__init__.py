"""核心层：数据模型、几何、运动代价模型与路径工具。"""

from __future__ import annotations

from .cost_models import (
    COST_MODELS,
    CostModel,
    EuclideanCost,
    MotionTimeCost,
    TrapezoidalTimeCost,
    WeightedTimeCost,
)
from .geometry import (
    Pose,
    angular_distance,
    build_tcp_poses,
    is_planar_z,
    rotation_z,
    tcp_pose,
    wrap_angle,
)
from .instance import Instance, InstanceError
from .paths import cycle_cost, pairwise_step_matrix, path_cost, step_array
from .registry import Registry, RegistryError
from .solution import RoundSolution, Solution
from .types import CostRegime, Cup, CupGroup, MotionConfig, Part

__all__ = [
    "COST_MODELS",
    "CostModel",
    "EuclideanCost",
    "MotionTimeCost",
    "TrapezoidalTimeCost",
    "WeightedTimeCost",
    "Pose",
    "angular_distance",
    "build_tcp_poses",
    "is_planar_z",
    "rotation_z",
    "tcp_pose",
    "wrap_angle",
    "Instance",
    "InstanceError",
    "cycle_cost",
    "pairwise_step_matrix",
    "path_cost",
    "step_array",
    "Registry",
    "RegistryError",
    "RoundSolution",
    "Solution",
    "CostRegime",
    "Cup",
    "CupGroup",
    "MotionConfig",
    "Part",
]
