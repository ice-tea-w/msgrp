"""构建在 :class:`~msgrp.core.cost_models.CostModel` 之上的路径代价工具。

这些辅助函数是*唯一*累加 TCP 轨迹长度/时间的地方，因此评估器、各类下界与
校验步骤在构造上必然一致。所有函数都是向量化的。
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .cost_models import CostModel

__all__ = [
    "as_pose_arrays",
    "step_array",
    "path_cost",
    "cycle_cost",
    "pairwise_step_matrix",
]


def as_pose_arrays(positions, yaws: Optional[Sequence[float]] = None):
    """把位置/偏航角输入规整为 ``(positions (N, 3), yaws (N,))``。"""
    pos = np.asarray(positions, dtype=float)
    if pos.ndim == 1:
        pos = pos.reshape(1, -1)
    if pos.shape[-1] != 3:
        raise ValueError(f"positions must have a trailing axis of size 3, got {pos.shape}")
    if yaws is None:
        yaw = np.zeros(pos.shape[:-1])
    else:
        yaw = np.asarray(yaws, dtype=float)
    return pos, yaw


def step_array(
    model: CostModel, positions, yaws: Optional[Sequence[float]] = None
) -> np.ndarray:
    """轨迹 ``p_0 -> p_1 -> ... -> p_{N-1}`` 的逐边代价。

    返回长度为 ``N - 1`` 的数组（单个位姿时为空）。
    """
    pos, yaw = as_pose_arrays(positions, yaws)
    if len(pos) < 2:
        return np.zeros(0)
    return np.asarray(
        model.step(pos[:-1], yaw[:-1], pos[1:], yaw[1:]), dtype=float
    ).reshape(-1)


def path_cost(
    model: CostModel, positions, yaws: Optional[Sequence[float]] = None
) -> float:
    """经过给定位姿的开放轨迹的总代价。"""
    return float(np.sum(step_array(model, positions, yaws)))


def cycle_cost(
    model: CostModel,
    positions,
    yaws: Optional[Sequence[float]] = None,
    *,
    home_position: Sequence[float],
    home_yaw: float = 0.0,
) -> float:
    """``home -> p_0 -> ... -> p_{N-1} -> home`` 的代价。

    这是 ``PER_ROUND`` 口径下的轮次代价；在 ``CONTINUOUS`` 口径下请改用
    :func:`path_cost` 并显式加上衔接段（参见
    :class:`msgrp.core.types.CostRegime`）。
    """
    pos, yaw = as_pose_arrays(positions, yaws)
    home = np.asarray(home_position, dtype=float).reshape(1, 3)
    if len(pos) == 0:
        return 0.0
    entry = float(
        np.asarray(model.step(home, np.array([home_yaw]), pos[:1], yaw[:1])).reshape(-1)[0]
    )
    exit_ = float(
        np.asarray(model.step(pos[-1:], yaw[-1:], home, np.array([home_yaw]))).reshape(-1)[0]
    )
    return entry + path_cost(model, pos, yaw) + exit_


def pairwise_step_matrix(
    model: CostModel, positions, yaws: Optional[Sequence[float]] = None
) -> np.ndarray:
    """所有 TCP 位姿两两之间单步代价的稠密 ``(N, N)`` 矩阵。"""
    pos, yaw = as_pose_arrays(positions, yaws)
    return np.asarray(
        model.step(pos[:, None, :], yaw[:, None], pos[None, :, :], yaw[None, :]),
        dtype=float,
    )
