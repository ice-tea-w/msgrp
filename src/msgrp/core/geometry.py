"""多吸盘工具的刚体几何。

数学模型
--------
设零件 ``i`` 的位姿为 ``T_i = (R_i, p_i) in SE(3)``，吸盘 ``j`` 在工具（TCP）
坐标系下表达的安装偏移为 ``O_j = (R_j, c_j) in SE(3)``。把吸盘 ``j`` 对齐到
零件 ``i`` 上，要求 TCP 到达

.. math::  X_{ij} = T_i \\circ O_j^{-1}                          (1)

即 ``X_ij = (R_i R_j^T, p_i - R_i R_j^T c_j)``。这正是本问题的根本耦合：
**同一个零件在配不同吸盘时需要用不同的 TCP 位姿去到达**，因此运动代价同时
取决于访问顺序*与*吸盘到零件的分配。

本项目的所有布局都是平面式的：零件位姿绕 ``z`` 旋转 ``theta_i``，吸盘偏移绕
``z`` 旋转 ``phi_j``。于是 (1) 简化为向量化内核所使用的闭式形式

.. math::
    X_{ij}.\\text{pos} = p_i - R_z(\\theta_i - \\phi_j)\\,c_j, \\qquad
    X_{ij}.\\text{yaw} = \\theta_i - \\phi_j                      (2)

这与旧有流水线的表达式完全一致
（``x = x_i - rx cos t + ry sin t``，``y = y_i - rx sin t - ry cos t``，
``z = z_i - rz``）。:func:`build_tcp_poses` 实现了 (2)；单元测试用由
:meth:`Pose.compose` 构造的一般形式 (1) 对它加以认证。

角度约定
--------
角度在内部以**弧度**存储。JSON 文件可以使用角度制；在边界处请使用
:meth:`Pose.from_xyz_yaw_deg` 与 :attr:`Pose.yaw_deg`。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import numpy as np

__all__ = [
    "Pose",
    "rotation_z",
    "yaw_from_matrix",
    "is_planar_z",
    "wrap_angle",
    "angular_distance",
    "tcp_pose",
    "build_tcp_poses",
    "poses_from_arrays",
    "poses_to_arrays",
]

_TWO_PI = 2.0 * math.pi


# --------------------------------------------------------------------------- #
# 基本旋转辅助函数
# --------------------------------------------------------------------------- #
def rotation_z(yaw: float) -> np.ndarray:
    """绕 ``z`` 轴旋转 ``yaw`` 弧度的旋转矩阵。"""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def yaw_from_matrix(rotation: np.ndarray) -> float:
    """提取平面旋转矩阵的 ``z`` 轴旋转角。"""
    return math.atan2(float(rotation[1, 0]), float(rotation[0, 0]))


def is_planar_z(rotation: np.ndarray, tol: float = 1e-9) -> bool:
    """若 ``rotation`` 是绕 ``z`` 轴的旋转（在 ``tol`` 容差内）则为 ``True``。"""
    r = np.asarray(rotation, dtype=float)
    off_plane = max(
        abs(r[0, 2]), abs(r[1, 2]), abs(r[2, 0]), abs(r[2, 1]), abs(r[2, 2] - 1.0)
    )
    return bool(off_plane <= tol)


def wrap_angle(angle):
    """把角度规整到 ``[-pi, pi)`` 区间；标量与数组均可接受。"""
    wrapped = (np.asarray(angle, dtype=float) + math.pi) % _TWO_PI - math.pi
    return float(wrapped) if wrapped.ndim == 0 else wrapped


def angular_distance(a, b):
    """弧度制下最短角度差的绝对值 ``|wrap(a - b)|``。"""
    return np.abs(wrap_angle(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))


# --------------------------------------------------------------------------- #
# 位姿
# --------------------------------------------------------------------------- #
@dataclass(frozen=True, eq=False)
class Pose:
    """刚体位姿 ``(R, p)``，``R`` 为 3x3 旋转矩阵，``p`` 为 3 维向量。

    实例不可变且构造开销很小；繁重的向量化计算应交给
    :func:`build_tcp_poses`，而不要对 :class:`Pose` 对象做循环。
    """

    position: np.ndarray
    rotation: np.ndarray

    def __post_init__(self) -> None:
        pos = np.asarray(self.position, dtype=float)
        rot = np.asarray(self.rotation, dtype=float)
        if pos.size != 3:
            raise ValueError(f"Pose.position must have 3 entries, got {pos.size}")
        if rot.shape != (3, 3):
            raise ValueError(f"Pose.rotation must be 3x3, got shape {rot.shape}")
        object.__setattr__(self, "position", pos.reshape(3).copy())
        object.__setattr__(self, "rotation", rot.copy())

    # ------------------------------------------------------------- 构造工厂
    @classmethod
    def identity(cls) -> "Pose":
        """单位位姿。"""
        return cls(np.zeros(3), np.eye(3))

    @classmethod
    def translation(cls, x: float, y: float, z: float) -> "Pose":
        """纯平移，不含旋转。"""
        return cls(np.array([x, y, z], dtype=float), np.eye(3))

    @classmethod
    def from_xyz_yaw(cls, x: float, y: float, z: float, yaw_rad: float) -> "Pose":
        """由位置与弧度制的 ``z`` 轴旋转构造平面位姿。"""
        return cls(np.array([x, y, z], dtype=float), rotation_z(yaw_rad))

    @classmethod
    def from_xyz_yaw_deg(cls, x: float, y: float, z: float, yaw_deg: float) -> "Pose":
        """由位置与角度制的 ``z`` 轴旋转构造平面位姿。"""
        return cls.from_xyz_yaw(x, y, z, math.radians(yaw_deg))

    @classmethod
    def from_matrix(cls, matrix: np.ndarray) -> "Pose":
        """由 4x4 齐次矩阵或 3x4 的 ``[R | p]`` 分块构造。"""
        m = np.asarray(matrix, dtype=float)
        if m.shape == (4, 4):
            return cls(m[:3, 3], m[:3, :3])
        if m.shape == (3, 4):
            return cls(m[:, 3], m[:, :3])
        raise ValueError(f"expected a 4x4 or 3x4 matrix, got shape {m.shape}")

    # ------------------------------------------------------------ 访问器
    @property
    def x(self) -> float:
        return float(self.position[0])

    @property
    def y(self) -> float:
        return float(self.position[1])

    @property
    def z(self) -> float:
        return float(self.position[2])

    @property
    def yaw(self) -> float:
        """弧度制的 ``z`` 轴旋转（要求旋转为平面旋转）。"""
        return yaw_from_matrix(self.rotation)

    @property
    def yaw_deg(self) -> float:
        """角度制的 ``z`` 轴旋转。"""
        return math.degrees(self.yaw)

    @property
    def matrix(self) -> np.ndarray:
        """本位姿的 4x4 齐次矩阵。"""
        m = np.eye(4)
        m[:3, :3] = self.rotation
        m[:3, 3] = self.position
        return m

    # ----------------------------------------------------------- 运算
    def compose(self, other: "Pose") -> "Pose":
        """``self ∘ other``：先施加 ``other``，再施加 ``self``。"""
        return Pose(
            self.position + self.rotation @ other.position,
            self.rotation @ other.rotation,
        )

    def __matmul__(self, other: "Pose") -> "Pose":
        return self.compose(other)

    def inverse(self) -> "Pose":
        """逆位姿 ``(R^T, -R^T p)``。"""
        rt = self.rotation.T
        return Pose(-rt @ self.position, rt)

    def transform_point(self, point: Sequence[float]) -> np.ndarray:
        """把点从局部坐标系映射到世界坐标系。"""
        p = np.asarray(point, dtype=float)
        if p.size != 3:
            raise ValueError("point must have 3 entries")
        return self.rotation @ p.reshape(3) + self.position

    # -------------------------------------------------------------- 度量
    def distance_to(self, other: "Pose") -> float:
        """两个原点之间的欧氏距离。"""
        return float(np.linalg.norm(self.position - other.position))

    def angular_distance_to(self, other: "Pose") -> float:
        """两个 ``z`` 轴旋转之间的最短角度差。"""
        return float(angular_distance(self.yaw, other.yaw))

    def is_close(self, other: "Pose", rtol: float = 1e-9, atol: float = 1e-9) -> bool:
        """近似相等判断，供测试套件使用。"""
        return bool(
            np.allclose(self.position, other.position, rtol=rtol, atol=atol)
            and np.allclose(self.rotation, other.rotation, rtol=rtol, atol=atol)
        )

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Pose) and self.is_close(other)

    def __repr__(self) -> str:  # pragma: no cover - 仅用于展示
        return (
            f"Pose(pos=({self.x:.4f}, {self.y:.4f}, {self.z:.4f}), "
            f"yaw_deg={self.yaw_deg:.4f})"
        )


# --------------------------------------------------------------------------- #
# (零件, 吸盘) 配对的 TCP 位姿
# --------------------------------------------------------------------------- #
def tcp_pose(part_pose: Pose, cup_offset: Pose) -> Pose:
    """``X_ij = T_i ∘ O_j^{-1}`` 的一般（基于矩阵）求值。

    用作校验向量化内核的参考实现；在热点循环中应优先使用
    :func:`build_tcp_poses`。
    """
    return part_pose.compose(cup_offset.inverse())


def build_tcp_poses(
    part_poses: Sequence[Pose], cup_offsets: Sequence[Pose]
) -> Tuple[np.ndarray, np.ndarray]:
    """针对每个 ``(零件, 吸盘)`` 配对的向量化 TCP 位姿——式 (2)。

    返回
    -------
    positions:
        形状为 ``(P, M, 3)`` 的数组，吸盘 ``j`` 在零件 ``i`` 上的 TCP 位置为
        ``positions[i, j]``。
    yaws:
        形状为 ``(P, M)`` 的数组，给出对应的 TCP ``z`` 轴旋转（弧度制，
        ``theta_i - phi_j``）。

    抛出
    ------
    NotImplementedError
        若任一位姿携带非平面旋转。把框架扩展到完整 6-DOF 位姿意味着要推广
        本内核（参见 ``docs/extension_points.md``）；一般形式可通过
        :func:`tcp_pose` 获得。
    """
    parts = list(part_poses)
    cups = list(cup_offsets)
    for label, poses in (("part", parts), ("cup offset", cups)):
        for index, pose in enumerate(poses):
            if not is_planar_z(pose.rotation):
                raise NotImplementedError(
                    f"{label} {index} carries a non-planar rotation; "
                    "build_tcp_poses{} currently implements the planar kernel. "
                    "Use msgrp.core.geometry.tcp_pose for the general form."
                )

    n_parts, n_cups = len(parts), len(cups)
    part_pos = np.zeros((n_parts, 3))
    part_yaw = np.zeros(n_parts)
    cup_pos = np.zeros((n_cups, 3))
    cup_yaw = np.zeros(n_cups)
    for i, pose in enumerate(parts):
        part_pos[i] = pose.position
        part_yaw[i] = pose.yaw
    for j, pose in enumerate(cups):
        cup_pos[j] = pose.position
        cup_yaw[j] = pose.yaw

    theta = part_yaw[:, None] - cup_yaw[None, :]              # (P, M)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    cx = cup_pos[None, :, 0]
    cy = cup_pos[None, :, 1]
    cz = cup_pos[None, :, 2]

    x = part_pos[:, None, 0] - (cx * cos_t - cy * sin_t)
    y = part_pos[:, None, 1] - (cx * sin_t + cy * cos_t)
    z = part_pos[:, None, 2] - cz
    positions = np.stack([x, y, z], axis=-1)
    return positions, theta


def poses_from_arrays(positions: np.ndarray, yaws: np.ndarray) -> List[Pose]:
    """由可广播的位置/偏航角数组构造平面 :class:`Pose` 对象。"""
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)
    yaw = np.asarray(yaws, dtype=float).reshape(-1)
    if pos.shape[0] != yaw.shape[0]:
        raise ValueError("positions and yaws must have the same length")
    return [Pose.from_xyz_yaw(p[0], p[1], p[2], t) for p, t in zip(pos, yaw)]


def poses_to_arrays(poses: Iterable[Pose]) -> Tuple[np.ndarray, np.ndarray]:
    """:func:`poses_from_arrays` 的逆操作。"""
    items = list(poses)
    positions = np.zeros((len(items), 3))
    yaws = np.zeros(len(items))
    for index, pose in enumerate(items):
        positions[index] = pose.position
        yaws[index] = pose.yaw
    return positions, yaws
