"""几何、代价模型与路径代价工具。"""

from __future__ import annotations

import math
import unittest

import numpy as np

from msgrp.core.cost_models import (
    COST_MODELS,
    EuclideanCost,
    MotionTimeCost,
    TrapezoidalTimeCost,
    WeightedTimeCost,
)
from msgrp.core.geometry import (
    Pose,
    angular_distance,
    build_tcp_poses,
    is_planar_z,
    rotation_z,
    tcp_pose,
    wrap_angle,
)
from msgrp.core.paths import cycle_cost, pairwise_step_matrix, path_cost, step_array
from msgrp.core.types import MotionConfig


class TestPose(unittest.TestCase):
    """刚体位姿代数。"""

    def test_compose_and_inverse(self) -> None:
        a = Pose.from_xyz_yaw_deg(10.0, -5.0, 2.0, 30.0)
        b = Pose.from_xyz_yaw_deg(3.0, 4.0, -1.0, -70.0)
        composed = a.compose(b)
        self.assertTrue(composed.compose(b.inverse()).is_close(a))
        self.assertTrue(a.compose(a.inverse()).is_close(Pose.identity()))

    def test_transform_point_matches_composition(self) -> None:
        pose = Pose.from_xyz_yaw_deg(1.0, 2.0, 3.0, 90.0)
        point = np.array([1.0, 0.0, 0.0])
        expected = pose.compose(Pose.translation(*point)).position
        self.assertTrue(np.allclose(pose.transform_point(point), expected))

    def test_yaw_and_wrapping(self) -> None:
        pose = Pose.from_xyz_yaw_deg(0.0, 0.0, 0.0, 190.0)
        self.assertAlmostEqual(pose.yaw_deg, -170.0, places=9)
        # 角度归一化区间为 [-pi, pi)：3*pi 映射到 -pi
        self.assertAlmostEqual(abs(wrap_angle(3 * math.pi)), math.pi, places=9)
        self.assertAlmostEqual(angular_distance(0.1, 2 * math.pi - 0.1), 0.2, places=9)
        self.assertAlmostEqual(float(wrap_angle(np.array([0.0, 7.0]))[1]), 7.0 - 2 * math.pi, places=9)

    def test_non_planar_detection(self) -> None:
        self.assertTrue(is_planar_z(rotation_z(1.3)))
        tilt_x = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
        self.assertFalse(is_planar_z(tilt_x))
        self.assertFalse(is_planar_z(rotation_z(0.4) @ tilt_x))


class TestTcpPose(unittest.TestCase):
    """(零件, 吸盘) 耦合关系——式 (1) 与向量化内核的一致性。"""

    def setUp(self) -> None:
        rng = np.random.default_rng(11)
        self.parts = [
            Pose.from_xyz_yaw_deg(
                float(rng.uniform(-50, 50)),
                float(rng.uniform(-50, 50)),
                float(rng.uniform(0, 5)),
                float(rng.uniform(-180, 180)),
            )
            for _ in range(4)
        ]
        self.cups = [
            Pose.from_xyz_yaw_deg(
                float(rng.uniform(-30, 30)),
                float(rng.uniform(-30, 30)),
                float(rng.uniform(-2, 2)),
                float(rng.uniform(-180, 180)),
            )
            for _ in range(3)
        ]

    def test_vectorised_matches_general(self) -> None:
        positions, yaws = build_tcp_poses(self.parts, self.cups)
        for i, part in enumerate(self.parts):
            for j, cup in enumerate(self.cups):
                general = tcp_pose(part, cup)
                self.assertTrue(
                    np.allclose(general.position, positions[i, j], atol=1e-12),
                    msg=f"position mismatch at ({i}, {j})",
                )
                self.assertAlmostEqual(
                    float(wrap_angle(general.yaw - yaws[i, j])), 0.0, places=12
                )

    def test_legacy_closed_form(self) -> None:
        """必须精确复现旧流程所用的表达式。"""
        part = Pose.from_xyz_yaw_deg(83.6561, -237.4946, 0.0, -80.9894)
        cup = Pose.translation(40.0, 40.0, 0.0)
        theta = math.radians(-80.9894)
        expected = np.array(
            [
                83.6561 + (-40.0 * math.cos(theta) + 40.0 * math.sin(theta)),
                -237.4946 + (-40.0 * math.sin(theta) - 40.0 * math.cos(theta)),
                0.0,
            ]
        )
        self.assertTrue(np.allclose(tcp_pose(part, cup).position, expected, atol=1e-9))

    def test_non_planar_cup_is_rejected(self) -> None:
        tilt_x = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
        with self.assertRaises(NotImplementedError):
            build_tcp_poses(self.parts, [Pose(np.zeros(3), tilt_x)])


class TestCostModels(unittest.TestCase):
    """代价模型注册表与公式。"""

    def test_registry_contains_bundled_models(self) -> None:
        for name in ("euclidean", "motion_time", "weighted_time", "trapezoidal_time"):
            self.assertIn(name, COST_MODELS)

    def test_euclidean_is_a_metric_on_positions(self) -> None:
        model = EuclideanCost()
        a = np.array([0.0, 0.0, 0.0])
        b = np.array([3.0, 4.0, 0.0])
        self.assertAlmostEqual(float(model.step(a, 0.0, b, 0.0)), 5.0)
        self.assertAlmostEqual(float(model.step(b, 0.0, a, 0.0)), 5.0)
        self.assertAlmostEqual(float(model.step(a, 0.0, a, 0.9)), 0.0)

    def test_motion_time_is_the_slower_axis(self) -> None:
        model = MotionTimeCost(v_linear=100.0, v_angular=1.0).bind(MotionConfig())
        a = np.zeros(3)
        b = np.array([300.0, 0.0, 0.0])
        # 平移 3 s，旋转 pi/2 = 1.57 s -> 该动作耗时 3 s
        self.assertAlmostEqual(float(model.step(a, 0.0, b, math.pi / 2)), 3.0, places=9)
        # 旋转 2 s 主导了 1 s 的平移
        self.assertAlmostEqual(
            float(model.step(a, 0.0, np.array([100.0, 0.0, 0.0]), 2.0)), 2.0, places=9
        )
        # 角度会归一化：4 rad 等价于 2*pi - 4 rad
        self.assertAlmostEqual(
            float(model.step(a, 0.0, np.zeros(3), 4.0)), 2 * math.pi - 4.0, places=9
        )

    def test_motion_time_binds_motion_config(self) -> None:
        model = MotionTimeCost().bind(MotionConfig(v_linear=10.0, v_angular=2.0))
        self.assertEqual(model.v_linear, 10.0)
        self.assertEqual(model.v_angular, 2.0)

    def test_weighted_time(self) -> None:
        model = WeightedTimeCost(v_linear=10.0, v_angular=1.0, w_trans=2.0, w_rot=1.0)
        value = float(model.step(np.zeros(3), 0.0, np.array([10.0, 0.0, 0.0]), 1.0))
        self.assertAlmostEqual(value, 2.0 * 1.0 + 1.0 * 1.0, places=9)

    def test_trapezoidal_profile_known_values(self) -> None:
        # 三角形速度曲线：d = 0.5 < v^2/a = 100 -> 2*sqrt(d/a)
        self.assertAlmostEqual(
            float(TrapezoidalTimeCost.profile_time(0.5, 10.0, 1.0)),
            2.0 * math.sqrt(0.5),
            places=9,
        )
        # 梯形速度曲线：d = 200 > v^2/a = 100 -> d/v + v/a = 20 + 10
        self.assertAlmostEqual(
            float(TrapezoidalTimeCost.profile_time(200.0, 10.0, 1.0)), 30.0, places=9
        )
        # 两个分支在临界距离处相接
        critical = 10.0 * 10.0 / 1.0
        self.assertAlmostEqual(
            float(TrapezoidalTimeCost.profile_time(critical, 10.0, 1.0)),
            2.0 * math.sqrt(critical / 1.0),
            places=9,
        )

    def test_registry_build_with_params(self) -> None:
        model = COST_MODELS.build({"name": "motion_time", "params": {"v_linear": 7.0}})
        self.assertIsInstance(model, MotionTimeCost)
        self.assertEqual(model.v_linear, 7.0)


class TestPathCost(unittest.TestCase):
    """轨迹代价核算。"""

    def test_path_and_cycle_cost(self) -> None:
        model = EuclideanCost()
        positions = np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [3.0, 4.0, 12.0]])
        self.assertAlmostEqual(path_cost(model, positions), 5.0 + 12.0)
        total = cycle_cost(model, positions, home_position=[0.0, 0.0, 0.0])
        self.assertAlmostEqual(total, 0.0 + 5.0 + 12.0 + 13.0)

    def test_step_array_length(self) -> None:
        model = EuclideanCost()
        positions = np.zeros((4, 3))
        self.assertEqual(len(step_array(model, positions)), 3)
        self.assertEqual(len(step_array(model, np.zeros((1, 3)))), 0)

    def test_pairwise_matrix_is_symmetric_with_zero_diagonal(self) -> None:
        model = EuclideanCost()
        rng = np.random.default_rng(3)
        positions = rng.uniform(-10, 10, size=(5, 3))
        matrix = pairwise_step_matrix(model, positions)
        self.assertTrue(np.allclose(matrix, matrix.T))
        self.assertTrue(np.allclose(np.diag(matrix), 0.0))


if __name__ == "__main__":
    unittest.main()
