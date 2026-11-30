"""第一阶段（聚类 / 轮次划分）的契约测试。

覆盖：容量约束、零件覆盖完整性、空簇修复、目标函数可插拔性、确定性，
以及"目标函数必须真的影响结果"这一前提——聚类阶段的创新点全部依赖它。
"""

from __future__ import annotations

import unittest
import warnings

import numpy as np

from msgrp.core.cost_models import EuclideanCost
from msgrp.data import InstanceConfig, generate_instance
from msgrp.decomposition.clustering import (
    BalancedKMeansClusterer,
    GreedyCapacitatedClusterer,
    SequentialClusterer,
    SingleRoundClusterer,
    mst_length,
)
from msgrp.evaluation import Evaluator

from .support import random_instance


def small_instance(**overrides):
    """6 个零件 / 1 个吸盘组（6 个吸盘）：容量恰好等于零件数。"""
    config = dict(
        name="cluster_probe",
        seed=5,
        n_groups=1,
        cup_cols=2,
        cup_rows=3,
        n_parts=6,
        field_size=(300.0, 300.0),
    )
    config.update(overrides)
    return generate_instance(InstanceConfig(**config))


class TestSequential(unittest.TestCase):
    """顺序切分（旧有行为）。"""

    def test_capacity_and_coverage(self) -> None:
        instance = random_instance(np.random.default_rng(1), n_parts=7, n_cups=6, n_groups=2)
        partition = SequentialClusterer().partition(instance)
        self.assertEqual(partition.sizes, (3, 3, 1))
        self.assertEqual(sorted(partition.part_ids), sorted(instance.part_ids))

    def test_single_round_rejects_oversized_input(self) -> None:
        instance = random_instance(np.random.default_rng(2), n_parts=7, n_cups=6, n_groups=2)
        with self.assertRaises(ValueError):
            SingleRoundClusterer().partition(instance)


class TestBalancedKMeans(unittest.TestCase):
    """带容量约束的 k-means。"""

    def test_respects_capacity_and_covers_every_part(self) -> None:
        instance = random_instance(np.random.default_rng(3), n_parts=9, n_cups=9, n_groups=3)
        partition = BalancedKMeansClusterer(seed=0).partition(instance)
        self.assertLessEqual(max(partition.sizes), instance.capacity)
        self.assertEqual(sorted(partition.part_ids), sorted(instance.part_ids))

    def test_single_cluster_case_is_supported(self) -> None:
        """k=1、容量=零件数（只切分出一个轮次）不得触发空簇或 nan。"""
        instance = small_instance()
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # 任何 numpy 警告（如空切片均值）都算失败
            partition = BalancedKMeansClusterer(
                n_clusters=1, capacity=instance.n_parts, seed=0
            ).partition(instance)
        self.assertEqual(partition.sizes, (6,))

    def test_empty_cluster_repair_is_nan_free(self) -> None:
        """把一个"4 个空簇 + 严重超载"的标签直接喂给修复流程。"""
        instance = small_instance(n_parts=12, n_groups=2, cup_cols=2, cup_rows=3)
        clusterer = BalancedKMeansClusterer(n_clusters=2, capacity=6, seed=0)
        points = instance.part_xy
        labels = np.zeros(len(points), dtype=int)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            repaired = clusterer._repair_capacity(points, labels, k=2, capacity=6)
        counts = np.bincount(repaired, minlength=2)
        self.assertEqual(counts.tolist(), [6, 6])

    def test_infeasible_capacity_raises(self) -> None:
        instance = small_instance()
        clusterer = BalancedKMeansClusterer(n_clusters=2, capacity=2, seed=0)
        with self.assertRaises(ValueError):
            clusterer.partition(instance)

    def test_deterministic_for_a_seed(self) -> None:
        instance = small_instance(n_parts=12, n_groups=2, cup_cols=2, cup_rows=3)
        first = BalancedKMeansClusterer(n_clusters=2, capacity=6, seed=7).partition(instance)
        second = BalancedKMeansClusterer(n_clusters=2, capacity=6, seed=7).partition(instance)
        self.assertEqual(first.segments, second.segments)


class TestGreedyCapacitated(unittest.TestCase):
    """目标函数驱动的带容量聚类（创新点的改动口）。"""

    def setUp(self) -> None:
        self.instance = small_instance(n_parts=12, n_groups=2, cup_cols=2, cup_rows=3)

    def test_builtin_objectives_are_capacity_feasible(self) -> None:
        for objective in ("radius", "mst", "home_roundtrip", "round_proxy"):
            partition = GreedyCapacitatedClusterer(
                objective=objective, seed=0
            ).partition(self.instance)
            self.assertLessEqual(max(partition.sizes), self.instance.capacity, msg=objective)
            self.assertEqual(
                sorted(partition.part_ids), sorted(self.instance.part_ids), msg=objective
            )

    def test_custom_callable_objective_is_used(self) -> None:
        """自定义可调用目标必须被真正调用（创新点的注入方式）。"""
        calls = {"count": 0}

        def objective(points: np.ndarray, instance) -> float:
            calls["count"] += 1
            return float(np.max(np.linalg.norm(points - points.mean(axis=0), axis=1)))

        clusterer = GreedyCapacitatedClusterer(objective=objective, seed=0, n_iter=2)
        partition = clusterer.partition(self.instance)
        self.assertGreater(calls["count"], 0)
        self.assertLessEqual(max(partition.sizes), self.instance.capacity)

    def test_objective_changes_the_partition(self) -> None:
        """不同目标函数应给出不同的划分——否则"目标设计"这个创新点不成立。"""
        by_home = GreedyCapacitatedClusterer(objective="home_roundtrip", seed=0).partition(
            self.instance
        )
        by_mst = GreedyCapacitatedClusterer(objective="mst", seed=0).partition(self.instance)
        self.assertNotEqual(by_home.segments, by_mst.segments)

    def test_unknown_objective_raises(self) -> None:
        with self.assertRaises(ValueError):
            GreedyCapacitatedClusterer(objective="nope", seed=0).partition(self.instance)


class TestClusteringAffectsThePipeline(unittest.TestCase):
    """聚类必须真的影响最终成本（这是整个方向的前提）。"""

    def test_partition_changes_total_cost(self) -> None:
        instance = small_instance(n_parts=12, n_groups=2, cup_cols=2, cup_rows=3)
        cost_model = EuclideanCost()
        costs = {}
        for name, clusterer in (
            ("sequential", SequentialClusterer()),
            ("balanced_kmeans", BalancedKMeansClusterer(seed=0)),
            ("greedy_mst", GreedyCapacitatedClusterer(objective="mst", seed=0)),
        ):
            solution = Evaluator(instance, cost_model, clusterer=clusterer).evaluate()
            self.assertTrue(solution.feasible)
            costs[name] = solution.total_cost
        self.assertGreater(len(set(round(value, 6) for value in costs.values())), 1)


class TestMstLength(unittest.TestCase):
    """MST 辅助函数（下界与聚类目标都用它）。"""

    def test_known_values(self) -> None:
        points = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        self.assertAlmostEqual(mst_length(points), 2.0)
        self.assertEqual(mst_length(np.zeros((1, 2))), 0.0)


if __name__ == "__main__":
    unittest.main()
