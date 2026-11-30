"""可认证下界：有效性、紧致度排序与不可行情形。"""

from __future__ import annotations

import unittest

import numpy as np

from msgrp.core.cost_models import EuclideanCost
from msgrp.decomposition.assignment import build_pose_tables
from msgrp.decomposition.clustering import SequentialClusterer
from msgrp.decomposition.interfaces import PartitionResult
from msgrp.evaluation import (
    LOWER_BOUNDS,
    Evaluator,
    MstRelaxationBound,
    TrivialBound,
    brute_force_plan,
)
from msgrp.evaluation.metrics import optimality_gap, price_of_decoupling

from .support import random_instance


class TestBoundValidity(unittest.TestCase):
    """任何下界都不得超过真实最优值。"""

    def test_bounds_never_exceed_the_optimum(self) -> None:
        rng = np.random.default_rng(303)
        model = EuclideanCost()
        for _ in range(8):
            instance = random_instance(rng, n_parts=4, n_cups=4, n_groups=2)
            optimum, reference = brute_force_plan(
                instance, model, round_sizes=(2, 2), max_parts=4
            )
            partition = PartitionResult(
                segments=tuple(r.part_ids for r in reference.rounds),
                group_ids=tuple(r.group_id for r in reference.rounds),
            )
            tables = build_pose_tables(instance)
            # 遍历**全部已注册**的下界：新写一个界只要注册进来，就自动被这组
            # 有效性断言认证（下界不得超过真值）。
            for name in LOWER_BOUNDS.names():
                bound = LOWER_BOUNDS.build(name)
                result = bound.compute(instance, model, partition, tables=tables)
                self.assertTrue(result.valid, msg=name)
                self.assertLessEqual(result.value, optimum + 1e-6, msg=name)

    def test_registered_bounds(self) -> None:
        """必需的下界必须在册；允许后续新增（如分配松弛）。"""
        for name in ("trivial", "mst_relaxation"):
            self.assertIn(name, LOWER_BOUNDS)
        self.assertIn("mst", LOWER_BOUNDS.build("mst_relaxation").describe()["name"])

    def test_mst_dominates_trivial(self) -> None:
        """加入路径项只会抬高下界。"""
        rng = np.random.default_rng(11)
        model = EuclideanCost()
        instance = random_instance(rng, n_parts=6, n_cups=6, n_groups=2)
        evaluator = Evaluator(instance, model)
        solution = evaluator.evaluate()
        partition = PartitionResult(
            segments=tuple(r.part_ids for r in solution.rounds),
            group_ids=tuple(r.group_id for r in solution.rounds),
        )
        tables = build_pose_tables(instance)
        trivial = TrivialBound().compute(instance, model, partition, tables=tables).value
        mst = MstRelaxationBound().compute(instance, model, partition, tables=tables).value
        self.assertGreaterEqual(mst + 1e-9, trivial)

    def test_restricting_to_the_assigned_group_tightens_the_bound(self) -> None:
        rng = np.random.default_rng(13)
        model = EuclideanCost()
        instance = random_instance(rng, n_parts=6, n_cups=6, n_groups=2)
        evaluator = Evaluator(instance, model)
        solution = evaluator.evaluate()
        segments = tuple(r.part_ids for r in solution.rounds)
        group_ids = tuple(r.group_id for r in solution.rounds)
        tables = build_pose_tables(instance)

        bound = MstRelaxationBound()
        unrestricted = bound.compute(
            instance, model, PartitionResult(segments=segments), tables=tables
        ).value
        restricted = bound.compute(
            instance,
            model,
            PartitionResult(segments=segments, group_ids=group_ids),
            tables=tables,
        ).value
        self.assertGreaterEqual(restricted + 1e-9, unrestricted)

    def test_partition_carried_group_map_is_used_by_default(self) -> None:
        """划分自带的 ``group_ids`` 必须被自动采用，否则界会系统性偏松。

        回归背景：早期版本忽略该字段，导致"直接传方案划分"（CLI 的调用方式）比
        "显式再传一遍映射"得到更松的界，gap 被系统性放大。
        """
        rng = np.random.default_rng(23)
        model = EuclideanCost()
        instance = random_instance(rng, n_parts=6, n_cups=6, n_groups=2)
        evaluator = Evaluator(instance, model)
        solution = evaluator.evaluate()
        segments = tuple(r.part_ids for r in solution.rounds)
        groups = tuple(r.group_id for r in solution.rounds)
        tables = build_pose_tables(instance)

        for bound in (TrivialBound(), MstRelaxationBound()):
            carried = bound.compute(
                instance,
                model,
                PartitionResult(segments=segments, group_ids=groups),
                tables=tables,
            ).value
            explicit = bound.compute(
                instance,
                model,
                PartitionResult(segments=segments),
                group_ids=groups,
                tables=tables,
            ).value
            unrestricted = bound.compute(
                instance, model, PartitionResult(segments=segments), tables=tables
            ).value
            self.assertAlmostEqual(carried, explicit, places=9, msg=bound.name)
            self.assertGreaterEqual(carried + 1e-9, unrestricted, msg=bound.name)

    def test_infeasible_partition_yields_invalid_bound(self) -> None:
        rng = np.random.default_rng(17)
        model = EuclideanCost()
        instance = random_instance(rng, n_parts=4, n_cups=2, n_groups=1)
        tables = build_pose_tables(instance)
        result = MstRelaxationBound().compute(
            instance, model, PartitionResult(segments=(tuple(instance.part_ids),)), tables=tables
        )
        self.assertFalse(result.valid)


class TestBoundsOnRealInstance(unittest.TestCase):
    """生产规模数据集上的下界与最优性间隙（gap）。"""

    def test_gap_is_finite_and_positive(self) -> None:
        instance = random_instance(np.random.default_rng(19), n_parts=12, n_cups=12, n_groups=2)
        model = EuclideanCost()
        evaluator = Evaluator(instance, model, clusterer=SequentialClusterer(capacity=6))
        solution = evaluator.evaluate()
        partition = PartitionResult(
            segments=tuple(r.part_ids for r in solution.rounds),
            group_ids=tuple(r.group_id for r in solution.rounds),
        )
        bound = MstRelaxationBound().compute(
            instance, model, partition, tables=evaluator.tables
        )
        gap = optimality_gap(bound.value, solution.total_cost)
        self.assertTrue(0.0 <= gap < float("inf"))
        self.assertLessEqual(bound.value, solution.total_cost + 1e-6)


class TestMetrics(unittest.TestCase):
    """指标辅助函数。"""

    def test_optimality_gap(self) -> None:
        self.assertAlmostEqual(optimality_gap(100.0, 110.0), 0.1)
        self.assertEqual(optimality_gap(0.0, 10.0), float("inf"))
        self.assertEqual(optimality_gap(10.0, float("inf")), float("inf"))

    def test_price_of_decoupling(self) -> None:
        self.assertAlmostEqual(price_of_decoupling(110.0, 100.0), 0.1)
        self.assertAlmostEqual(price_of_decoupling(100.0, 100.0), 0.0)
        self.assertEqual(price_of_decoupling(float("inf"), 100.0), float("inf"))


if __name__ == "__main__":
    unittest.main()
