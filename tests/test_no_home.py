"""``no_home``（一次性抓取、无复位点）口径的记账、下界与校验。

这一组测试把新口径的三条性质固定下来：

1. **记账**：不存在复位位 ⇒ 进入/退出项恒为 0，真实目标 = 逐片段内部代价 + 衔接项。
2. **下界必须与口径匹配**：含"最便宜进入/退出"的旧下界在 ``no_home`` 下会大于真实
   代价（实测反例：1 个零件、1 个吸盘时真实代价为 0 而旧界给出近千的值）。因此旧界
   必须拒绝工作，新界 ``no_home_mst`` 必须有效。
3. **双射**：片段数必须等于吸盘组数，否则阶段 3 报告不可行（而不是给出一个"有组没
   被用到"的解）。
"""

from __future__ import annotations

import unittest

import numpy as np

from msgrp.core.cost_models import EuclideanCost
from msgrp.core.geometry import Pose
from msgrp.core.instance import Instance
from msgrp.core.types import CostRegime, Cup, CupGroup, MotionConfig, Part
from msgrp.data import InstanceConfig, generate_instance
from msgrp.decomposition.clustering import ClusterBlockClusterer, SequentialClusterer
from msgrp.decomposition.interfaces import PartitionResult
from msgrp.evaluation import (
    Evaluator,
    MstRelaxationBound,
    NoHomeMstBound,
    TrivialBound,
    partition_from_solution,
    verify_solution,
)


def one_pass_instance(n_parts: int = 12, n_groups: int = 2, cols: int = 2, rows: int = 3, seed: int = 5) -> Instance:
    """小规模的一次性抓取实例（``n_parts <= n_cups``）。"""
    return generate_instance(
        InstanceConfig(
            name=f"one_pass_{n_parts}",
            seed=seed,
            n_groups=n_groups,
            cup_cols=cols,
            cup_rows=rows,
            part_layout="numpy_uniform",
            n_parts=n_parts,
            field_size=(300.0, 300.0),
            home=(-200.0, 0.0, 200.0),
        )
    )


class TestNoHomeAccounting(unittest.TestCase):
    """无复位点的成本核算。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.instance = one_pass_instance()
        cls.evaluator = Evaluator(
            cls.instance, EuclideanCost(), regime="no_home", clusterer=SequentialClusterer()
        )
        cls.solution = cls.evaluator.evaluate()

    def test_regime_parses(self) -> None:
        self.assertIs(CostRegime.from_value("no_home"), CostRegime.NO_HOME)
        self.assertIs(CostRegime.from_value(CostRegime.NO_HOME), CostRegime.NO_HOME)

    def test_no_entry_or_exit_terms(self) -> None:
        for round_solution in self.solution.rounds:
            self.assertEqual(round_solution.entry, 0.0)
            self.assertEqual(round_solution.exit, 0.0)

    def test_first_round_has_no_connection(self) -> None:
        self.assertEqual(self.solution.rounds[0].connection, 0.0)

    def test_total_equals_internal_plus_connections(self) -> None:
        detail = self.solution.cost_breakdown
        self.assertEqual(detail["entry"], 0.0)
        self.assertEqual(detail["exit"], 0.0)
        self.assertAlmostEqual(
            self.solution.total_cost, detail["internal"] + detail["connection"], places=9
        )

    def test_solution_is_independently_verifiable(self) -> None:
        report = verify_solution(
            self.instance,
            self.evaluator.cost_model,
            self.solution,
            tables=self.evaluator.tables,
        )
        self.assertTrue(report.ok, msg=report.messages)

    def test_verification_catches_a_wrong_regime(self) -> None:
        """用 ``per_round`` 回放 ``no_home`` 解必须报错（口径是解的一部分）。"""
        report = verify_solution(
            self.instance,
            self.evaluator.cost_model,
            self.solution,
            regime="per_round",
            tables=self.evaluator.tables,
        )
        self.assertFalse(report.ok)

    def test_reversal_symmetry(self) -> None:
        """整体倒序后成本不变——解空间有一半是镜像重复。"""
        reversed_sequence = []
        for round_solution in reversed(self.solution.rounds):
            reversed_sequence.extend(reversed(round_solution.part_ids))
        cost = self.evaluator.evaluate(reversed_sequence).total_cost
        self.assertAlmostEqual(cost, self.solution.total_cost, places=6)


class TestNoHomeBijection(unittest.TestCase):
    """片段数必须等于吸盘组数。"""

    def test_wrong_segment_count_is_infeasible(self) -> None:
        instance = one_pass_instance(n_parts=12, n_groups=2)
        evaluator = Evaluator(instance, EuclideanCost(), regime="no_home")
        # 3 个片段 vs 2 个组：不存在双射
        partition = PartitionResult(
            segments=((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11))
        )
        solution = evaluator.evaluate(partition=partition)
        self.assertFalse(solution.feasible)
        self.assertEqual(solution.total_cost, float("inf"))

    def test_matching_segment_count_is_feasible(self) -> None:
        instance = one_pass_instance(n_parts=12, n_groups=2)
        evaluator = Evaluator(instance, EuclideanCost(), regime="no_home")
        partition = PartitionResult(
            segments=((0, 1, 2, 3, 4, 5), (6, 7, 8, 9, 10, 11))
        )
        solution = evaluator.evaluate(partition=partition)
        self.assertTrue(solution.feasible)
        used = {round_solution.group_id for round_solution in solution.rounds}
        self.assertEqual(len(used), instance.n_groups)

    def test_instance_capacity_helpers(self) -> None:
        instance = one_pass_instance(n_parts=12, n_groups=2, cols=2, rows=3)
        self.assertTrue(instance.fits_single_pass)  # 12 零件 / 12 吸盘
        self.assertEqual(instance.single_pass_segment_capacity, min(6, 6))


class TestNoHomeBounds(unittest.TestCase):
    """下界必须与口径匹配，否则会静默失效。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.instance = one_pass_instance(n_parts=8, n_groups=2, cols=2, rows=2)
        cls.evaluator = Evaluator(
            cls.instance, EuclideanCost(), regime="no_home", clusterer=SequentialClusterer()
        )
        cls.solution = cls.evaluator.evaluate()
        cls.partition = partition_from_solution(cls.solution)

    def test_home_based_bounds_refuse_no_home(self) -> None:
        for bound in (TrivialBound(), MstRelaxationBound()):
            result = bound.compute(
                self.instance,
                self.evaluator.cost_model,
                self.partition,
                tables=self.evaluator.tables,
                regime="no_home",
            )
            self.assertFalse(result.valid, msg=bound.name)
            self.assertIn("reason", result.notes)

    def test_no_home_bound_is_valid(self) -> None:
        result = NoHomeMstBound().compute(
            self.instance,
            self.evaluator.cost_model,
            self.partition,
            tables=self.evaluator.tables,
            regime="no_home",
        )
        self.assertTrue(result.valid)
        self.assertGreaterEqual(result.value, 0.0)
        self.assertLessEqual(result.value, self.solution.total_cost + 1e-6)

    def test_no_home_bound_refuses_home_regimes(self) -> None:
        result = NoHomeMstBound().compute(
            self.instance,
            self.evaluator.cost_model,
            self.partition,
            tables=self.evaluator.tables,
            regime="per_round",
        )
        self.assertFalse(result.valid)

    def test_single_part_counterexample(self) -> None:
        """回归：1 零件、1 吸盘、无复位点 ⇒ 真实代价 0，旧下界必须不再返回正值。"""
        instance = Instance(
            name="single",
            parts=[Part(id=0, pose=Pose.from_xyz_yaw_deg(100.0, 0.0, 0.0, 0.0))],
            cups=[Cup(id=0, offset=Pose.translation(0.0, 0.0, 0.0), group_id=0)],
            cup_groups=[CupGroup(id=0, cup_ids=(0,))],
            home=Pose.translation(-350.0, 0.0, 200.0),
            motion=MotionConfig(),
        )
        model = EuclideanCost()
        partition = [(0,)]
        for bound in (TrivialBound(), MstRelaxationBound()):
            legacy = bound.compute(instance, model, partition, regime=None)
            self.assertGreater(legacy.value, 0.0)  # 旧口径下确实非零
            guarded = bound.compute(instance, model, partition, regime="no_home")
            self.assertFalse(guarded.valid)
        fresh = NoHomeMstBound().compute(
            instance, model, partition, regime="no_home"
        )
        self.assertTrue(fresh.valid)
        self.assertAlmostEqual(fresh.value, 0.0)

    def test_no_home_bound_matches_brute_force_optimum(self) -> None:
        """小实例上：下界 <= 穷举最优，且新界在两种口径下都成立。"""
        from msgrp.evaluation import brute_force_plan

        instance = one_pass_instance(n_parts=4, n_groups=1, cols=2, rows=2)
        evaluator = Evaluator(
            instance, EuclideanCost(), regime="no_home", clusterer=SequentialClusterer()
        )
        optimum, _ = brute_force_plan(
            instance, evaluator.cost_model, regime="no_home", max_parts=4
        )
        solution = evaluator.evaluate()
        partition = partition_from_solution(solution)
        bound = NoHomeMstBound().compute(
            instance,
            evaluator.cost_model,
            partition,
            tables=evaluator.tables,
            regime="no_home",
        )
        self.assertTrue(bound.valid)
        self.assertLessEqual(bound.value, optimum + 1e-6)
        self.assertLessEqual(bound.value, solution.total_cost + 1e-6)


class TestClusterBlockClusterer(unittest.TestCase):
    """块聚类器：投影 / 严格两种模式。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.instance = one_pass_instance(n_parts=12, n_groups=2)
        cls.rng = np.random.default_rng(0)

    def test_canonical_partition_has_one_segment_per_group(self) -> None:
        clusterer = ClusterBlockClusterer(seed=0)
        partition = clusterer.partition(self.instance)
        self.assertEqual(partition.n_segments, self.instance.n_groups)

    def test_projection_makes_any_permutation_contiguous(self) -> None:
        clusterer = ClusterBlockClusterer(seed=0)
        for _ in range(4):
            order = [int(p) for p in self.rng.permutation(self.instance.part_ids)]
            partition = clusterer.partition(self.instance, order)
            self.assertEqual(partition.n_segments, self.instance.n_groups)
            self.assertTrue(partition.meta["contiguous"])
            # 片段是排列的子序列，且整体仍是完整排列
            flat = [pid for segment in partition.segments for pid in segment]
            self.assertEqual(sorted(flat), sorted(self.instance.part_ids))

    def test_strict_mode_reports_extra_segments(self) -> None:
        clusterer = ClusterBlockClusterer(seed=0, repair=False)
        canonical = clusterer.partition(self.instance)
        # 把两个簇的零件交错：严格切分必然切出多于 K 个片段
        interleaved = []
        for a, b in zip(canonical.segments[0], canonical.segments[1]):
            interleaved.extend([a, b])
        partition = clusterer.partition(self.instance, interleaved)
        self.assertGreater(partition.n_segments, self.instance.n_groups)

    def test_projection_is_stable(self) -> None:
        """投影后再投影不变（幂等），保证搜索的候选语义稳定。"""
        clusterer = ClusterBlockClusterer(seed=0)
        order = [int(p) for p in self.rng.permutation(self.instance.part_ids)]
        once = clusterer.partition(self.instance, order)
        flat = [pid for segment in once.segments for pid in segment]
        twice = clusterer.partition(self.instance, flat)
        self.assertEqual(tuple(once.segments), tuple(twice.segments))


if __name__ == "__main__":
    unittest.main()
