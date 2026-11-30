"""端到端流程：精确性、成本口径、校验与旧结果复现。"""

from __future__ import annotations

import unittest

import numpy as np

from msgrp.core.cost_models import EuclideanCost
from msgrp.core.types import CostRegime
from msgrp.data import LEGACY_PRODUCTION_HOME, InstanceConfig, generate_instance, load_instance, load_solution
from msgrp.decomposition.clustering import SequentialClusterer, SingleRoundClusterer
from msgrp.evaluation import (
    Evaluator,
    brute_force_plan,
    verify_solution,
)

from .support import LEGACY_INSTANCE, LEGACY_RESULT, random_instance

LEGACY_CONFIG = dict(
    name="legacy_30",
    seed=42,
    n_groups=5,
    cup_cols=2,
    cup_rows=3,
    part_layout="legacy_uniform",
    field_size=(600.0, 500.0),
    home=LEGACY_PRODUCTION_HOME,
)


class TestPipelineExactness(unittest.TestCase):
    """对极小规模实例，流程必须达到暴力枚举的全局最优。"""

    def test_matches_brute_force_optimum(self) -> None:
        rng = np.random.default_rng(2024)
        model = EuclideanCost()
        for _ in range(4):
            instance = random_instance(rng, n_parts=4, n_cups=4, n_groups=2)
            optimum, reference = brute_force_plan(
                instance, model, round_sizes=(2, 2), max_parts=4
            )
            sequence = [pid for r in reference.rounds for pid in r.part_ids]
            evaluator = Evaluator(instance, model, clusterer=SequentialClusterer(capacity=2))
            solution = evaluator.evaluate(sequence)
            self.assertAlmostEqual(solution.total_cost, optimum, places=6)

    def test_single_round_optimum(self) -> None:
        rng = np.random.default_rng(77)
        model = EuclideanCost()
        instance = random_instance(rng, n_parts=5, n_cups=5, n_groups=1)
        optimum, reference = brute_force_plan(instance, model, max_parts=5)
        sequence = [pid for r in reference.rounds for pid in r.part_ids]
        evaluator = Evaluator(instance, model, clusterer=SingleRoundClusterer())
        solution = evaluator.evaluate(sequence)
        self.assertAlmostEqual(solution.total_cost, optimum, places=6)


class TestCostRegimes(unittest.TestCase):
    """PER_ROUND 与 CONTINUOUS 两种成本口径的核算。"""

    def setUp(self) -> None:
        rng = np.random.default_rng(5)
        self.instance = random_instance(rng, n_parts=6, n_cups=6, n_groups=2)
        self.model = EuclideanCost()

    def test_per_round_uses_home_twice_per_round(self) -> None:
        evaluator = Evaluator(self.instance, self.model, regime=CostRegime.PER_ROUND)
        solution = evaluator.evaluate()
        self.assertTrue(solution.feasible)
        for round_solution in solution.rounds:
            self.assertGreater(round_solution.entry, 0.0)
            self.assertGreater(round_solution.exit, 0.0)
            self.assertEqual(round_solution.connection, 0.0)

    def test_continuous_chains_rounds(self) -> None:
        evaluator = Evaluator(self.instance, self.model, regime=CostRegime.CONTINUOUS)
        solution = evaluator.evaluate()
        self.assertTrue(solution.feasible)
        self.assertGreater(solution.rounds[-1].exit, 0.0)  # 只有规划结束才回复位位
        self.assertEqual(solution.rounds[0].connection, 0.0)
        for round_solution in solution.rounds[:-1]:
            self.assertEqual(round_solution.exit, 0.0)
        for round_solution in solution.rounds[1:]:
            self.assertGreater(round_solution.connection, 0.0)
            self.assertEqual(round_solution.entry, 0.0)
        for round_solution in solution.rounds[1:-1]:
            self.assertEqual(round_solution.exit, 0.0)

    def test_single_round_regimes_coincide(self) -> None:
        rng = np.random.default_rng(9)
        instance = random_instance(rng, n_parts=4, n_cups=4, n_groups=1)
        per_round = Evaluator(instance, self.model, clusterer=SingleRoundClusterer()).evaluate()
        continuous = Evaluator(
            instance,
            self.model,
            clusterer=SingleRoundClusterer(),
            regime=CostRegime.CONTINUOUS,
        ).evaluate()
        self.assertAlmostEqual(per_round.total_cost, continuous.total_cost, places=9)

    def test_continuous_is_cheaper_on_the_same_sequence(self) -> None:
        """去掉重复的复位位行程只会降低代价（三角不等式）。"""
        sequence = tuple(self.instance.part_ids)
        per_round = Evaluator(
            self.instance, self.model, regime=CostRegime.PER_ROUND
        ).evaluate(sequence)
        continuous = Evaluator(
            self.instance, self.model, regime=CostRegime.CONTINUOUS
        ).evaluate(sequence)
        self.assertLessEqual(continuous.total_cost, per_round.total_cost)


class TestVerification(unittest.TestCase):
    """独立重算必须能发现被篡改的解。"""

    def setUp(self) -> None:
        rng = np.random.default_rng(15)
        self.instance = random_instance(rng, n_parts=6, n_cups=6, n_groups=2)
        self.model = EuclideanCost()
        self.evaluator = Evaluator(self.instance, self.model)
        self.solution = self.evaluator.evaluate()

    def test_valid_solution_passes(self) -> None:
        report = verify_solution(self.instance, self.model, self.solution)
        self.assertTrue(report.ok, msg=str(report.messages))
        self.assertLess(report.max_delta, 1e-9)

    def test_tampered_cost_is_detected(self) -> None:
        self.solution.rounds[0].internal *= 1.5
        report = verify_solution(self.instance, self.model, self.solution)
        self.assertFalse(report.ok)
        self.assertTrue(any("internal" in message for message in report.messages))

    def test_missing_part_is_detected(self) -> None:
        self.solution.rounds = self.solution.rounds[:-1]
        report = verify_solution(self.instance, self.model, self.solution)
        self.assertFalse(report.ok)
        self.assertTrue(any("never picked" in message for message in report.messages))

    def test_infeasible_solution_is_reported(self) -> None:
        rng = np.random.default_rng(3)
        instance = random_instance(rng, n_parts=6, n_cups=5, n_groups=1)
        evaluator = Evaluator(instance, self.model)
        solution = evaluator.evaluate()
        self.assertFalse(solution.feasible)
        self.assertEqual(solution.total_cost, float("inf"))


@unittest.skipUnless(
    LEGACY_INSTANCE.exists() and LEGACY_RESULT.exists(), "legacy files not available"
)
class TestLegacyReproduction(unittest.TestCase):
    """本流程必须复现旧流程已公布的最优结果。"""

    def test_published_plan_and_cost_are_reproduced(self) -> None:
        instance = load_instance(LEGACY_INSTANCE, home=LEGACY_PRODUCTION_HOME)
        legacy = load_solution(LEGACY_RESULT)
        sequence = [pid for r in legacy.rounds for pid in r.part_ids]
        evaluator = Evaluator(instance, EuclideanCost(), clusterer=SequentialClusterer(capacity=6))
        solution = evaluator.evaluate(sequence)

        published = sum(r.meta["legacy_cost"] for r in legacy.rounds)
        self.assertAlmostEqual(solution.total_cost, published, places=6)
        # 并且逐轮次恢复出吸盘分配本身
        for mine, reference in zip(solution.rounds, legacy.rounds):
            self.assertEqual(list(mine.cup_ids), list(reference.cup_ids))
        report = verify_solution(instance, evaluator.cost_model, solution)
        self.assertTrue(report.ok, msg=str(report.messages))


class TestPipelineConfiguration(unittest.TestCase):
    """构件选择与不可行情形的处理。"""

    def test_from_config_builds_components(self) -> None:
        instance = generate_instance(InstanceConfig(name="cfg", seed=1, n_parts=6, n_groups=2))
        evaluator = Evaluator.from_config(
            instance,
            {
                "cost_model": {"name": "motion_time", "params": {"v_linear": 50.0, "v_angular": 1.0}},
                "regime": "per_round",
                "clusterer": "sequential",
            },
        )
        self.assertEqual(evaluator.cost_model.name, "motion_time")
        self.assertEqual(evaluator.clusterer.name, "sequential")
        solution = evaluator.evaluate()
        self.assertTrue(solution.feasible)

    def test_capacity_violation_yields_infeasible_solution(self) -> None:
        instance = generate_instance(
            InstanceConfig(name="tight", seed=1, n_groups=2, cup_cols=2, cup_rows=2, n_parts=8)
        )
        evaluator = Evaluator(
            instance, EuclideanCost(), clusterer=SequentialClusterer(capacity=6)
        )
        solution = evaluator.evaluate()
        self.assertFalse(solution.feasible)


if __name__ == "__main__":
    unittest.main()
