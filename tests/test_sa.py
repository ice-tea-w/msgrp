"""``sa``（模拟退火）的契约测试。"""

from __future__ import annotations

import unittest

from msgrp.core.cost_models import EuclideanCost
from msgrp.data import InstanceConfig, generate_instance
from msgrp.evaluation import Evaluator
from msgrp.search import SEARCHERS, Budget
from msgrp.search.sa import SimulatedAnnealingSearch


class TestSimulatedAnnealing(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.instance = generate_instance(
            InstanceConfig(
                name="sa_probe",
                seed=6,
                n_groups=2,
                cup_cols=2,
                cup_rows=3,
                n_parts=12,
                field_size=(300.0, 300.0),
            )
        )
        cls.baseline = Evaluator(cls.instance, EuclideanCost()).evaluate().total_cost

    def test_registered_and_described(self) -> None:
        self.assertIn("sa", SEARCHERS.names())
        description = SimulatedAnnealingSearch(t0_ratio=0.02).describe()
        self.assertEqual(description["name"], "sa")
        self.assertAlmostEqual(description["t0_ratio"], 0.02)
        self.assertEqual(description["neighbour"], "mixed")

    def test_runs_within_budget_and_returns_a_permutation(self) -> None:
        result = SimulatedAnnealingSearch().solve(
            Evaluator(self.instance, EuclideanCost()), Budget(max_evaluations=40, seed=0)
        )
        self.assertTrue(result.feasible)
        self.assertLessEqual(result.evaluations, 40)
        self.assertEqual(sorted(result.best_sequence), sorted(self.instance.part_ids))

    def test_reproducible_for_a_seed(self) -> None:
        first = SimulatedAnnealingSearch().solve(
            Evaluator(self.instance, EuclideanCost()), Budget(max_evaluations=40, seed=4)
        )
        second = SimulatedAnnealingSearch().solve(
            Evaluator(self.instance, EuclideanCost()), Budget(max_evaluations=40, seed=4)
        )
        self.assertAlmostEqual(first.best_cost, second.best_cost, places=9)
        self.assertEqual(first.best_sequence, second.best_sequence)

    def test_zero_temperature_never_worse_than_identity(self) -> None:
        result = SimulatedAnnealingSearch(t0_ratio=0.0, t_end_ratio=0.0).solve(
            Evaluator(self.instance, EuclideanCost()), Budget(max_evaluations=60, seed=1)
        )
        self.assertLessEqual(result.best_cost, self.baseline + 1e-9)

    def test_swap_neighbour_variant_runs(self) -> None:
        result = SimulatedAnnealingSearch(neighbour="swap", reheat_after=0).solve(
            Evaluator(self.instance, EuclideanCost()), Budget(max_evaluations=30, seed=2)
        )
        self.assertTrue(result.feasible)

    def test_tiny_instance_does_not_crash(self) -> None:
        instance = generate_instance(
            InstanceConfig(
                name="sa_tiny",
                seed=1,
                n_groups=1,
                cup_cols=2,
                cup_rows=3,
                n_parts=1,
                field_size=(100.0, 100.0),
            )
        )
        result = SimulatedAnnealingSearch().solve(
            Evaluator(instance, EuclideanCost()), Budget(max_evaluations=8, seed=0)
        )
        self.assertTrue(result.feasible)
        self.assertEqual(len(result.best_sequence), 1)


if __name__ == "__main__":
    unittest.main()
