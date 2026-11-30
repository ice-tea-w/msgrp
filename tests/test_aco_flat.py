"""``aco_flat``（不分簇的纯排列蚁群）的契约测试。"""

from __future__ import annotations

import unittest

import numpy as np

from msgrp.core.cost_models import EuclideanCost
from msgrp.data import InstanceConfig, generate_instance
from msgrp.evaluation import Evaluator
from msgrp.search import SEARCHERS, Budget
from msgrp.search.aco_flat import FlatAntColonySearch


class TestFlatAco(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.instance = generate_instance(
            InstanceConfig(
                name="aco_flat_probe",
                seed=5,
                n_groups=2,
                cup_cols=2,
                cup_rows=3,
                n_parts=12,
                field_size=(300.0, 300.0),
            )
        )

    def test_registered_and_described(self) -> None:
        self.assertIn("aco_flat", SEARCHERS.names())
        description = FlatAntColonySearch(ant_count=8).describe()
        self.assertEqual(description["name"], "aco_flat")
        self.assertEqual(description["ant_count"], 8)
        self.assertFalse(description["clustered"])

    def test_runs_within_budget_and_returns_a_permutation(self) -> None:
        result = FlatAntColonySearch(ant_count=8).solve(
            Evaluator(self.instance, EuclideanCost()), Budget(max_evaluations=40, seed=0)
        )
        self.assertTrue(result.feasible)
        self.assertLessEqual(result.evaluations, 40)
        self.assertEqual(sorted(result.best_sequence), sorted(self.instance.part_ids))

    def test_reproducible_for_a_seed(self) -> None:
        first = FlatAntColonySearch(ant_count=8).solve(
            Evaluator(self.instance, EuclideanCost()), Budget(max_evaluations=40, seed=3)
        )
        second = FlatAntColonySearch(ant_count=8).solve(
            Evaluator(self.instance, EuclideanCost()), Budget(max_evaluations=40, seed=3)
        )
        self.assertAlmostEqual(first.best_cost, second.best_cost, places=9)
        self.assertEqual(first.best_sequence, second.best_sequence)

    def test_tiny_instance_does_not_crash(self) -> None:
        instance = generate_instance(
            InstanceConfig(
                name="aco_flat_tiny",
                seed=1,
                n_groups=1,
                cup_cols=2,
                cup_rows=3,
                n_parts=1,
                field_size=(100.0, 100.0),
            )
        )
        result = FlatAntColonySearch().solve(
            Evaluator(instance, EuclideanCost()), Budget(max_evaluations=8, seed=0)
        )
        self.assertTrue(result.feasible)
        self.assertEqual(len(result.best_sequence), 1)

    def test_home_start_variant_runs(self) -> None:
        result = FlatAntColonySearch(start="home", ant_count=4).solve(
            Evaluator(self.instance, EuclideanCost()), Budget(max_evaluations=20, seed=1)
        )
        self.assertTrue(result.feasible)


if __name__ == "__main__":
    unittest.main()
