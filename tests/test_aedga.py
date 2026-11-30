"""``aedga``（AEDGA 风格）的契约测试。"""

from __future__ import annotations

import unittest

from msgrp.core.cost_models import EuclideanCost
from msgrp.data import InstanceConfig, generate_instance
from msgrp.evaluation import Evaluator
from msgrp.search import SEARCHERS, Budget
from msgrp.search.aedga import AedgaSearch


class TestAedga(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.instance = generate_instance(
            InstanceConfig(
                name="aedga_probe",
                seed=9,
                n_groups=2,
                cup_cols=2,
                cup_rows=3,
                n_parts=12,
                field_size=(300.0, 300.0),
            )
        )

    def test_registered_and_described(self) -> None:
        self.assertIn("aedga", SEARCHERS.names())
        description = AedgaSearch(popsize=8, pm=0.4).describe()
        self.assertEqual(description["name"], "aedga")
        self.assertEqual(description["popsize"], 8)

    def test_returns_feasible_permutation_within_budget(self) -> None:
        result = AedgaSearch(popsize=8).solve(
            Evaluator(self.instance, EuclideanCost()),
            Budget(max_evaluations=80, seed=3),
        )
        self.assertTrue(result.feasible)
        self.assertLessEqual(result.evaluations, 80)
        self.assertEqual(sorted(result.best_sequence), sorted(self.instance.part_ids))

    def test_reproducible_for_a_seed(self) -> None:
        first = AedgaSearch(popsize=8).solve(
            Evaluator(self.instance, EuclideanCost()), Budget(max_evaluations=50, seed=2)
        )
        second = AedgaSearch(popsize=8).solve(
            Evaluator(self.instance, EuclideanCost()), Budget(max_evaluations=50, seed=2)
        )
        self.assertAlmostEqual(first.best_cost, second.best_cost, places=9)
        self.assertEqual(first.best_sequence, second.best_sequence)


if __name__ == "__main__":
    unittest.main()
