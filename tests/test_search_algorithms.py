"""外层搜索算法的统一契约测试。

所有注册在 ``SEARCHERS`` 里的算法（不管来自哪篇论文、哪种元启发式）都必须满足
同一套契约：预算内跑完、结果可行、给定种子可复现、不比零件编号顺序更差、
结果可序列化。这样"算法之间可比"就不是靠人工检查，而是靠测试保证。
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from msgrp.core.cost_models import EuclideanCost
from msgrp.data import InstanceConfig, generate_instance
from msgrp.evaluation import Evaluator
from msgrp.search import SEARCHERS, Budget

# 显式导入各算法模块，确保注册副作用发生（``search/__init__.py`` 也会导入）
import msgrp.search.aco  # noqa: F401
import msgrp.search.metaheuristics  # noqa: F401
import msgrp.search.vrdabc  # noqa: F401

#: 冒烟预算：所有算法在 25 次精确评估内都必须给出结果
SMOKE_BUDGET = 25


class TestAlgorithmContract(unittest.TestCase):
    """每个注册算法都要跑通的一组通用断言。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.instance = generate_instance(
            InstanceConfig(
                name="algo_probe",
                seed=4,
                n_groups=2,
                cup_cols=2,
                cup_rows=3,
                n_parts=12,
                field_size=(300.0, 300.0),
            )
        )
        cls.baseline = Evaluator(cls.instance, EuclideanCost()).evaluate().total_cost

    def algorithms(self):
        return SEARCHERS.names()

    def test_registry_is_not_empty_and_has_no_duplicates(self) -> None:
        names = self.algorithms()
        self.assertGreaterEqual(len(names), 3)
        self.assertEqual(len(names), len(set(names)))

    def test_every_algorithm_runs_within_budget(self) -> None:
        for name in self.algorithms():
            with self.subTest(algorithm=name):
                evaluator = Evaluator(self.instance, EuclideanCost())
                result = SEARCHERS.build(name).solve(
                    evaluator, Budget(max_evaluations=SMOKE_BUDGET, seed=0)
                )
                self.assertTrue(result.feasible, msg=name)
                self.assertLessEqual(result.evaluations, SMOKE_BUDGET, msg=name)
                self.assertTrue(math.isfinite(result.best_cost), msg=name)
                # 返回的必须是一个完整排列
                self.assertEqual(len(result.best_sequence), self.instance.n_parts, msg=name)
                self.assertEqual(
                    sorted(result.best_sequence), sorted(self.instance.part_ids), msg=name
                )

    def test_every_algorithm_is_deterministic_for_a_seed(self) -> None:
        for name in self.algorithms():
            with self.subTest(algorithm=name):
                first = SEARCHERS.build(name).solve(
                    Evaluator(self.instance, EuclideanCost()),
                    Budget(max_evaluations=SMOKE_BUDGET, seed=2),
                )
                second = SEARCHERS.build(name).solve(
                    Evaluator(self.instance, EuclideanCost()),
                    Budget(max_evaluations=SMOKE_BUDGET, seed=2),
                )
                self.assertAlmostEqual(first.best_cost, second.best_cost, places=9, msg=name)
                self.assertEqual(first.best_sequence, second.best_sequence, msg=name)

    def test_every_algorithm_is_at_least_as_good_as_the_identity_order(self) -> None:
        """统一记账的必然结果：基类先评估零件编号顺序，算法只能更好。"""
        for name in self.algorithms():
            with self.subTest(algorithm=name):
                result = SEARCHERS.build(name).solve(
                    Evaluator(self.instance, EuclideanCost()),
                    Budget(max_evaluations=SMOKE_BUDGET, seed=1),
                )
                self.assertLessEqual(result.best_cost, self.baseline + 1e-9, msg=name)

    def test_every_algorithm_returns_a_verified_solution(self) -> None:
        """搜索返回的解必须能通过独立复算（结果可信的最后一道闸）。"""
        from msgrp.evaluation import verify_solution

        for name in self.algorithms():
            with self.subTest(algorithm=name):
                evaluator = Evaluator(self.instance, EuclideanCost())
                result = SEARCHERS.build(name).solve(
                    evaluator, Budget(max_evaluations=SMOKE_BUDGET, seed=3)
                )
                report = verify_solution(
                    self.instance, evaluator.cost_model, result.solution, tables=evaluator.tables
                )
                self.assertTrue(report.ok, msg=f"{name}: {report.messages}")

    def test_every_algorithm_result_is_serialisable(self) -> None:
        for name in self.algorithms():
            with self.subTest(algorithm=name):
                payload = SEARCHERS.build(name).solve(
                    Evaluator(self.instance, EuclideanCost()),
                    Budget(max_evaluations=SMOKE_BUDGET, seed=0),
                ).as_dict()
                self.assertIn("budget", payload)
                self.assertIn("meta", payload)
                self.assertEqual(payload["algorithm"], name)
                self.assertIn("params", payload["meta"])

    def test_describe_reports_parameters(self) -> None:
        for name in self.algorithms():
            with self.subTest(algorithm=name):
                description = SEARCHERS.build(name).describe()
                self.assertEqual(description.get("name"), name)


class TestCandidateSemantics(unittest.TestCase):
    """候选语义：搜索的是**零件排列**，且排列必须真的影响目标函数。

    这一组测试把"算法层依赖的前提"固定下来：排列只编码"划分 + 轮内顺序"，吸盘由
    阶段 3 精确求解；而排列要起作用，聚类器必须按排列切段。
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.instance = generate_instance(
            InstanceConfig(
                name="semantics",
                seed=9,
                n_groups=2,
                cup_cols=2,
                cup_rows=3,
                n_parts=12,
                field_size=(300.0, 300.0),
            )
        )
        cls.rng = np.random.default_rng(0)

    def test_permutation_determines_the_objective_under_slicing_clusterer(self) -> None:
        """按排列切段的聚类器下，不同排列必须给出不同成本（否则搜索无意义）。"""
        from msgrp.decomposition.clustering import SequentialClusterer

        evaluator = Evaluator(self.instance, EuclideanCost(), clusterer=SequentialClusterer())
        costs = {
            round(evaluator.evaluate(tuple(self.rng.permutation(self.instance.part_ids).tolist())).total_cost, 6)
            for _ in range(6)
        }
        self.assertGreater(len(costs), 1)

    def test_search_result_carries_cups_but_the_search_never_chose_them(self) -> None:
        """搜索返回的是排列，吸盘序列是评估器算出来的副产品。"""
        from msgrp.search import NearestNeighbourSearch

        evaluator = Evaluator(self.instance, EuclideanCost())
        result = NearestNeighbourSearch(two_opt=False).solve(
            evaluator, Budget(max_evaluations=20, seed=0)
        )
        self.assertEqual(sorted(result.best_sequence), sorted(self.instance.part_ids))
        # 每个零件恰好配一个吸盘，且来自同一个吸盘组（阶段 3 的产物）
        for round_solution in result.solution.rounds:
            self.assertEqual(len(round_solution.part_ids), len(round_solution.cup_ids))
            group = set(self.instance.cup_ids_of_group(round_solution.group_id))
            self.assertTrue(set(round_solution.cup_ids) <= group)

    def test_spatial_clusterer_makes_the_objective_constant(self) -> None:
        """已知语义（不是缺陷）：忽略排列的空间聚类器会让目标函数恒定。

        此时搜索**不会报错**，而是空转到尝试次数闸门。这里把该行为固定下来，免得日后
        有人以为"搜索没效果是算法写错了"。
        """
        from msgrp.decomposition.clustering import BalancedKMeansClusterer

        evaluator = Evaluator(
            self.instance, EuclideanCost(), clusterer=BalancedKMeansClusterer(seed=0)
        )
        costs = {
            round(evaluator.evaluate(tuple(self.rng.permutation(self.instance.part_ids).tolist())).total_cost, 6)
            for _ in range(6)
        }
        self.assertEqual(len(costs), 1)


class TestBudgetGuards(unittest.TestCase):
    """预算与"候选调用次数"闸门。

    回归背景：预算按**唯一评估**计数（这是跨算法可比的前提），但若算法的邻域被
    穷尽（例如实例只有 1 个零件时全排列唯一），所有候选都会命中缓存、计数停滞，
    ``while True`` 型算法就会永久空转。框架为此加了尝试次数闸门。
    """

    def test_cache_saturated_search_terminates(self) -> None:
        """只有 1 个零件时全排列唯一，所有候选都命中缓存——搜索必须仍能终止。"""
        from msgrp.search import RandomRestartSearch

        instance = generate_instance(
            InstanceConfig(
                name="single_part",
                seed=1,
                n_groups=1,
                cup_cols=2,
                cup_rows=3,
                n_parts=1,
                field_size=(100.0, 100.0),
            )
        )
        result = RandomRestartSearch().solve(
            Evaluator(instance, EuclideanCost()), Budget(max_evaluations=5, seed=0)
        )
        self.assertTrue(result.feasible)
        self.assertLessEqual(result.evaluations, 5)
        self.assertLessEqual(result.budget["attempts"], result.budget["max_attempts"])

    def test_attempt_cap_scales_with_the_evaluation_budget(self) -> None:
        budget = Budget(max_evaluations=10)
        self.assertEqual(budget.attempt_limit, max(1000, 100 * 10))
        self.assertEqual(Budget(max_evaluations=10, max_attempts=7).attempt_limit, 7)
        self.assertIsNone(Budget(time_limit_s=1.0).attempt_limit)

    def test_attempt_cap_does_not_truncate_normal_searches(self) -> None:
        """正常实例上闸门不应过早触发（否则会悄悄削弱算法）。"""
        from msgrp.search import InsertionLocalSearch

        instance = generate_instance(
            InstanceConfig(
                name="normal",
                seed=4,
                n_groups=2,
                cup_cols=2,
                cup_rows=3,
                n_parts=12,
                field_size=(300.0, 300.0),
            )
        )
        result = InsertionLocalSearch().solve(
            Evaluator(instance, EuclideanCost()), Budget(max_evaluations=25, seed=0)
        )
        self.assertLess(result.budget["attempts"], result.budget["max_attempts"])
        self.assertEqual(result.evaluations, 25)


class TestTinyInstanceRobustness(unittest.TestCase):
    """退化实例（1~2 个零件）不能让任何算法崩溃。"""

    def test_degenerate_instances(self) -> None:
        for n_parts in (1, 2):
            instance = generate_instance(
                InstanceConfig(
                    name=f"tiny_{n_parts}",
                    seed=1,
                    n_groups=1,
                    cup_cols=2,
                    cup_rows=3,
                    n_parts=n_parts,
                    field_size=(100.0, 100.0),
                )
            )
            for name in SEARCHERS.names():
                with self.subTest(algorithm=name, parts=n_parts):
                    result = SEARCHERS.build(name).solve(
                        Evaluator(instance, EuclideanCost()),
                        Budget(max_evaluations=8, seed=0),
                    )
                    self.assertTrue(result.feasible, msg=name)
                    self.assertEqual(len(result.best_sequence), n_parts, msg=name)


if __name__ == "__main__":
    unittest.main()
