"""搜索层：注册表、预算、统一核算与基线。"""

from __future__ import annotations

import contextlib
import io
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from msgrp.core.cost_models import COST_MODELS, EuclideanCost
from msgrp.core.registry import Registry, RegistryError
from msgrp.data import InstanceConfig, generate_instance, save_instance
from msgrp.evaluation import Evaluator
from msgrp.search import (
    SEARCHERS,
    Budget,
    BudgetExhausted,
    Objective,
    RandomRestartSearch,
)
from msgrp.cli import main as cli_main

from .support import random_instance, temp_dir


class TestRegistry(unittest.TestCase):
    """各可插拔族共用的注册表语义。"""

    def test_register_build_and_lookup(self) -> None:
        registry: Registry = Registry("thing")

        @registry("alpha", doc="第一个策略")
        class Alpha:
            def __init__(self, value: int = 1) -> None:
                self.value = value

        self.assertIn("alpha", registry)
        self.assertEqual(registry.names(), ["alpha"])
        self.assertEqual(registry.create("alpha", value=3).value, 3)
        self.assertEqual(registry.build("alpha").value, 1)
        self.assertEqual(registry.build({"name": "alpha", "value": 4}).value, 4)
        self.assertEqual(registry.build({"name": "alpha", "params": {"value": 5}}).value, 5)

    def test_duplicate_registration_is_rejected(self) -> None:
        registry: Registry = Registry("thing")
        registry.add("beta", dict)
        with self.assertRaises(RegistryError):
            registry.add("beta", dict)
        registry.add("beta", list, override=True)
        self.assertIs(registry.get_factory("beta"), list)

    def test_unknown_name_lists_alternatives(self) -> None:
        with self.assertRaises(RegistryError) as context:
            COST_MODELS.build("nope")
        self.assertIn("euclidean", str(context.exception))

    def test_build_from_callable(self) -> None:
        registry: Registry = Registry("thing")
        factory = lambda **kwargs: ("custom", kwargs)  # noqa: E731
        self.assertEqual(registry.build(factory, x=1), ("custom", {"x": 1}))

    def test_mapping_without_name_is_rejected(self) -> None:
        registry: Registry = Registry("thing")
        with self.assertRaises(RegistryError):
            registry.build({"params": {}})


class TestBudget(unittest.TestCase):
    """预算的核算与耗尽。"""

    def test_evaluation_limit(self) -> None:
        budget = Budget(max_evaluations=2).start()
        budget.tick()
        budget.tick()
        with self.assertRaises(BudgetExhausted):
            budget.tick()

    def test_time_limit(self) -> None:
        budget = Budget(time_limit_s=0.0).start()
        self.assertTrue(budget.exhausted)
        with self.assertRaises(BudgetExhausted):
            budget.tick()

    def test_record_is_serialisable(self) -> None:
        payload = Budget(max_evaluations=5, seed=3).start().as_dict()
        self.assertEqual(payload["max_evaluations"], 5)
        self.assertEqual(payload["seed"], 3)
        self.assertIn("elapsed_sec", payload)


class TestObjective(unittest.TestCase):
    """精确目标函数：缓存、评估次数核算与当前最优解跟踪。"""

    def setUp(self) -> None:
        self.instance = random_instance(
            np.random.default_rng(2), n_parts=6, n_cups=6, n_groups=2
        )
        self.evaluator = Evaluator(self.instance, EuclideanCost())

    def test_cache_hits_are_free_and_counted(self) -> None:
        budget = Budget(max_evaluations=10, seed=0).start()
        objective = Objective(self.evaluator, budget)
        order = tuple(self.instance.part_ids)
        first = objective.cost(order)
        second = objective.cost(order)
        self.assertAlmostEqual(first, second)
        self.assertEqual(objective.n_evaluations, 1)
        self.assertEqual(objective.n_cache_hits, 1)
        self.assertEqual(budget.evaluations, 1)
        self.assertEqual(budget.cache_hits, 1)

    def test_incumbent_tracks_the_best_candidate(self) -> None:
        objective = Objective(self.evaluator, Budget(max_evaluations=50, seed=0).start())
        worst = tuple(reversed(self.instance.part_ids))
        objective.cost(worst)
        best_after_worst = objective.best_cost
        objective.cost(tuple(self.instance.part_ids))
        self.assertLessEqual(objective.best_cost, best_after_worst)
        self.assertIn(objective.best_sequence, (tuple(self.instance.part_ids), worst))

    def test_budget_stops_the_search(self) -> None:
        result = RandomRestartSearch().solve(
            self.evaluator, Budget(max_evaluations=5, seed=1)
        )
        self.assertLessEqual(result.evaluations, 5)
        self.assertTrue(result.feasible)

    def test_objective_name_is_validated(self) -> None:
        with self.assertRaises(ValueError):
            Objective(self.evaluator, None, objective="energy")


class TestSearchAlgorithms(unittest.TestCase):
    """每个内置算法都必须在预算内完成运行。"""

    def setUp(self) -> None:
        self.instance = random_instance(
            np.random.default_rng(4), n_parts=6, n_cups=6, n_groups=2
        )

    def test_all_algorithms_return_feasible_plans(self) -> None:
        for name in SEARCHERS.names():
            evaluator = Evaluator(self.instance, EuclideanCost())
            algorithm = SEARCHERS.build(name)
            result = algorithm.solve(evaluator, Budget(max_evaluations=40, seed=0))
            self.assertTrue(result.feasible, msg=name)
            self.assertLessEqual(result.evaluations, 40, msg=name)
            self.assertFalse(math.isinf(result.best_cost), msg=name)

    def test_search_is_at_least_as_good_as_the_identity_order(self) -> None:
        evaluator = Evaluator(self.instance, EuclideanCost())
        baseline = evaluator.evaluate().total_cost
        result = SEARCHERS.build("nearest_neighbour").solve(
            evaluator, Budget(max_evaluations=200, seed=0)
        )
        self.assertLessEqual(result.best_cost, baseline + 1e-9)

    def test_results_are_reproducible_for_a_seed(self) -> None:
        first = RandomRestartSearch().solve(
            Evaluator(self.instance, EuclideanCost()), Budget(max_evaluations=20, seed=7)
        )
        second = RandomRestartSearch().solve(
            Evaluator(self.instance, EuclideanCost()), Budget(max_evaluations=20, seed=7)
        )
        self.assertAlmostEqual(first.best_cost, second.best_cost)
        self.assertEqual(first.best_sequence, second.best_sequence)

    def test_result_is_serialisable(self) -> None:
        result = RandomRestartSearch().solve(
            Evaluator(self.instance, EuclideanCost()), Budget(max_evaluations=10, seed=0)
        )
        payload = result.as_dict()
        self.assertIn("budget", payload)
        self.assertIn("solution", payload)
        self.assertEqual(payload["algorithm"], "random_restart")


class TestCommandLine(unittest.TestCase):
    """CLI 必须能基于已保存的实例端到端运行。"""

    def test_describe_and_plan(self) -> None:
        instance = generate_instance(
            InstanceConfig(name="cli", seed=3, n_groups=2, cup_cols=2, cup_rows=2, n_parts=6)
        )
        with temp_dir() as directory, contextlib.redirect_stdout(io.StringIO()):
            path = directory / "instance.json"
            save_instance(instance, path)
            self.assertEqual(cli_main(["describe", "--instance", str(path)]), 0)
            self.assertEqual(
                cli_main(
                    [
                        "plan",
                        "--instance",
                        str(path),
                        "--clusterer",
                        "balanced_kmeans",
                        "--out",
                        str(directory / "plan.json"),
                    ]
                ),
                0,
            )
            self.assertTrue((directory / "plan.json").exists())


class TestCliParamsParsing(unittest.TestCase):
    """``--params`` 的解析容错。

    回归背景：Windows PowerShell 调用原生程序时会剥掉参数里的双引号，
    ``--params '{"popsize": 12}'`` 到达程序时已变成 ``{popsize: 12}``，导致原本
    只做 ``json.loads`` 的实现直接报错。
    """

    def test_accepts_four_writing_styles(self) -> None:
        from msgrp.cli import _parse_params

        for text in (
            '{"psize": 10}',      # 严格 JSON
            "{'psize': 10}",      # Python 字面量
            "{psize: 10}",        # 裸键 JSON（PowerShell 吞引号后的形态）
            "{psize=10}",         # key=value
            "psize=10",           # key=value 无花括号
        ):
            self.assertEqual(_parse_params(text), {"psize": 10}, msg=text)

    def test_multiple_keys_and_value_types(self) -> None:
        from msgrp.cli import _parse_params

        self.assertEqual(
            _parse_params("{psize: 10, save_age: 30}"), {"psize": 10, "save_age": 30}
        )
        self.assertEqual(_parse_params("{flag: true}"), {"flag": True})
        self.assertEqual(_parse_params("{name=abc}"), {"name": "abc"})

    def test_empty_and_invalid_input(self) -> None:
        from msgrp.cli import _parse_params

        self.assertEqual(_parse_params(None), {})
        self.assertEqual(_parse_params(""), {})
        self.assertEqual(_parse_params("{}"), {})
        with self.assertRaises(SystemExit):
            _parse_params("这不是参数")


if __name__ == "__main__":
    unittest.main()
