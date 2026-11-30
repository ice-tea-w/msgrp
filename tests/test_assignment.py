"""精确吸盘分配：动态规划与独立参考实现对比、可行性、匈牙利算法。"""

from __future__ import annotations

import unittest

import numpy as np

from msgrp.core.cost_models import EuclideanCost
from msgrp.decomposition.assignment import (
    GROUP_SOLVERS,
    LOCAL_SOLVERS,
    MAX_EXACT_CUPS,
    LocalDPHungarianAssigner,
    build_pose_tables,
    greedy_group_assign,
    greedy_segment_assignment,
    hungarian_assign,
    solve_segment_assignment,
)
from msgrp.evaluation.reference import (
    brute_force_segment_assignment,
    reference_local_dp,
)

from .support import random_instance


def random_subproblem(rng: np.random.Generator, n: int, m: int, allowed_ratio: float = 0.9):
    positions = rng.uniform(-100, 100, size=(n, m, 3))
    yaws = rng.uniform(-np.pi, np.pi, size=(n, m))
    allowed = rng.random((n, m)) < allowed_ratio
    for row in range(n):
        if not allowed[row].any():
            allowed[row, int(rng.integers(m))] = True
    entry = rng.uniform(0, 50, size=m)
    exit_costs = rng.uniform(0, 50, size=m)
    return positions, yaws, allowed, entry, exit_costs


class TestExactSegmentAssignment(unittest.TestCase):
    """位掩码动态规划必须与两个独立实现给出相同结果。"""

    def test_dp_equals_reference_and_brute_force(self) -> None:
        rng = np.random.default_rng(101)
        model = EuclideanCost()
        for _ in range(30):
            n = int(rng.integers(1, 5))
            m = int(rng.integers(n, 6))
            positions, yaws, allowed, entry, exit_costs = random_subproblem(rng, n, m)
            fast = solve_segment_assignment(
                model, positions, yaws, allowed, entry=entry, exit_costs=exit_costs
            )
            reference = reference_local_dp(
                model, positions, yaws, allowed, entry=entry, exit_costs=exit_costs
            )
            brute = brute_force_segment_assignment(
                model, positions, yaws, allowed, entry=entry, exit_costs=exit_costs
            )
            self.assertAlmostEqual(fast.cost, reference.cost, places=9)
            self.assertAlmostEqual(fast.cost, brute.cost, places=9)
            self.assertEqual(fast.cup_indices, reference.cup_indices)
            # 返回的分配必须是单射且可行的
            self.assertEqual(len(set(fast.cup_indices)), n)
            for index, cup in enumerate(fast.cup_indices):
                self.assertTrue(allowed[index, cup])

    def test_more_parts_than_cups_is_infeasible(self) -> None:
        rng = np.random.default_rng(7)
        model = EuclideanCost()
        positions, yaws, allowed, entry, exit_costs = random_subproblem(rng, 4, 3)
        result = solve_segment_assignment(
            model, positions, yaws, allowed, entry=entry, exit_costs=exit_costs
        )
        self.assertFalse(result.feasible)
        self.assertEqual(result.cup_indices, ())

    def test_forbidden_pairs_are_never_used(self) -> None:
        rng = np.random.default_rng(13)
        model = EuclideanCost()
        positions, yaws, allowed, entry, exit_costs = random_subproblem(rng, 4, 4, 0.5)
        result = solve_segment_assignment(
            model, positions, yaws, allowed, entry=entry, exit_costs=exit_costs
        )
        self.assertTrue(result.feasible)
        for index, cup in enumerate(result.cup_indices):
            self.assertTrue(allowed[index, cup])

    def test_greedy_never_beats_the_exact_solver(self) -> None:
        rng = np.random.default_rng(17)
        model = EuclideanCost()
        for _ in range(20):
            n = int(rng.integers(2, 5))
            m = int(rng.integers(n, 6))
            positions, yaws, allowed, entry, exit_costs = random_subproblem(rng, n, m)
            exact = solve_segment_assignment(
                model, positions, yaws, allowed, entry=entry, exit_costs=exit_costs
            )
            greedy = greedy_segment_assignment(
                model, positions, yaws, allowed, entry=entry, exit_costs=exit_costs
            )
            self.assertGreaterEqual(greedy.cost + 1e-9, exact.cost)

    def test_entry_exit_terms_change_the_optimum(self) -> None:
        rng = np.random.default_rng(23)
        model = EuclideanCost()
        positions, yaws, allowed, entry, exit_costs = random_subproblem(rng, 3, 3)
        with_terms = solve_segment_assignment(
            model, positions, yaws, allowed, entry=entry, exit_costs=exit_costs
        )
        without = solve_segment_assignment(model, positions, yaws, allowed)
        self.assertGreater(with_terms.cost, without.cost)


class TestGroupAssignment(unittest.TestCase):
    """片段到吸盘组的分配。"""

    def test_hungarian_known_matrix(self) -> None:
        matrix = np.array([[4.0, 1.0, 3.0], [2.0, 0.0, 5.0], [3.0, 2.0, 2.0]])
        result = hungarian_assign(matrix)
        self.assertTrue(result.feasible)
        # 最优解：(行 0 -> 列 1) = 1，(行 1 -> 列 0) = 2，(行 2 -> 列 2) = 2
        self.assertAlmostEqual(result.total, 5.0)
        self.assertEqual(dict(result.pairs())[0], 1)

    def test_rectangular_matrix_selects_best_columns(self) -> None:
        matrix = np.array([[1.0, 10.0, 9.0], [9.0, 1.0, 10.0]])
        result = hungarian_assign(matrix)
        self.assertTrue(result.feasible)
        self.assertEqual(sorted(result.cols), [0, 1])
        self.assertAlmostEqual(result.total, 2.0)

    def test_infeasible_detection(self) -> None:
        matrix = np.array([[np.inf, 1.0], [np.inf, 2.0]])
        self.assertFalse(hungarian_assign(matrix).feasible)
        # 行数多于列数时不可能构成单射匹配
        self.assertFalse(hungarian_assign(np.zeros((3, 2))).feasible)

    def test_greedy_group_assignment_never_beats_hungarian(self) -> None:
        rng = np.random.default_rng(31)
        for _ in range(20):
            matrix = rng.uniform(0, 10, size=(3, 4))
            exact = GROUP_SOLVERS.get_factory("hungarian")(matrix)
            greedy = greedy_group_assign(matrix)
            self.assertGreaterEqual(greedy.total + 1e-9, exact.total)

    def test_infeasible_row_is_reported(self) -> None:
        matrix = np.array([[1.0, np.inf], [np.inf, np.inf]])
        self.assertFalse(greedy_group_assign(matrix).feasible)


class TestAssigner(unittest.TestCase):
    """流程中实际使用的第三阶段求解器。"""

    def setUp(self) -> None:
        self.rng = np.random.default_rng(41)

    def test_feasible_assignment_is_consistent(self) -> None:
        instance = random_instance(self.rng, n_parts=6, n_cups=8, n_groups=2)
        assigner = LocalDPHungarianAssigner()
        segments = (tuple(instance.part_ids[:4]), tuple(instance.part_ids[4:]))
        result = assigner.assign(instance, EuclideanCost(), segments)
        self.assertTrue(result.feasible)
        self.assertEqual(len(result.group_ids), len(segments))
        for index, (segment, cups) in enumerate(zip(segments, result.cup_ids)):
            self.assertEqual(len(segment), len(cups))
            self.assertEqual(len(set(cups)), len(cups))
            group = instance.cup_ids_of_group(result.group_ids[index])
            for cup in cups:
                self.assertIn(cup, group)

    def test_oversized_segment_is_infeasible(self) -> None:
        instance = random_instance(self.rng, n_parts=6, n_cups=4, n_groups=2)
        assigner = LocalDPHungarianAssigner()
        result = assigner.assign(
            instance, EuclideanCost(), (tuple(instance.part_ids),)
        )
        self.assertFalse(result.feasible)

    def test_local_solvers_registered(self) -> None:
        """必需求解器必须在册；允许后续新增（如移植进来的束搜索）。"""
        for name in ("dp", "greedy"):
            self.assertIn(name, LOCAL_SOLVERS)
        for name in ("hungarian", "greedy"):
            self.assertIn(name, GROUP_SOLVERS)
        self.assertEqual(LOCAL_SOLVERS.names()[0], "dp", msg="dp 必须是最先注册的默认求解器")
        self.assertEqual(GROUP_SOLVERS.names()[0], "hungarian")

    def test_pose_tables_shape(self) -> None:
        instance = random_instance(self.rng, n_parts=5, n_cups=6, n_groups=2)
        tables = build_pose_tables(instance)
        self.assertEqual(tables.shape, (5, 6))
        self.assertEqual(tables.allowed.shape, (5, 6))

    def test_large_group_hits_the_memory_guard(self) -> None:
        """组内吸盘数超过内存护栏时必须明确报错，而不是申请数 GiB 后崩溃。

        ``m`` 个吸盘的状态空间是 ``O(m * 2^m)``：m=30 时约 4.5 GiB。
        """
        model = EuclideanCost()
        n, m = 3, MAX_EXACT_CUPS + 5
        positions = np.zeros((n, m, 3))
        yaws = np.zeros((n, m))
        allowed = np.ones((n, m), dtype=bool)
        with self.assertRaises(NotImplementedError) as context:
            solve_segment_assignment(model, positions, yaws, allowed)
        self.assertIn("greedy", str(context.exception))

    def test_max_exact_cups_is_documented(self) -> None:
        self.assertEqual(MAX_EXACT_CUPS, 20)


if __name__ == "__main__":
    unittest.main()
