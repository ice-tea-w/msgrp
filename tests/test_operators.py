"""外层搜索共用算子的契约测试（纯函数，不依赖任何搜索算法）。"""

from __future__ import annotations

import unittest

import numpy as np

from msgrp.search.operators import (
    insertion_move,
    is_permutation,
    local_search_permutation,
    or_opt_move,
    order_crossover,
    repair_permutation,
    reverse_move,
    roulette,
    shuffled,
    similar_tour_crossover,
    swap_move,
    tournament,
)

UNIVERSE = tuple(range(8))
BASE = tuple(range(8))


class TestDeterministicMoves(unittest.TestCase):
    """确定性邻域算子：结果仍是排列，且与手算一致。"""

    def test_swap_and_insertion(self) -> None:
        self.assertEqual(swap_move(BASE, 0, 3), (3, 1, 2, 0, 4, 5, 6, 7))
        self.assertEqual(insertion_move(BASE, 0, 3), (1, 2, 3, 0, 4, 5, 6, 7))
        # 取出后插回原位得到原序列
        self.assertEqual(insertion_move(BASE, 2, 2), BASE)
        # 插到后一位则相当于与后一个元素交换位置（旧实现的 pop + insert 语义）
        self.assertEqual(insertion_move(BASE, 2, 3), (0, 1, 3, 2, 4, 5, 6, 7))

    def test_reverse_and_or_opt(self) -> None:
        self.assertEqual(reverse_move(BASE, 1, 3), (0, 3, 2, 1, 4, 5, 6, 7))
        # or-opt 的 target 按"取出块之后"的序列下标解释（与旧 _perm_local_search 一致）：
        # 取出 (0,1) 后剩余 (2,3,4,5,6,7)，插到下标 5 处得 (2,3,4,5,6,0,1,7)
        self.assertEqual(or_opt_move(BASE, 0, 2, 5), (2, 3, 4, 5, 6, 0, 1, 7))
        self.assertEqual(or_opt_move(BASE, 0, 2, 0), BASE)

    def test_moves_keep_permutation_valid(self) -> None:
        rng = np.random.default_rng(0)
        for _ in range(50):
            i = int(rng.integers(8))
            j = int(rng.integers(8))
            for candidate in (
                swap_move(BASE, i, j),
                insertion_move(BASE, i, j),
                reverse_move(BASE, min(i, j), max(i, j)),
            ):
                self.assertTrue(is_permutation(candidate, UNIVERSE))


class TestRandomOperators(unittest.TestCase):
    """随机算子：分布无关，但必须保持可行性与可复现性。"""

    def test_shuffled_is_a_permutation_and_seeded(self) -> None:
        first = shuffled(BASE, np.random.default_rng(3))
        second = shuffled(BASE, np.random.default_rng(3))
        self.assertTrue(is_permutation(first, UNIVERSE))
        self.assertEqual(first, second)

    def test_order_crossover_returns_a_permutation(self) -> None:
        rng = np.random.default_rng(7)
        for _ in range(50):
            candidate = order_crossover(BASE, tuple(reversed(BASE)), rng)
            self.assertTrue(is_permutation(candidate, UNIVERSE))

    def test_similar_tour_crossover_returns_a_permutation(self) -> None:
        rng = np.random.default_rng(11)
        parent_a = BASE
        parent_b = (0, 2, 4, 6, 1, 3, 5, 7)
        for _ in range(50):
            candidate = similar_tour_crossover(parent_a, parent_b, rng)
            self.assertTrue(is_permutation(candidate, UNIVERSE))

    def test_repair_fixes_duplicates_and_missing(self) -> None:
        broken = (0, 0, 2, 3, 3, 5)
        repaired = repair_permutation(broken, UNIVERSE)
        self.assertTrue(is_permutation(repaired, UNIVERSE))
        # 合法部分保持原有相对顺序
        self.assertEqual(repaired[:3], (0, 2, 3))


class TestSelection(unittest.TestCase):
    """选择算子：索引范围与偏好方向正确。"""

    def test_tournament_prefers_cheap_individuals(self) -> None:
        population = [BASE, tuple(reversed(BASE)), shuffled(BASE, np.random.default_rng(1))]
        costs = [10.0, 1.0, 5.0]
        rng = np.random.default_rng(5)
        picks = [tournament(population, costs, rng, k=3) for _ in range(200)]
        self.assertTrue(all(0 <= pick < len(population) for pick in picks))
        # 成本最低的个体应当被明显更频繁地选中
        self.assertGreater(picks.count(1), 40)

    def test_roulette_bounds_and_degenerate_weights(self) -> None:
        rng = np.random.default_rng(9)
        picks = [roulette([1.0, 0.0, 0.0], rng) for _ in range(50)]
        self.assertEqual(set(picks), {0})
        picks = [roulette([0.0, 0.0, 0.0], rng) for _ in range(50)]
        self.assertTrue(all(0 <= pick < 3 for pick in picks))
        self.assertGreater(len(set(picks)), 1)


class TestLocalSearch(unittest.TestCase):
    """评估器驱动的局部搜索：只接受改进、结果合法。"""

    def test_never_worsens_and_stays_a_permutation(self) -> None:
        def objective(sequence):
            # 目标函数：与升序的偏离程度，最优是 BASE 本身
            return float(sum(abs(index - value) for index, value in enumerate(sequence)))

        start = tuple(reversed(BASE))
        rng = np.random.default_rng(13)
        best, cost = local_search_permutation(start, objective, rng, n_moves=60)
        self.assertTrue(is_permutation(best, UNIVERSE))
        self.assertLessEqual(cost, objective(start) + 1e-9)
        self.assertLess(cost, objective(start))

    def test_zero_moves_returns_input(self) -> None:
        calls = []

        def objective(sequence):
            calls.append(tuple(sequence))
            return 1.0

        best, cost = local_search_permutation(BASE, objective, np.random.default_rng(0), n_moves=0)
        self.assertEqual(best, BASE)
        self.assertEqual(calls, [BASE])


if __name__ == "__main__":
    unittest.main()
