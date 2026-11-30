"""``block_islands_v2`` 的契约测试：全序候选、UCB 规模、岛内重组。"""

from __future__ import annotations

import unittest

import numpy as np

from msgrp.core.cost_models import EuclideanCost
from msgrp.core.types import CostRegime
from msgrp.decomposition.boundary import build_block_structure
from msgrp.decomposition.clustering import SequentialClusterer
from msgrp.evaluation import Evaluator
from msgrp.search import SEARCHERS, Budget
from msgrp.search.block_islands import Genome, Island, SizingState
from msgrp.search.block_islands_v2 import (
    FullOrderIslandSearch,
    SuccessiveHalvingSizing,
    UcbSizing,
)

from .support import random_instance


def _evaluator(regime: str = "no_home", seed: int = 4):
    instance = random_instance(np.random.default_rng(seed), 9, 9, 3)
    return Evaluator(instance, EuclideanCost(), regime=regime), instance


class TestFullOrderCandidates(unittest.TestCase):
    """块序候选必须是完整的 K!/2（no_home 破反向）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.evaluator, cls.instance = _evaluator()
        cls.blocks = ((0, 1, 2), (3, 4, 5), (6, 7, 8))
        cls.structure = build_block_structure(
            cls.instance,
            cls.evaluator.cost_model,
            cls.blocks,
            tables=cls.evaluator.tables,
            centroid_space="tcp",
        )

    def test_candidate_count_is_complete_up_to_reversal(self) -> None:
        algorithm = FullOrderIslandSearch()
        candidates = algorithm._pi_candidates(self.structure, CostRegime.NO_HOME)
        self.assertEqual(len(candidates), 3)          # 3! / 2
        self.assertEqual(len(set(candidates)), 3)
        for candidate in candidates:
            self.assertEqual(sorted(candidate), [0, 1, 2])

    def test_continuous_does_not_quotient_by_reversal(self) -> None:
        algorithm = FullOrderIslandSearch()
        candidates = algorithm._pi_candidates(self.structure, CostRegime.CONTINUOUS)
        self.assertEqual(len(candidates), 6)          # 3!

    def test_single_mode_keeps_identity(self) -> None:
        algorithm = FullOrderIslandSearch(pi_mode="single")
        self.assertEqual(
            algorithm._pi_candidates(self.structure, CostRegime.NO_HOME), [(0, 1, 2)]
        )


class TestUcbSizing(unittest.TestCase):
    """UCB 只重分配槽位：总数守恒、上下界成立、好岛不劣于差岛。"""

    def test_slots_are_conserved_and_bounded(self) -> None:
        rng = np.random.default_rng(0)
        islands = [
            Island(pi=(0, 1, 2), size=2, best_cost=100.0, evals=10),
            Island(pi=(0, 2, 1), size=2, best_cost=120.0, evals=10),
            Island(pi=(1, 0, 2), size=2, best_cost=150.0, evals=10),
            Island(pi=(1, 2, 0), size=2, best_cost=200.0, evals=10),
        ]
        state = SizingState(
            phase="exploit",
            initial_size=2,
            min_size=1,
            max_size=8,
            warmup_evals=0,
            slots=16,
        )
        UcbSizing(c=0.0).rebalance(islands, state)
        sizes = [island.size for island in islands]
        self.assertEqual(sum(sizes), 16)
        for size in sizes:
            self.assertGreaterEqual(size, 1)
            self.assertLessEqual(size, 8)
        self.assertGreaterEqual(sizes[0], sizes[-1])

    def test_explore_phase_keeps_equal_sizes(self) -> None:
        islands = [
            Island(pi=(0, 1), size=1, best_cost=10.0, evals=1),
            Island(pi=(1, 0), size=4, best_cost=90.0, evals=1),
        ]
        state = SizingState(phase="explore", initial_size=2, min_size=1, max_size=8)
        UcbSizing().rebalance(islands, state)
        self.assertEqual([island.size for island in islands], [2, 2])


class TestSuccessiveHalving(unittest.TestCase):
    """逐轮砍半：淘汰后半、槽位给幸存者、不低于 floor。"""

    def test_halves_population_and_deepens_survivors(self) -> None:
        islands = [
            Island(pi=(index, (index + 1) % 6), size=1, best_cost=100.0 + 10 * index, evals=10)
            for index in range(6)
        ]
        state = SizingState(
            phase="exploit",
            initial_size=1,
            min_size=1,
            max_size=32,
            warmup_evals=0,
            slots=12,
        )
        SuccessiveHalvingSizing(floor=2).rebalance(islands, state)
        alive = [island for island in islands if island.alive and island.size > 0]
        self.assertEqual(len(alive), 3)
        self.assertEqual(sum(island.size for island in alive), 12)
        self.assertTrue(all(island.best_cost <= 120.0 for island in alive))

    def test_floor_is_respected(self) -> None:
        islands = [
            Island(pi=(index, (index + 1) % 4), size=4, best_cost=100.0 + index, evals=10)
            for index in range(4)
        ]
        state = SizingState(
            phase="exploit",
            initial_size=1,
            min_size=1,
            max_size=32,
            warmup_evals=0,
            slots=8,
        )
        policy = SuccessiveHalvingSizing(floor=2)
        for _ in range(4):
            policy.rebalance(islands, state)
        alive = [island for island in islands if island.alive and island.size > 0]
        self.assertEqual(len(alive), 2)
        self.assertEqual(sum(island.size for island in alive), 8)


class TestCrossover(unittest.TestCase):
    """块内 OX 交叉只改顺序，不改块的零件集合。"""

    def test_ox_preserves_block_membership(self) -> None:
        parent = Genome(((0, 1, 2, 3, 4),))
        donor = Genome(((4, 2, 0, 3, 1),))
        children = [
            FullOrderIslandSearch._ox_block(
                parent, donor, 0, np.random.default_rng(seed), 3
            )
            for seed in range(10)
        ]
        non_trivial = [child for child in children if child is not None]
        self.assertTrue(non_trivial, "OX 至少要能产生一个非恒等子代")
        for child in non_trivial:
            self.assertEqual(sorted(child.inner[0]), [0, 1, 2, 3, 4])
            self.assertNotEqual(child, parent)

    def test_ox_skips_short_blocks(self) -> None:
        parent = Genome(((0, 1),))
        donor = Genome(((1, 0),))
        child = FullOrderIslandSearch._ox_block(
            parent, donor, 0, np.random.default_rng(3), 3
        )
        self.assertIsNone(child)


class TestLargeK(unittest.TestCase):
    """K>7 时用采样池：有界、可复现、无反向重复、仍是合法排列。"""

    def test_sampled_candidates_are_bounded_and_deterministic(self) -> None:
        instance = random_instance(np.random.default_rng(7), 100, 100, 10)
        evaluator = Evaluator(
            instance, EuclideanCost(), regime="no_home", clusterer=SequentialClusterer()
        )
        blocks = tuple(tuple(range(index * 10, index * 10 + 10)) for index in range(10))
        structure = build_block_structure(
            instance, evaluator.cost_model, blocks, tables=evaluator.tables
        )
        algorithm = FullOrderIslandSearch(max_pi_candidates=32)
        first = algorithm._pi_candidates(structure, CostRegime.NO_HOME)
        second = algorithm._pi_candidates(structure, CostRegime.NO_HOME)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 32)
        self.assertEqual(len(set(first)), 32)
        self.assertIn(tuple(range(10)), first)
        for pi in first:
            self.assertEqual(sorted(pi), list(range(10)))
            self.assertLessEqual(pi, pi[::-1])  # no_home 下的规范形


class TestRuntime(unittest.TestCase):
    """预算、可复现、per_round 自动降级。"""

    def test_runs_within_budget_and_is_reproducible(self) -> None:
        evaluator, instance = _evaluator()
        algorithm = FullOrderIslandSearch(max_islands=6, evals_per_island=5)
        first = algorithm.solve(evaluator, Budget(max_evaluations=60, seed=0))
        second = FullOrderIslandSearch(max_islands=6, evals_per_island=5).solve(
            _evaluator()[0], Budget(max_evaluations=60, seed=0)
        )
        self.assertTrue(first.feasible)
        self.assertLessEqual(first.evaluations, 60)
        self.assertEqual(len(first.best_sequence), instance.n_parts)
        self.assertAlmostEqual(first.best_cost, second.best_cost, places=9)
        self.assertEqual(first.best_sequence, second.best_sequence)

    def test_per_round_degrades_to_a_single_island(self) -> None:
        evaluator, _ = _evaluator(regime="per_round")
        result = FullOrderIslandSearch().solve(evaluator, Budget(max_evaluations=40, seed=0))
        runtime = result.meta["params"]["runtime"]
        self.assertTrue(result.feasible)
        self.assertEqual(runtime["n_pi_candidates"], 1)
        self.assertTrue(runtime["degraded_reason"])

    def test_registered_and_described(self) -> None:
        self.assertIn("block_islands_v2", SEARCHERS.names())
        description = FullOrderIslandSearch(crossover_rate=0.4).describe()
        self.assertEqual(description["name"], "block_islands_v2")
        self.assertEqual(description["crossover_rate"], 0.4)
        self.assertEqual(description["pi_enumeration"], "full")


if __name__ == "__main__":
    unittest.main()
