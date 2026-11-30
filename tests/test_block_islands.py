"""块序种群算法（``block_islands``）的结构与契约测试。

这一组测试固定的是"岛模型之所以成立"的三条结构性事实，而不是某个具体数值：

1. **块序与层内顺序正交**：同一个 ``Genome`` 在任意 π 下都解出合法排列，且各块的
   零件集合不变 —— 这是"个体可以在岛之间迁移"的前提；
2. **块方向（整块反转）不改变块内代价**：因此方向层是一个可以解析求解的接缝子问题，
   ``exact`` 的链状 DP 必须与穷举 ``2^K`` 给出相同的最优值；
3. **规模调度的语义**：探索阶段等额、开发阶段只缩减表现差的岛，且总槽位不超预算。

另外补上算法级的契约：预算内跑完、可行、可复现、可通过独立复算、退化实例不崩。
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from msgrp.core.cost_models import EuclideanCost
from msgrp.data import InstanceConfig, generate_instance
from msgrp.decomposition.boundary import build_block_structure, decode
from msgrp.decomposition.clustering import SequentialClusterer
from msgrp.evaluation import Evaluator, verify_solution
from msgrp.search import (
    BLOCK_MUTATORS,
    SEARCHERS,
    Budget,
    BlockIslandSearch,
)
from msgrp.search.block_islands import (
    Genome,
    Island,
    MutationContext,
    SizingState,
    flatten,
    orientation_cost,
)


def _instance(n_parts: int = 12, n_groups: int = 2, seed: int = 4, field: float = 300.0):
    """构造测试实例：每组 ``cup_cols*cup_rows`` 个吸盘，默认 2x3。"""
    return generate_instance(
        InstanceConfig(
            name=f"islands_{n_parts}p",
            seed=seed,
            n_groups=n_groups,
            cup_cols=2,
            cup_rows=3,
            n_parts=n_parts,
            field_size=(field, field),
        )
    )


def _structure(instance, clusterer=None):
    """由聚类器的（规范）划分构建接缝结构。"""
    clusterer = clusterer or SequentialClusterer()
    blocks = tuple(
        tuple(int(pid) for pid in segment)
        for segment in clusterer.partition(instance).segments
    )
    evaluator = Evaluator(instance, EuclideanCost())
    structure = build_block_structure(
        instance, evaluator.cost_model, blocks, tables=evaluator.tables
    )
    return structure, blocks, evaluator


class TestGenomeAlgebra(unittest.TestCase):
    """块序 π 与层内顺序 inner 的正交性。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.instance = _instance()
        cls.structure, cls.blocks, cls.evaluator = _structure(cls.instance)
        cls.genome = Genome(
            tuple(tuple(int(pid) for pid in block) for block in cls.blocks)
        )

    def test_flatten_matches_boundary_decode(self) -> None:
        """``flatten`` 必须等价于已经过测试的 ``boundary.decode``（无钉扎时）。"""
        pi = (1, 0) if self.structure.n_blocks > 1 else (0,)
        inner = {index: list(seq) for index, seq in enumerate(self.genome.inner)}
        expected = decode(self.structure, pi, inner, {})
        self.assertEqual(flatten(pi, self.genome), expected)

    def test_genome_is_orthogonal_to_pi(self) -> None:
        """同一个 genome 在不同 π 下都合法，且各块的零件集合逐块不变。"""
        for pi in [(0, 1), (1, 0)]:
            if max(pi) >= self.structure.n_blocks:
                continue
            flat = flatten(pi, self.genome)
            self.assertEqual(sorted(flat), sorted(self.instance.part_ids))
            for position, block in enumerate(pi):
                chunk = flat[
                    sum(len(self.genome.inner[b]) for b in pi[:position]) : sum(
                        len(self.genome.inner[b]) for b in pi[: position + 1]
                    )
                ]
                self.assertEqual(sorted(chunk), sorted(self.genome.inner[block]))

    def test_flatten_rejects_nothing_but_reorders(self) -> None:
        """π 只改块的拼接顺序，不改块内顺序。"""
        if self.structure.n_blocks < 2:
            self.skipTest("need at least two blocks")
        forward = flatten((0, 1), self.genome)
        reversed_blocks = flatten((1, 0), self.genome)
        self.assertNotEqual(forward, reversed_blocks)
        self.assertEqual(sorted(forward), sorted(reversed_blocks))


class TestMutationOperators(unittest.TestCase):
    """个体变异算子：只改块内顺序，绝不返回恒等移动。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.instance = _instance()
        cls.structure, cls.blocks, _ = _structure(cls.instance)
        cls.genome = Genome(
            tuple(tuple(int(pid) for pid in block) for block in cls.blocks)
        )

    def _context(self, seed: int = 0) -> MutationContext:
        return MutationContext(
            structure=self.structure,
            rng=np.random.default_rng(seed),
            phase="explore",
            weights=np.full(self.structure.n_blocks, 1.0 / self.structure.n_blocks),
            strength=2.0,
        )

    def test_every_registered_mutator_preserves_blocks(self) -> None:
        for name in BLOCK_MUTATORS.names():
            with self.subTest(mutator=name):
                mutator = BLOCK_MUTATORS.create(name)
                ctx = self._context(seed=7)
                produced = 0
                for _ in range(60):
                    child = mutator.propose(self.genome, ctx)
                    if child is None:
                        continue
                    produced += 1
                    self.assertNotEqual(child, self.genome, msg=name)
                    for index, block in enumerate(self.blocks):
                        self.assertEqual(
                            sorted(child.inner[index]), sorted(block), msg=name
                        )
                self.assertGreater(produced, 0, msg=f"{name} never proposed a move")

    def test_mutators_are_deterministic_for_a_seed(self) -> None:
        for name in BLOCK_MUTATORS.names():
            with self.subTest(mutator=name):
                mutator = BLOCK_MUTATORS.create(name)
                first = mutator.propose(self.genome, self._context(seed=11))
                second = mutator.propose(self.genome, self._context(seed=11))
                self.assertEqual(first, second, msg=name)

    def test_insertion_screening_picks_the_proxy_best(self) -> None:
        """``top=1`` 时选出的移动必须是代理最优 —— 这是"代理只用于选候选"的保证。"""
        from msgrp.search.block_islands import InsertionMutator

        mutator = InsertionMutator(screen=True, top=1)
        ctx = self._context(seed=3)
        child = mutator.propose(self.genome, ctx)
        self.assertIsNotNone(child)
        changed = [
            index
            for index, block in enumerate(self.genome.inner)
            if child.inner[index] != block
        ]
        self.assertEqual(len(changed), 1)
        block = changed[0]
        best = min(
            mutator._ranked_moves(self.genome.inner[block], ctx),
            key=lambda item: item[0],
        )
        self.assertAlmostEqual(
            ctx.path_cost(child.inner[block]),
            ctx.path_cost(self.genome.inner[block]) + best[0],
            places=9,
        )


class TestOrientation(unittest.TestCase):
    """块方向通道：解析求解与穷举等价，且不改变块内代价。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.instance = _instance()
        cls.structure, cls.blocks, cls.evaluator = _structure(cls.instance)
        cls.genome = Genome(
            tuple(tuple(int(pid) for pid in block) for block in cls.blocks)
        )

    def test_exact_matches_enumeration(self) -> None:
        from msgrp.search.block_islands import (
            EnumerateOrientation,
            ExactOrientation,
        )

        exact = ExactOrientation()
        brute = EnumerateOrientation()
        rng = np.random.default_rng(0)
        for _ in range(12):
            genome = Genome(
                tuple(
                    tuple(int(pid) for pid in block) for block in self.blocks
                )
            )
            pi = tuple(range(self.structure.n_blocks))
            bits_exact = exact.solve(self.structure, pi, genome)
            bits_brute = brute.solve(self.structure, pi, genome)
            value_exact = orientation_cost(self.structure, pi, genome, bits_exact)
            value_brute = orientation_cost(self.structure, pi, genome, bits_brute)
            self.assertAlmostEqual(value_exact, value_brute, places=9)
            # 也必须不劣于"不做任何反转"
            zeros = tuple(0 for _ in pi)
            self.assertLessEqual(value_exact, orientation_cost(self.structure, pi, genome, zeros) + 1e-9)

    def test_orientation_does_not_change_internal_cost(self) -> None:
        """对称代价下整块反转不改变块内路径长度（方向只影响接缝）。"""
        instance = _instance()
        clusterer = SequentialClusterer()
        evaluator = Evaluator(instance, EuclideanCost(), regime="no_home")
        blocks = tuple(
            tuple(int(pid) for pid in segment)
            for segment in clusterer.partition(instance).segments
        )
        if len(blocks) != instance.n_groups:
            self.skipTest("no_home needs segments == cup groups")
        structure = build_block_structure(
            instance, evaluator.cost_model, blocks, tables=evaluator.tables
        )
        genome = Genome(blocks)
        pi = tuple(range(len(blocks)))
        base = evaluator.evaluate(list(flatten(pi, genome)))
        baseline_internal = base.cost_breakdown["internal"]
        for mask in range(1 << len(blocks)):
            inner = tuple(
                block[::-1] if (mask >> index) & 1 else block
                for index, block in enumerate(genome.inner)
            )
            solution = evaluator.evaluate(list(flatten(pi, Genome(inner))))
            self.assertAlmostEqual(
                solution.cost_breakdown["internal"], baseline_internal, places=9
            )

    def test_identity_solver_is_a_noop(self) -> None:
        from msgrp.search.block_islands import IdentityOrientation

        bits = IdentityOrientation().solve(
            self.structure, tuple(range(self.structure.n_blocks)), self.genome
        )
        self.assertEqual(bits, tuple(0 for _ in range(self.structure.n_blocks)))


class TestSizingPolicy(unittest.TestCase):
    """规模调度的语义（纯单元测试，不跑搜索）。"""

    def _islands(self):
        return [
            Island(pi=(0, 1), size=4, best_cost=float(cost))
            for cost in (100.0, 200.0, 300.0, 400.0)
        ]

    def _state(self, phase: str, slots: int = 16) -> SizingState:
        return SizingState(
            phase=phase,
            initial_size=4,
            min_size=1,
            max_size=8,
            alpha=0.25,
            gamma=0.25,
            shrink=0.5,
            warmup_evals=0,
            generation=5,
            slots=slots,
        )

    def test_explore_phase_keeps_sizes_equal(self) -> None:
        from msgrp.search.block_islands import RacingSizing

        islands = self._islands()
        for island in islands:
            island.evals = 10
        RacingSizing().rebalance(islands, self._state("explore"))
        self.assertEqual({island.size for island in islands if island.alive}, {4})

    def test_exploit_phase_shrinks_the_bottom_and_grows_the_top(self) -> None:
        from msgrp.search.block_islands import RacingSizing

        islands = self._islands()
        for island in islands:
            island.evals = 10
        RacingSizing().rebalance(islands, self._state("exploit"))
        costs = [island.best_cost for island in islands]
        best = islands[int(np.argmin(costs))]
        worst = islands[int(np.argmax(costs))]
        self.assertGreaterEqual(best.size, 5)
        self.assertLessEqual(worst.size, 2)
        self.assertLessEqual(
            sum(island.size for island in islands), 16
        )

    def test_warmup_protects_young_islands(self) -> None:
        from msgrp.search.block_islands import RacingSizing

        islands = self._islands()
        for island in islands:
            island.evals = 0  # 全部未过热身
        state = self._state("exploit")
        state.warmup_evals = 8
        RacingSizing().rebalance(islands, state)
        self.assertEqual(len([island for island in islands if island.alive]), 4)

    def test_equal_policy_never_changes_sizes(self) -> None:
        from msgrp.search.block_islands import EqualSizing

        islands = self._islands()
        for island in islands:
            island.size = 3
        EqualSizing().rebalance(islands, self._state("exploit"))
        self.assertEqual({island.size for island in islands}, {4})


class TestAlgorithmContract(unittest.TestCase):
    """算法级契约：预算、可行性、可复现、可复算、退化实例。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.instance = _instance()
        cls.regime = "no_home"
        cls.blocks = tuple(
            tuple(int(pid) for pid in segment)
            for segment in SequentialClusterer().partition(cls.instance).segments
        )

    def _run(self, evals: int, seed: int = 0, **kwargs):
        evaluator = Evaluator(
            self.instance, EuclideanCost(), regime=self.regime, clusterer=SequentialClusterer()
        )
        result = BlockIslandSearch(**kwargs).solve(
            evaluator, Budget(max_evaluations=evals, seed=seed)
        )
        return evaluator, result

    def test_runs_within_budget_and_returns_a_permutation(self) -> None:
        _, result = self._run(120)
        self.assertTrue(result.feasible)
        self.assertLessEqual(result.evaluations, 120)
        self.assertEqual(sorted(result.best_sequence), sorted(self.instance.part_ids))
        self.assertTrue(math.isfinite(result.best_cost))

    def test_solution_passes_independent_verification(self) -> None:
        evaluator, result = self._run(120)
        report = verify_solution(
            self.instance, evaluator.cost_model, result.solution, tables=evaluator.tables
        )
        self.assertTrue(report.ok, msg=report.messages)

    def test_is_deterministic_for_a_seed(self) -> None:
        _, first = self._run(80, seed=3)
        _, second = self._run(80, seed=3)
        self.assertAlmostEqual(first.best_cost, second.best_cost, places=9)
        self.assertEqual(first.best_sequence, second.best_sequence)

    def test_population_invariants_are_reported(self) -> None:
        _, result = self._run(120)
        runtime = result.meta["params"]["runtime"]
        self.assertGreaterEqual(runtime["generations"], 1)
        self.assertGreaterEqual(runtime["n_pi_candidates"], 1)
        islands = runtime["islands"]
        self.assertTrue(islands)
        for island in islands:
            self.assertIn(island["size"], range(0, 9))
            if island["alive"]:
                self.assertGreaterEqual(island["size"], 1)

    def test_per_round_degrades_to_a_single_island(self) -> None:
        evaluator = Evaluator(self.instance, EuclideanCost())  # per_round
        result = BlockIslandSearch().solve(evaluator, Budget(max_evaluations=80, seed=0))
        runtime = result.meta["params"]["runtime"]
        self.assertEqual(runtime["n_pi_candidates"], 1)
        self.assertIsNotNone(runtime["degraded_reason"])
        self.assertTrue(result.feasible)

    def test_orientation_channel_runs_when_enabled(self) -> None:
        _, result = self._run(200, orient_every=2)
        runtime = result.meta["params"]["runtime"]
        self.assertGreaterEqual(runtime.get("orientation_checks", 0), 1)
        self.assertGreaterEqual(runtime["orientation_steps"], 0)

    def test_tiny_instance_does_not_crash(self) -> None:
        for n_parts in (1, 2):
            instance = _instance(n_parts=n_parts, n_groups=1)
            evaluator = Evaluator(instance, EuclideanCost(), regime="per_round")
            result = BlockIslandSearch().solve(
                evaluator, Budget(max_evaluations=8, seed=0)
            )
            self.assertTrue(result.feasible)
            self.assertEqual(len(result.best_sequence), n_parts)

    def test_registered_in_searchers(self) -> None:
        self.assertIn("block_islands", SEARCHERS.names())
        self.assertEqual(BlockIslandSearch().describe()["name"], "block_islands")


if __name__ == "__main__":
    unittest.main()
