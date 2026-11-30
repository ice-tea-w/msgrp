"""接缝结构：零件对矩阵、端点指派、幂等解码器与首尾窗口。

被测性质与"为什么它必须成立"：

* **零件对矩阵组受限**：若允许每个零件用全部吸盘，``min`` 会把几何吃掉，矩阵失去
  判别力（实测中位数 200 -> 7.8）。
* **端点指派是互斥的**：同一个零件不能同时当"朝前驱"和"朝后继"的端点——这是指派
  问题（Hungarian）而不是两次独立取最小。
* **端点选择达到接缝最优**：两侧都按亲和度取最小，则跨片段的最小接缝等于全局最小。
* **解码幂等**：重复解码不得漂移，否则"块顺序改变 ⇒ 头尾零件换位置"会不稳定。
* **块顺序反转时头尾互换**：``no_home`` 下整体反向成本不变，两个端点的角色必须跟着
  换，否则钉扎会钉在错误的一侧。
"""

from __future__ import annotations

import unittest

import numpy as np

from msgrp.core.cost_models import EuclideanCost
from msgrp.data import InstanceConfig, generate_instance
from msgrp.decomposition.boundary import (
    block_windows,
    build_block_structure,
    decode,
    regime_is_single_pass,
    select_endpoints,
)
from msgrp.decomposition.clustering import ClusterBlockClusterer
from msgrp.evaluation import Evaluator


def one_pass_instance(n_parts: int = 24, n_groups: int = 3, cols: int = 2, rows: int = 4, seed: int = 11):
    return generate_instance(
        InstanceConfig(
            name=f"seam_{n_parts}",
            seed=seed,
            n_groups=n_groups,
            cup_cols=cols,
            cup_rows=rows,
            part_layout="numpy_uniform",
            n_parts=n_parts,
            field_size=(300.0, 300.0),
            home=(-200.0, 0.0, 200.0),
        )
    )


class TestBlockStructure(unittest.TestCase):
    """零件对矩阵的基本性质。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.instance = one_pass_instance()
        cls.evaluator = Evaluator(cls.instance, EuclideanCost(), regime="no_home")
        cls.clusterer = ClusterBlockClusterer(seed=0)
        cls.blocks = tuple(
            tuple(segment) for segment in cls.clusterer.partition(cls.instance).segments
        )
        cls.structure = build_block_structure(
            cls.instance,
            cls.evaluator.cost_model,
            cls.blocks,
            tables=cls.evaluator.tables,
        )

    def test_shape_and_symmetry(self) -> None:
        pair = self.structure.pair_cost
        self.assertEqual(pair.shape, (self.instance.n_parts, self.instance.n_parts))
        self.assertTrue(np.allclose(pair, pair.T))
        self.assertTrue(np.allclose(np.diag(pair), 0.0))

    def test_affinity_is_the_minimum_over_the_other_block(self) -> None:
        for block, parts in enumerate(self.structure.blocks):
            for part_id in self.instance.part_ids:
                if self.structure.labels[part_id] == block:
                    continue
                expected = min(
                    self.structure.steps_between(part_id, other) for other in parts
                )
                self.assertAlmostEqual(
                    self.structure.affinity_of(part_id, block), expected, places=9
                )

    def test_attach_is_within_block_only(self) -> None:
        for block, parts in enumerate(self.structure.blocks):
            if len(parts) <= 1:
                continue
            for part_id in parts:
                expected = min(
                    self.structure.steps_between(part_id, other)
                    for other in parts
                    if other != part_id
                )
                self.assertAlmostEqual(self.structure.attach_of(part_id), expected, places=9)

    def test_group_restricted_matrix_is_not_degenerate(self) -> None:
        """组受限矩阵必须保留几何结构；全吸盘松弛会塌缩（回归护栏）。"""
        pair = self.structure.pair_cost
        off_diagonal = pair[~np.eye(self.instance.n_parts, dtype=bool)]
        self.assertGreater(float(np.median(off_diagonal)), 1.0)

    def test_centroid_distance_uses_the_part_space_centroid(self) -> None:
        """没有实现位姿时，簇心是零件空间 XY 的质心。"""
        planar = self.instance.part_positions[:, :2]
        for block, parts in enumerate(self.structure.blocks):
            rows = [self.instance.part_index(pid) for pid in parts]
            centroid = planar[rows].mean(axis=0)
            for part_id in self.instance.part_ids:
                if self.structure.labels[part_id] == block:
                    continue
                row = self.instance.part_index(part_id)
                expected = float(np.linalg.norm(planar[row] - centroid))
                self.assertAlmostEqual(
                    self.structure.centroid_distance_of(part_id, block),
                    expected,
                    places=9,
                )

    def test_centroid_distance_uses_tcp_positions_when_available(self) -> None:
        """给了实现位姿后，簇心变成 TCP 空间的质心。"""
        from msgrp.decomposition.clustering import ClusterBlockClusterer

        evaluator = Evaluator(self.instance, EuclideanCost(), regime="no_home",
                              clusterer=ClusterBlockClusterer(seed=0))
        solution = evaluator.evaluate()
        part_cups = {
            int(pid): int(cid)
            for r in solution.rounds
            for pid, cid in zip(r.part_ids, r.cup_ids)
        }
        structure = build_block_structure(
            self.instance,
            evaluator.cost_model,
            tuple(tuple(s) for s in evaluator.clusterer.partition(self.instance).segments),
            tables=evaluator.tables,
            part_cups=part_cups,
        )
        self.assertIsNotNone(structure.tcp_positions)
        for block, parts in enumerate(structure.blocks):
            rows = [self.instance.part_index(pid) for pid in parts]
            centroid = structure.tcp_positions[rows].mean(axis=0)
            for part_id in self.instance.part_ids:
                if structure.labels[part_id] == block:
                    continue
                row = self.instance.part_index(part_id)
                expected = float(
                    np.linalg.norm(structure.tcp_positions[row] - centroid)
                )
                self.assertAlmostEqual(
                    structure.centroid_distance_of(part_id, block), expected, places=9
                )

    def test_score_of_dispatches_and_rejects_unknown(self) -> None:
        part_id = self.instance.part_ids[0]
        block = (self.structure.labels[part_id] + 1) % self.structure.n_blocks
        self.assertAlmostEqual(
            self.structure.score_of(part_id, block, "centroid"),
            self.structure.centroid_distance_of(part_id, block),
        )
        self.assertAlmostEqual(
            self.structure.score_of(part_id, block, "min_affinity"),
            self.structure.affinity_of(part_id, block),
        )
        with self.assertRaises(ValueError):
            self.structure.score_of(part_id, block, "nope")
        with self.assertRaises(ValueError):
            select_endpoints(self.structure, [0, 1], 1, criterion="nope")


class TestEndpointSelection(unittest.TestCase):
    """端点指派与接缝最优性。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.instance = one_pass_instance(n_parts=24, n_groups=3)
        cls.evaluator = Evaluator(cls.instance, EuclideanCost(), regime="no_home")
        cls.clusterer = ClusterBlockClusterer(seed=0)
        cls.blocks = tuple(
            tuple(segment) for segment in cls.clusterer.partition(cls.instance).segments
        )
        cls.structure = build_block_structure(
            cls.instance, cls.evaluator.cost_model, cls.blocks, tables=cls.evaluator.tables
        )
        cls.order = list(range(len(cls.blocks)))

    def test_endpoints_are_distinct_and_belong_to_their_block(self) -> None:
        endpoints = select_endpoints(self.structure, self.order, 2)
        seen: list[int] = []
        for block, (head, tail) in endpoints.items():
            members = set(self.structure.blocks[block])
            for part_id in tuple(head) + tuple(tail):
                self.assertIn(part_id, members)
                seen.append(part_id)
        self.assertEqual(len(seen), len(set(seen)), "a part was pinned twice")

    def test_endpoint_count_respects_u(self) -> None:
        endpoints = select_endpoints(self.structure, self.order, 2)
        for block, (head, tail) in endpoints.items():
            if block == self.order[0]:
                self.assertEqual(len(head), 0)  # 首块没有前驱
                self.assertEqual(len(tail), 2)
            elif block == self.order[-1]:
                self.assertEqual(len(head), 2)
                self.assertEqual(len(tail), 0)  # 末块没有后继
            else:
                self.assertEqual(len(head), 2)
                self.assertEqual(len(tail), 2)

    def test_assignment_minimises_directional_affinity_sum(self) -> None:
        """端点指派是"互斥约束下的最小化和"——用穷举对拍验证（``u/2 = 1``）。

        注意不能断言"每个接缝都取到全局最小"：一个零件只能待在一端，两个方向抢同一个
        零件时必然有一侧退到次优。这里验证的是它真正求解的那个问题——**对指定的判据**
        （``min_affinity`` 或 ``centroid``）取到互斥约束下的最小和。
        """
        order = self.order
        for criterion in ("min_affinity", "centroid"):
            with self.subTest(criterion=criterion):
                endpoints = select_endpoints(
                    self.structure, order, 1, gamma=0.0, criterion=criterion
                )
                for position in range(1, len(order) - 1):
                    block = order[position]
                    pred, succ = order[position - 1], order[position + 1]
                    head = endpoints[block][0][0]
                    tail = endpoints[block][1][0]
                    self.assertNotEqual(head, tail)
                    chosen = self.structure.score_of(
                        head, pred, criterion
                    ) + self.structure.score_of(tail, succ, criterion)
                    best = min(
                        self.structure.score_of(a, pred, criterion)
                        + self.structure.score_of(b, succ, criterion)
                        for a in self.structure.blocks[block]
                        for b in self.structure.blocks[block]
                        if a != b
                    )
                    self.assertAlmostEqual(chosen, best, places=9)

    def test_uncontested_junction_hits_the_oracle(self) -> None:
        """两个方向的最优零件不冲突时，该接缝取到全局最小（命题的适用情形）。"""
        u2 = 1
        endpoints = select_endpoints(
            self.structure, self.order, u2, gamma=0.0, criterion="min_affinity"
        )
        for index in range(len(self.order) - 1):
            left, right = self.order[index], self.order[index + 1]
            tail = endpoints[left][1]
            head = endpoints[right][0]
            if not tail or not head:
                continue
            best_left = min(
                self.structure.blocks[left],
                key=lambda pid: self.structure.affinity_of(pid, right),
            )
            best_right = min(
                self.structure.blocks[right],
                key=lambda pid: self.structure.affinity_of(pid, left),
            )
            if tail[0] != best_left or head[0] != best_right:
                continue  # 该方向被另一侧抢走了最优零件，命题不适用
            achieved = min(
                self.structure.steps_between(a, b) for a in tail for b in head
            )
            oracle = min(
                self.structure.steps_between(a, b)
                for a in self.structure.blocks[left]
                for b in self.structure.blocks[right]
            )
            self.assertAlmostEqual(achieved, oracle, places=9)

    def test_gamma_trades_seam_for_attachment(self) -> None:
        """``gamma > 0`` 会选更靠近自己片段的端点（attach 更小）。"""
        pure = select_endpoints(self.structure, self.order, 2, gamma=0.0)
        balanced = select_endpoints(self.structure, self.order, 2, gamma=0.5)

        def mean_attach(endpoints) -> float:
            values = [
                self.structure.attach_of(part_id)
                for head, tail in endpoints.values()
                for part_id in tuple(head) + tuple(tail)
            ]
            return float(np.mean(values)) if values else 0.0

        self.assertLessEqual(mean_attach(balanced), mean_attach(pure) + 1e-9)

    def test_u_zero_means_no_pinning(self) -> None:
        endpoints = select_endpoints(self.structure, self.order, 0)
        self.assertTrue(all(head == () and tail == () for head, tail in endpoints.values()))

    def test_reversal_swaps_head_and_tail(self) -> None:
        forward = select_endpoints(self.structure, self.order, 2)
        backward = select_endpoints(self.structure, reversed(self.order), 2)
        middle = self.order[1]
        self.assertNotEqual(
            (forward[middle][0], forward[middle][1]),
            (backward[middle][0], backward[middle][1]),
            "reversing the block order must re-pick which side is head",
        )

    def test_small_block_degrades_gracefully(self) -> None:
        instance = one_pass_instance(n_parts=3, n_groups=2, cols=2, rows=2)
        evaluator = Evaluator(instance, EuclideanCost(), regime="no_home")
        structure = build_block_structure(
            instance,
            evaluator.cost_model,
            ((0,), (1, 2)),
            tables=evaluator.tables,
        )
        endpoints = select_endpoints(structure, [0, 1], 2)
        self.assertEqual(endpoints[0], ((), ()))  # 单零件片段无法钉扎


class TestDecoder(unittest.TestCase):
    """解码器的幂等性与"钉扎到两端"。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.instance = one_pass_instance(n_parts=24, n_groups=3)
        cls.evaluator = Evaluator(cls.instance, EuclideanCost(), regime="no_home")
        cls.clusterer = ClusterBlockClusterer(seed=0)
        cls.blocks = tuple(
            tuple(segment) for segment in cls.clusterer.partition(cls.instance).segments
        )
        cls.structure = build_block_structure(
            cls.instance, cls.evaluator.cost_model, cls.blocks, tables=cls.evaluator.tables
        )
        cls.order = list(range(len(cls.blocks)))
        cls.inner = {b: list(block) for b, block in enumerate(cls.blocks)}

    def test_decode_returns_a_permutation(self) -> None:
        endpoints = select_endpoints(self.structure, self.order, 2)
        sequence = decode(self.structure, self.order, self.inner, endpoints)
        self.assertEqual(sorted(sequence), sorted(self.instance.part_ids))

    def test_decode_is_idempotent(self) -> None:
        endpoints = select_endpoints(self.structure, self.order, 2)
        first = decode(self.structure, self.order, self.inner, endpoints)
        regrouped = {
            block: [pid for pid in first if self.structure.labels[pid] == block]
            for block in self.order
        }
        second = decode(self.structure, self.order, regrouped, endpoints)
        self.assertEqual(first, second)

    def test_pinned_parts_sit_at_the_ends(self) -> None:
        endpoints = select_endpoints(self.structure, self.order, 2)
        sequence = decode(self.structure, self.order, self.inner, endpoints)
        for position, block in enumerate(self.order):
            head, tail = endpoints[block]
            length = len(self.structure.blocks[block])
            start = sum(len(self.structure.blocks[b]) for b in self.order[:position])
            block_slice = sequence[start : start + length]
            if head:
                self.assertEqual(set(block_slice[: len(head)]), set(head))
            if tail:
                self.assertEqual(set(block_slice[-len(tail) :]), set(tail))

    def test_closest_to_predecessor_is_first(self) -> None:
        """头部的第一个零件必须是"朝前驱分数最小"的那个——它才真正贴着接缝。"""
        for criterion in ("min_affinity", "centroid"):
            with self.subTest(criterion=criterion):
                endpoints = select_endpoints(
                    self.structure, self.order, 2, criterion=criterion
                )
                sequence = decode(self.structure, self.order, self.inner, endpoints)
                for position in range(1, len(self.order)):
                    block = self.order[position]
                    pred = self.order[position - 1]
                    head = endpoints[block][0]
                    if not head:
                        continue
                    start = sum(
                        len(self.structure.blocks[b]) for b in self.order[:position]
                    )
                    first = sequence[start]
                    self.assertEqual(first, head[0])
                    self.assertAlmostEqual(
                        self.structure.score_of(first, pred, criterion),
                        min(
                            self.structure.score_of(pid, pred, criterion)
                            for pid in head
                        ),
                        places=9,
                    )


class TestWindows(unittest.TestCase):
    """首尾窗口的切分。"""

    def test_windows_cover_the_ends(self) -> None:
        order = {0: [1, 2, 3, 4, 5, 6], 1: [7, 8, 9]}
        windows = block_windows(order, 2)
        self.assertEqual(windows[0], ((0, 1), (4, 5)))
        self.assertEqual(windows[1], ((0, 1), (1, 2)))

    def test_window_wider_than_block_is_clamped(self) -> None:
        windows = block_windows({0: [1, 2]}, 5)
        self.assertEqual(windows[0], ((0, 1), (0, 1)))

    def test_zero_window_is_empty(self) -> None:
        windows = block_windows({0: [1, 2, 3]}, 0)
        self.assertEqual(windows[0], ((), ()))


class TestRegimeHelper(unittest.TestCase):
    def test_single_pass_detection(self) -> None:
        self.assertTrue(regime_is_single_pass("no_home"))
        self.assertFalse(regime_is_single_pass("per_round"))
        self.assertFalse(regime_is_single_pass(None))


if __name__ == "__main__":
    unittest.main()
