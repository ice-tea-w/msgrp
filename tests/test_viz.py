"""接缝可视化：``plot_cluster_seams`` 的编码规则与冒烟测试。

被测的是两条编码约定（图能不能看是次要的，**颜色与标记的语义**必须固定）：

* 每个片段（簇）一种颜色；
* 用于接缝调优的零件用**同一颜色压暗**标记，且只出现在"有邻居的那一侧"——首段没有
  前驱、末段没有后继，那里的端点不是为接缝而选的，因此不标记。

matplotlib 是可选依赖，缺失时绘图用例自动 skip。
"""

from __future__ import annotations

import unittest

from msgrp.core.solution import RoundSolution, Solution
from msgrp.data import InstanceConfig, generate_instance
from msgrp.evaluation import Evaluator
from msgrp.core.cost_models import EuclideanCost
from msgrp.viz.plots import _darken, _seam_positions, seam_costs


def _fake_solution(sizes: tuple[int, ...]) -> Solution:
    """按给定片段规模造一个只有零件序列的解（足够测位置标记）。"""
    rounds = []
    cursor = 0
    for index, size in enumerate(sizes):
        part_ids = tuple(range(cursor, cursor + size))
        cursor += size
        rounds.append(
            RoundSolution(
                index=index,
                group_id=index,
                part_ids=part_ids,
                cup_ids=tuple(range(size)),
                connection=0.0,
            )
        )
    return Solution(
        instance_name="fake",
        cost_model="euclidean",
        regime="no_home",
        rounds=rounds,
    )


class TestDarken(unittest.TestCase):
    def test_darken_preserves_hue_and_reduces_all_channels(self) -> None:
        rgba = (0.4, 0.6, 0.8, 1.0)
        darker = _darken(rgba, 0.5)
        self.assertEqual(darker[3], 1.0)
        for a, b in zip(rgba[:3], darker[:3]):
            self.assertAlmostEqual(b, a * 0.5)
        self.assertLess(sum(darker[:3]), sum(rgba[:3]))


class TestSeamPositions(unittest.TestCase):
    """只标记"有邻居的那一侧"。"""

    def test_heads_and_tails_follow_the_neighbours(self) -> None:
        solution = _fake_solution((3, 3, 3))
        seams = _seam_positions(solution, u2=1)
        heads = {index for index, _, side in seams if side == "head"}
        tails = {index for index, _, side in seams if side == "tail"}
        self.assertEqual(heads, {1, 2}, "首段没有前驱，不应有 head")
        self.assertEqual(tails, {0, 1}, "末段没有后继，不应有 tail")

    def test_counts_match_u(self) -> None:
        solution = _fake_solution((4, 4, 4))
        seams = _seam_positions(solution, u2=2)
        # 2 个内部接缝面各有 head 与 tail 两端，每端 2 个零件
        self.assertEqual(len([s for s in seams if s[2] == "head"]), 4)
        self.assertEqual(len([s for s in seams if s[2] == "tail"]), 4)
        self.assertEqual(len(seams), 8)

    def test_zero_means_no_marking(self) -> None:
        self.assertEqual(_seam_positions(_fake_solution((3, 3)), u2=0), [])

    def test_single_round_has_no_seam(self) -> None:
        self.assertEqual(_seam_positions(_fake_solution((5,)), u2=2), [])

    def test_marking_is_clamped_on_tiny_blocks(self) -> None:
        """块太小（2 个零件）时每侧最多 1 个，且不能重复标记同一个零件。"""
        seams = _seam_positions(_fake_solution((2, 2, 2)), u2=2)
        for index in (1,):
            marked = [pid for r, pid, _ in seams if r == index]
            self.assertEqual(len(marked), len(set(marked)))
        self.assertLessEqual(len(seams), 4)


class TestSeamCosts(unittest.TestCase):
    """接缝代价必须等于"后继轮次的 connection"，求和 == 明细里的 connection。"""

    def test_seam_belongs_to_the_following_round(self) -> None:
        solution = _fake_solution((3, 3, 3))
        for index, round_solution in enumerate(solution.rounds):
            round_solution.connection = float(index) * 10.0  # 0, 10, 20
        self.assertEqual(seam_costs(solution), [10.0, 20.0])

    def test_length_is_one_less_than_rounds(self) -> None:
        self.assertEqual(seam_costs(_fake_solution((2, 2, 2, 2))), [0.0, 0.0, 0.0])
        self.assertEqual(seam_costs(_fake_solution((4,))), [])

    def test_sum_matches_the_connection_breakdown_on_a_real_solution(self) -> None:
        from msgrp.core.cost_models import EuclideanCost
        from msgrp.decomposition.clustering import ClusterBlockClusterer

        instance = generate_instance(
            InstanceConfig(
                name="seam_sum",
                seed=3,
                n_groups=3,
                cup_cols=1,
                cup_rows=3,
                part_layout="numpy_uniform",
                n_parts=6,
                field_size=(200.0, 200.0),
                home=(-150.0, 0.0, 200.0),
            )
        )
        evaluator = Evaluator(
            instance,
            EuclideanCost(),
            regime="no_home",
            clusterer=ClusterBlockClusterer(seed=0),
        )
        solution = evaluator.evaluate()
        self.assertTrue(solution.feasible)
        self.assertAlmostEqual(
            sum(seam_costs(solution)),
            solution.cost_breakdown["connection"],
            places=9,
        )


class TestPlotSmoke(unittest.TestCase):
    """实际渲染一次（把图存到临时目录，确认编码能落地）。"""

    def setUp(self) -> None:
        try:
            import matplotlib  # noqa: F401
        except ImportError:  # pragma: no cover
            self.skipTest("matplotlib is not installed")

    def _solution(self):
        instance = generate_instance(
            InstanceConfig(
                name="viz_probe",
                seed=3,
                n_groups=3,
                cup_cols=1,
                cup_rows=3,
                part_layout="numpy_uniform",
                n_parts=6,
                field_size=(200.0, 200.0),
                home=(-150.0, 0.0, 200.0),
            )
        )
        from msgrp.decomposition.clustering import ClusterBlockClusterer

        evaluator = Evaluator(
            instance,
            EuclideanCost(),
            regime="no_home",
            clusterer=ClusterBlockClusterer(seed=0),
        )
        return instance, evaluator.evaluate()

    def test_two_panels_and_a_saved_file(self) -> None:
        import matplotlib

        matplotlib.use("Agg")
        from msgrp.viz import plot_cluster_seams, save_figure

        from .support import temp_dir

        instance, solution = self._solution()
        self.assertTrue(solution.feasible)
        axes = plot_cluster_seams(instance, solution, u2=1)
        self.assertEqual(len(axes), 2)
        self.assertGreater(len(axes[0].collections), 0)
        self.assertGreater(len(axes[1].lines), 0)
        with temp_dir("viz_") as directory:
            path = save_figure(axes[0].figure, directory / "seams.png")
            self.assertTrue(path.exists())
            self.assertGreater(path.stat().st_size, 1000)

    def test_u2_zero_still_plots_clusters(self) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from msgrp.viz import plot_cluster_seams

        instance, solution = self._solution()
        axes = plot_cluster_seams(instance, solution, u2=0)
        # 只有每簇一个散点集合，没有接缝星形标记
        labels = [collection.get_label() for collection in axes[0].collections]
        self.assertFalse(any("seam" in str(label) for label in labels))
        plt.close(axes[0].figure)

    def test_requires_exactly_two_axes(self) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from msgrp.viz import plot_cluster_seams

        instance, solution = self._solution()
        figure, axes = plt.subplots(1, 1)
        with self.assertRaises(ValueError):
            plot_cluster_seams(instance, solution, axes=axes)
        plt.close(figure)


if __name__ == "__main__":
    unittest.main()
