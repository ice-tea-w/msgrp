"""聚类 / 轮次划分阶段的专项研究脚本。

回答两个问题，两者都是"聚类能不能作为创新点"的前提：

**A. 划分本身值多少？**（聚类 headroom）
   轮次内顺序固定为最近邻规则，只改变"哪些零件分到同一轮"：
   比较顺序切分、balanced_kmeans、greedy_capacitated（4 种目标函数），
   再做一个容量约束下的划分爬山（单零件迁移 + 两零件交换，目标为精确总成本），
   最后做"聚-序交替"以观察顺序搜索还能补多少。

**B. 轮数 / 每轮可用吸盘数值多少？**（容量粒度）
   在同一批吸盘与零件上，只改变每轮可用吸盘数 ``m``（等价于改变轮数
   ``K = n_parts / m``），观察总成本、进出占比与轮内行程的变化。
   当前实现把"一轮 = 一个吸盘组"写死（每组 6 个吸盘 ⇒ 5 轮），这里量化
   这个建模假设的代价。

运行::

    python scripts/study_clustering.py
    python scripts/study_clustering.py --instance data/large_168.json --order-budget 800

注意：``m > 14`` 时精确位掩码 DP 不可行，改用贪心分配，此时该行为**上界**，
表格中以"上界"标注。
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from msgrp.core.cost_models import EuclideanCost  # noqa: E402
from msgrp.core.instance import Instance  # noqa: E402
from msgrp.core.types import CupGroup  # noqa: E402
from msgrp.data import load_instance  # noqa: E402
from msgrp.decomposition.assignment import (  # noqa: E402
    MAX_EXACT_CUPS,
    LocalDPHungarianAssigner,
)
from msgrp.decomposition.clustering import (  # noqa: E402
    BalancedKMeansClusterer,
    GreedyCapacitatedClusterer,
    SequentialClusterer,
)
from msgrp.decomposition.interfaces import PartitionResult  # noqa: E402
from msgrp.decomposition.ordering import NearestNeighbourOrderer  # noqa: E402
from msgrp.evaluation import Evaluator, MstRelaxationBound, optimality_gap  # noqa: E402
from msgrp.search import Budget, InsertionLocalSearch  # noqa: E402


# --------------------------------------------------------------------------- #
# A. 划分 headroom
# --------------------------------------------------------------------------- #
def study_partition_headroom(instance: Instance, order_budget: int) -> None:
    """对比不同划分方案，并用划分爬山 + 聚序交替量化可改进空间。"""
    model = EuclideanCost()
    evaluator = Evaluator(instance, model)
    orderer = NearestNeighbourOrderer(metric="tcp")
    bound_model = MstRelaxationBound()
    capacity = instance.capacity
    rows: "list[tuple[str, float, float, float]]" = []

    to_indices = lambda segments: [  # noqa: E731
        [instance.part_index(pid) for pid in segment] for segment in segments
    ]

    def evaluate(indices, *, order_within: bool):
        segments = tuple(
            tuple(instance.parts[i].id for i in cluster) for cluster in indices
        )
        if order_within:
            segments = tuple(orderer.order(instance, segment) for segment in segments)
        return evaluator.evaluate(partition=PartitionResult(segments=segments))

    def record(label: str, indices, *, order_within: bool) -> float:
        solution = evaluate(indices, order_within=order_within)
        partition = PartitionResult(
            segments=tuple(r.part_ids for r in solution.rounds),
            group_ids=tuple(r.group_id for r in solution.rounds),
        )
        bound = bound_model.compute(instance, model, partition, tables=evaluator.tables)
        detail = solution.cost_breakdown
        total = solution.total_cost
        overhead = (detail["entry"] + detail["exit"] + detail["connection"]) / total
        rows.append((label, total, bound.value, overhead))
        return total

    def climb(indices, *, order_within: bool, passes: int = 6):
        """容量约束下的迁移 + 交换爬山（目标：精确总成本）。"""
        current = [list(cluster) for cluster in indices]
        best = evaluate(current, order_within=order_within).total_cost
        evaluations = 0
        for _ in range(passes):
            moved = False
            for i, j in itertools.permutations(range(len(current)), 2):
                if len(current[j]) >= capacity:
                    continue
                for index in range(len(current[i])):
                    candidate = [list(cluster) for cluster in current]
                    candidate[j].append(candidate[i].pop(index))
                    evaluations += 1
                    if evaluate(candidate, order_within=order_within).total_cost < best - 1e-9:
                        current = candidate
                        best = evaluate(candidate, order_within=order_within).total_cost
                        moved = True
                        break
                if moved:
                    break
            if moved:
                continue
            for i, j in itertools.combinations(range(len(current)), 2):
                for a in range(len(current[i])):
                    for b in range(len(current[j])):
                        candidate = [list(cluster) for cluster in current]
                        candidate[i][a], candidate[j][b] = candidate[j][b], candidate[i][a]
                        evaluations += 1
                        cost = evaluate(candidate, order_within=order_within).total_cost
                        if cost < best - 1e-9:
                            current, best, moved = candidate, cost, True
                            break
                    if moved:
                        break
                if moved:
                    break
            if not moved:
                break
        return current, best, evaluations

    # 基线划分
    baselines = {
        "顺序切分（按零件编号）": to_indices(SequentialClusterer().partition(instance).segments),
        "balanced_kmeans": to_indices(BalancedKMeansClusterer(seed=0).partition(instance).segments),
    }
    for objective in ("radius", "mst", "home_roundtrip", "round_proxy"):
        baselines[f"greedy_capacitated({objective})"] = to_indices(
            GreedyCapacitatedClusterer(objective=objective, seed=0).partition(instance).segments
        )

    record("A0 顺序切分 + 零件编号顺序", baselines["顺序切分（按零件编号）"], order_within=False)
    for label, indices in baselines.items():
        record(f"A  聚类基线 {label}", indices, order_within=True)
    baseline_rows = [row for row in rows if row[0].startswith("A  ")]
    best_baseline_label, best_baseline_cost = min(
        ((row[0].replace("A  聚类基线 ", ""), row[1]) for row in baseline_rows),
        key=lambda item: item[1],
    )

    # 划分爬山
    keys = sorted({best_baseline_label, "balanced_kmeans", "greedy_capacitated(round_proxy)"})
    climbed: "dict[str, list[list[int]]]" = {}
    print("B 划分爬山（轮次内固定最近邻序，每次评估 = 完整精确分配）")
    for key in keys:
        indices, cost, evaluations = climb(baselines[key], order_within=True)
        climbed[key] = indices
        record(f"B  划分爬山 ← {key}", indices, order_within=True)
        print(f"     ← {key:<34} Z = {cost:>9.1f}   ({evaluations} 次划分评估)")
    best_climb_label, best_climb_cost = min(
        ((row[0].replace("B  划分爬山 ← ", ""), row[1]) for row in rows if row[0].startswith("B  ")),
        key=lambda item: item[1],
    )

    # 聚-序交替
    print(f"\nC 聚-序交替（顺序搜索预算 {order_budget} 次精确评估）")
    current = [list(cluster) for cluster in climbed[best_climb_label]]

    def order_search(indices):
        sequence = [instance.parts[i].id for cluster in indices for i in cluster]
        algorithm = InsertionLocalSearch(n_starts=1, operator="insert")
        result = algorithm.solve(
            evaluator, Budget(max_evaluations=order_budget, seed=0), sequence=sequence
        )
        regrouped = [
            [instance.part_index(pid) for pid in result.best_sequence[start : start + capacity]]
            for start in range(0, len(result.best_sequence), capacity)
        ]
        return regrouped, result.best_cost, result.evaluations

    clock = time.perf_counter()
    for iteration in (1, 2):
        current, cost, evaluations = order_search(current)
        record(f"C  交替-第{iteration}轮 顺序搜索后", current, order_within=False)
        print(f"     第 {iteration} 轮 顺序搜索  : Z = {cost:>9.1f}   ({evaluations} 次评估)")
        current, cost, evaluations = climb(current, order_within=False, passes=4)
        record(f"C  交替-第{iteration}轮 划分爬山后", current, order_within=False)
        print(f"     第 {iteration} 轮 保序划分爬山: Z = {cost:>9.1f}   ({evaluations} 次划分评估)")
    elapsed = time.perf_counter() - clock

    # 报表
    best_total = min(row[1] for row in rows)
    header = f"{'阶段 / 方案':<40}{'总成本':>10}{'认证下界':>10}{'间隙':>9}{'进出占比':>10}{'vs最好':>9}"
    print("\n" + header)
    print("-" * len(header))
    for label, total, lower, overhead in rows:
        print(
            f"{label:<40}{total:>10.1f}{lower:>10.1f}"
            f"{optimality_gap(lower, total):>9.1%}{overhead:>10.1%}{total / best_total - 1:>9.2%}"
        )
    print(
        f"\n仅划分（最好基线，最近邻轮内序）: {best_baseline_cost:>9.1f}\n"
        f"划分爬山后                      : {best_climb_cost:>9.1f}"
        f"   ({best_baseline_cost - best_climb_cost:+.1f}, "
        f"{(best_climb_cost - best_baseline_cost) / best_baseline_cost:+.2%})\n"
        f"聚-序交替后                     : {best_total:>9.1f}"
        f"   ({(best_total - best_climb_cost) / best_climb_cost:+.2%} 相对爬山后)"
        f"\n交替段耗时 {elapsed:.1f}s"
    )


# --------------------------------------------------------------------------- #
# B. 容量粒度
# --------------------------------------------------------------------------- #
def regroup_spatially(instance: Instance, n_groups: int) -> Instance:
    """按极角排序后把吸盘均分为 ``n_groups`` 个空间上连续的组。"""
    ordered = sorted(instance.cups, key=lambda cup: math.atan2(cup.offset.y, cup.offset.x))
    size = len(ordered) // n_groups
    groups = [
        CupGroup(
            id=index,
            cup_ids=tuple(cup.id for cup in ordered[index * size : (index + 1) * size]),
        )
        for index in range(n_groups)
    ]
    remap = {cup_id: group.id for group in groups for cup_id in group.cup_ids}
    cups = tuple(
        cup.__class__(
            id=cup.id,
            offset=cup.offset,
            group_id=remap[cup.id],
            max_load=cup.max_load,
            reliability=cup.reliability,
            meta=cup.meta,
        )
        for cup in instance.cups
    )
    return instance.__class__(
        name=instance.name,
        parts=instance.parts,
        cups=cups,
        cup_groups=tuple(groups),
        home=instance.home,
        motion=instance.motion,
        field_size=instance.field_size,
        forbidden=instance.forbidden,
        meta=dict(instance.meta),
    ).validate()


def study_capacity_granularity(base: Instance, capacities) -> None:
    """改变"每轮可用吸盘数"，观察成本 / 轮次 / 进出占比的变化。"""
    header = (
        f"{'方案':<24}{'每轮吸盘':>9}{'轮数':>6}{'总成本':>11}{'进出占比':>10}"
        f"{'轮内行程':>11}{'认证下界':>11}{'间隙':>9}{'备注':>8}"
    )
    print(header)
    print("-" * (len(header) + 6))

    def run_case(instance: Instance, label: str) -> None:
        capacity = instance.capacity
        k = math.ceil(instance.n_parts / capacity)
        exact_local = capacity <= min(MAX_EXACT_CUPS, 14)
        evaluator = Evaluator(
            instance,
            EuclideanCost(),
            clusterer=BalancedKMeansClusterer(n_clusters=k, capacity=capacity, seed=0),
            orderer=NearestNeighbourOrderer(metric="tcp"),
            assigner=LocalDPHungarianAssigner(
                local_solver="dp" if exact_local else "greedy",
                group_solver="hungarian",
            ),
        )
        solution = evaluator.evaluate()
        partition = PartitionResult(
            segments=tuple(r.part_ids for r in solution.rounds),
            group_ids=tuple(r.group_id for r in solution.rounds),
        )
        bound = MstRelaxationBound().compute(
            instance, evaluator.cost_model, partition, tables=evaluator.tables
        )
        detail = solution.cost_breakdown
        total = solution.total_cost
        overhead = (detail["entry"] + detail["exit"]) / total
        print(
            f"{label:<24}{capacity:>9}{solution.n_rounds:>6}{total:>11.1f}"
            f"{overhead:>10.1%}{detail['internal']:>11.1f}{bound.value:>11.1f}"
            f"{optimality_gap(bound.value, total):>9.1%}{'' if exact_local else '   上界':>8}"
        )

    run_case(base, "legacy 分组（参照）")
    for capacity in capacities:
        n_groups = max(1, math.ceil(base.n_parts / capacity))
        run_case(regroup_spatially(base, n_groups), f"按极角重分组 m={capacity}")


# --------------------------------------------------------------------------- #
def main(argv: "list[str] | None" = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", default="data/legacy_30.json")
    parser.add_argument("--order-budget", type=int, default=400)
    parser.add_argument(
        "--capacities",
        type=int,
        nargs="*",
        default=None,
        help="容量扫描的每轮吸盘数（默认：全部吸盘数 = 零件数、再折半）",
    )
    args = parser.parse_args(argv)

    instance = load_instance(args.instance)
    print(
        f"实例 {instance.name}：{instance.n_parts} 零件 / {instance.n_cups} 吸盘 / "
        f"{instance.n_groups} 组（每轮容量 {instance.capacity}）\n"
    )

    study_partition_headroom(instance, args.order_budget)
    print("\n" + "=" * 100 + "\n")
    capacities = args.capacities or [
        instance.n_parts,
        max(2, instance.n_parts // 2),
        max(2, instance.n_parts // 3),
        instance.capacity,
        max(2, instance.capacity - 1),
        max(2, instance.capacity // 2),
    ]
    study_capacity_granularity(instance, [c for c in dict.fromkeys(capacities) if c >= 2])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
