"""接缝（片段之间的衔接项）专项研究脚本。

回答一个问题的四个层次：

**"首尾窗口的零件到底值多少？"**

在 ``no_home`` 口径（一次性抓取、无复位点）下，真实目标与分解目标的差额**恰好**是
片段之间的衔接项。第 3 阶段的精确分配器按构造完全不管衔接项，所以这块差额是搜索唯一
还没利用的空间——本脚本把它逐层拆开：

===============  ==================================================
A0  baseline     现有算法，同一 k-means 划分（``cluster_blocks``）与预算
A1  u=0          块内构造（最近邻 + or-opt 代理）+ 精确打分的块序枚举
A2  u=4, 无扫掠   在 A1 之上把每侧 2 个端点零件钉到首尾（只钉扎，不做窗口搜索）
A3  u=4          在 A2 之上做首尾窗口邻域搜索（完整算法）
===============  ==================================================

表格按 ``internal``（块内）与 ``connection``（接缝）两列分开报告，因为**创新点的主张
就是"用一点点块内代价换掉大量接缝代价"**；只看总成本会把这个机制藏起来。

运行::

    python scripts/study_seams.py
    python scripts/study_seams.py --instance data/one_pass_60.json --evals 120 --seeds 0 1
    python scripts/study_seams.py --seeds 0 1 2 3 4 --evals 300

注意：一次精确评估 = ``片段数 x 吸盘组数`` 次位掩码 DP（60 零件 / 5x12 吸盘 约 90 ms
未命中缓存时；分配器的 ``(片段, 组)`` 记忆化会把它压到 ~20 ms），所以本脚本默认只跑
两个种子、120 次评估。
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from msgrp.core.cost_models import COST_MODELS  # noqa: E402
from msgrp.data import load_instance  # noqa: E402
from msgrp.decomposition.clustering import CLUSTERERS  # noqa: E402
from msgrp.evaluation import (  # noqa: E402
    Evaluator,
    NoHomeMstBound,
    partition_from_solution,
    verify_solution,
)
from msgrp.search import SEARCHERS, Budget  # noqa: E402


def _arms(evals: int) -> list[dict]:
    """四个消融臂（名称、算法、参数、说明）。"""
    return [
        {
            "name": "A0_baseline",
            "algorithm": "nearest_neighbour",
            "params": {},
            "note": "现有算法（同划分、同预算）",
        },
        {
            "name": "A1_u0",
            "algorithm": "boundary_stitched",
            "params": {"u": 0},
            "note": "块内构造 + 块序枚举（不钉扎）",
        },
        {
            "name": "A2_pin_only",
            "algorithm": "boundary_stitched",
            "params": {"u": 4, "max_sweeps": 0},
            "note": "只钉扎端点（无接缝精化）",
        },
        {
            "name": "A3_full",
            "algorithm": "boundary_stitched",
            "params": {"u": 4, "max_sweeps": 3},
            "note": "完整：钉扎 + 接缝精化（实现位姿 + 穷举 + 联合枚举）",
        },
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="接缝（首尾窗口）消融研究")
    parser.add_argument("--instance", default="data/one_pass_60.json")
    parser.add_argument("--regime", default="no_home")
    parser.add_argument("--cost-model", default="euclidean")
    parser.add_argument("--clusterer", default="cluster_blocks")
    parser.add_argument("--evals", type=int, default=120)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--extra-algorithm", default="insertion_local_search",
                        help="额外加入 A0 组的对照算法（留空可关闭）")
    parser.add_argument("--plot", default=None,
                        help="把最好解画成图（簇着色 + 同色深色标记接缝调优零件）")
    args = parser.parse_args()

    instance = load_instance(args.instance)
    cost_model = COST_MODELS.build(args.cost_model)
    print(f"实例 {instance.name}: {instance.n_parts} 零件 / {instance.n_cups} 吸盘 / "
          f"{instance.n_groups} 组（规模 {instance.group_sizes()}）, 口径 {args.regime}")
    print(f"预算 {args.evals} 次精确评估 x 种子 {args.seeds}\n")

    rows: list[dict] = []
    for arm in _arms(args.evals):
        for seed in args.seeds:
            evaluator = Evaluator(
                instance,
                cost_model,
                regime=args.regime,
                clusterer=CLUSTERERS.build(args.clusterer),
            )
            search = SEARCHERS.build(arm["algorithm"], **arm["params"])
            started = time.perf_counter()
            result = search.solve(evaluator, Budget(max_evaluations=args.evals, seed=seed))
            elapsed = time.perf_counter() - started
            if not result.feasible:
                print(f"  {arm['name']:<14} seed={seed} 不可行")
                continue
            detail = result.solution.cost_breakdown
            report = verify_solution(
                instance, evaluator.cost_model, result.solution, tables=evaluator.tables
            )
            rows.append(
                {
                    "arm": arm["name"],
                    "note": arm["note"],
                    "seed": seed,
                    "total": result.best_cost,
                    "internal": detail["internal"],
                    "connection": detail["connection"],
                    "evaluations": result.evaluations,
                    "seconds": elapsed,
                    "verified": report.ok,
                }
            )

    if not rows:
        print("没有任何可行解。")
        return 1

    print("=" * 96)
    print(f"{'臂':<14}{'说明':<28}{'总成本':>11}{'块内':>11}{'接缝':>10}{'接缝占比':>10}")
    print("-" * 96)
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["arm"], []).append(row)
    for arm_name, items in grouped.items():
        total = statistics.fmean(item["total"] for item in items)
        internal = statistics.fmean(item["internal"] for item in items)
        connection = statistics.fmean(item["connection"] for item in items)
        share = 100.0 * connection / max(total, 1e-9)
        print(f"{arm_name:<14}{items[0]['note']:<28}{total:>11.1f}{internal:>11.1f}"
              f"{connection:>10.1f}{share:>9.1f}%")
    print("-" * 96)

    def mean_of(arm_name: str, key: str) -> float | None:
        items = grouped.get(arm_name)
        return statistics.fmean(item[key] for item in items) if items else None

    base_total = mean_of("A0_baseline", "total")
    base_conn = mean_of("A0_baseline", "connection")
    print("相对 A0_baseline（正数 = 更好 = 成本更低）：")
    for arm_name in ("A1_u0", "A2_pin_only", "A3_full"):
        total = mean_of(arm_name, "total")
        connection = mean_of(arm_name, "connection")
        if total is None or base_total is None:
            continue
        gain = 100.0 * (base_total - total) / base_total
        conn_gain = (
            100.0 * (base_conn - connection) / base_conn
            if connection is not None and base_conn
            else 0.0
        )
        print(f"  {arm_name:<14} 总成本降低 {gain:5.1f}%    接缝降低 {conn_gain:5.1f}%")
    print()

    best = min(rows, key=lambda item: item["total"])
    print(f"最好解来自 {best['arm']} (seed={best['seed']}): Z = {best['total']:.1f}")
    evaluator = Evaluator(
        instance, cost_model, regime=args.regime, clusterer=CLUSTERERS.build(args.clusterer)
    )
    result = SEARCHERS.build(
        next(arm for arm in _arms(args.evals) if arm["name"] == best["arm"])["algorithm"],
        **next(arm for arm in _arms(args.evals) if arm["name"] == best["arm"])["params"],
    ).solve(evaluator, Budget(max_evaluations=args.evals, seed=best["seed"]))
    bound = NoHomeMstBound().compute(
        instance,
        evaluator.cost_model,
        partition_from_solution(result.solution),
        tables=evaluator.tables,
        regime=args.regime,
    )
    if bound.valid and bound.value > 0:
        gap = 100.0 * (best["total"] - bound.value) / bound.value
        print(f"认证下界 no_home_mst = {bound.value:.1f}（valid={bound.valid}）, "
              f"gap = {gap:.1f}%")
        print("  注：该界松弛了吸盘单射性，在宽吸盘组（每组 12 个）下非常松——"
              "它是有效性证书，不是质量刻度。")
    print(f"校验: {sum(1 for row in rows if row['verified'])}/{len(rows)} 条解可独立复算")

    if args.plot:
        from msgrp.viz import plot_cluster_seams, save_figure

        arm = next(item for item in _arms(args.evals) if item["name"] == best["arm"])
        u2 = int(arm["params"].get("u", 0)) // 2
        seam_axes = plot_cluster_seams(instance, result.solution, u2=u2)
        figure_path = save_figure(seam_axes[0].figure, args.plot)
        print(f"图: {figure_path}  （簇着色 + 同色深色标记接缝调优零件，u/2 = {u2}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
