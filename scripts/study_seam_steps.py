"""接缝精化的"逐步改进"对照脚本：每一步都留一张零件图与一组指标。

背景：第一版端点选择用的是"任选组内吸盘"的 **min 松弛**矩阵，它会把埋在簇内部的
零件判成"贴着邻居"，于是图上选出来的"边缘零件"看着不像边缘。本脚本把三处修正逐项
打开，每一步都重跑同一实例、同一预算、同一种子，并保存一张
:func:`msgrp.viz.plot_cluster_seams` 的图，便于肉眼对照：

======================  ==========================================================
S0 legacy               改造前的行为：松弛矩阵 + 窗口内 6 个动作
S1 realized matrix      +用当前最优解的**真实 (part, cup) 位姿**重建矩阵
S2 exhaustive           +端点候选穷举（不再被代理筛掉）
S3 joint pairs          +接缝级联合枚举（一次换掉两侧端点）
======================  ==========================================================

指标里最关键的是 **实际 / 可实现最优**：固定当前吸盘分配，只允许换端点零件时，
该接缝能做到多小。它把"选得准不准"从目标函数的变化里分离出来（总目标里还有块内代价
的涨落，会掩盖端点质量）。

运行::

    python scripts/study_seam_steps.py
    python scripts/study_seam_steps.py --evals 200 --seed 0 --out-dir results/seam_steps
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from msgrp.core.cost_models import COST_MODELS  # noqa: E402
from msgrp.data import load_instance  # noqa: E402
from msgrp.decomposition.clustering import CLUSTERERS  # noqa: E402
from msgrp.evaluation import Evaluator, verify_solution  # noqa: E402
from msgrp.search import SEARCHERS, Budget  # noqa: E402

#: 四个递进步骤。每个字典都是 ``boundary_stitched`` 的完整参数集。
STEPS = [
    {
        "key": "S0_legacy",
        "params": {
            "u": 4,
            "max_sweeps": 3,
            "legacy_window": True,
            "realized_refresh": False,
            "exhaustive_endpoints": False,
            "joint_pairs": 0,
            "endpoint_criterion": "min_affinity",
            "endpoint_policy": "free",
        },
        "note": "改造前：松弛矩阵 + 窗口内少量动作",
    },
    {
        "key": "S1_realized",
        "params": {
            "u": 4,
            "max_sweeps": 3,
            "legacy_window": True,
            "realized_refresh": True,
            "exhaustive_endpoints": False,
            "joint_pairs": 0,
            "endpoint_criterion": "min_affinity",
            "endpoint_policy": "free",
        },
        "note": "+ 用实现位姿重建矩阵（消掉 min 松弛）",
    },
    {
        "key": "S2_exhaustive",
        "params": {
            "u": 4,
            "max_sweeps": 3,
            "legacy_window": False,
            "realized_refresh": True,
            "exhaustive_endpoints": True,
            "joint_pairs": 0,
            "endpoint_criterion": "min_affinity",
            "endpoint_policy": "free",
        },
        "note": "+ 端点候选穷举",
    },
    {
        "key": "S3_joint",
        "params": {
            "u": 4,
            "max_sweeps": 3,
            "legacy_window": False,
            "realized_refresh": True,
            "exhaustive_endpoints": True,
            "joint_pairs": 3,
            "exact_internal": 0,
            "endpoint_criterion": "min_affinity",
            "endpoint_policy": "free",
        },
        "note": "+ 接缝级联合枚举",
    },
    {
        "key": "S4_internal",
        "params": {
            "u": 4,
            "max_sweeps": 3,
            "legacy_window": False,
            "realized_refresh": True,
            "exhaustive_endpoints": True,
            "joint_pairs": 3,
            "exact_internal": 6,
            "endpoint_criterion": "min_affinity",
            "endpoint_policy": "free",
        },
        "note": "+ 精确块内改进（块内占目标 95%）",
    },
    {
        "key": "S5_centroid",
        "params": {
            "u": 4,
            "max_sweeps": 3,
            "legacy_window": False,
            "realized_refresh": True,
            "exhaustive_endpoints": True,
            "joint_pairs": 3,
            "exact_internal": 6,
            "endpoint_criterion": "centroid",
            "endpoint_policy": "free",
        },
        "note": "改判据：到邻近簇**簇心**的距离（其余不变）",
    },
]


def analyse(instance, evaluator, solution, u2: int) -> dict:
    """接缝质量与端点质量（都固定当前吸盘分配，以便归因到"选谁"）。"""
    tables = evaluator.tables
    cup_of = {
        int(part_id): int(cup_id)
        for round_solution in solution.rounds
        for part_id, cup_id in zip(round_solution.part_ids, round_solution.cup_ids)
    }

    def step(part_a: int, part_b: int) -> float:
        pa = tables.positions[instance.part_index(part_a), cup_of[part_a]]
        pb = tables.positions[instance.part_index(part_b), cup_of[part_b]]
        return float(np.linalg.norm(pa - pb))

    seams = []
    for index in range(len(solution.rounds) - 1):
        left, right = solution.rounds[index], solution.rounds[index + 1]
        if not left.part_ids or not right.part_ids:
            continue
        realized = float(right.connection)
        achievable = min(step(a, b) for a in left.part_ids for b in right.part_ids)
        seams.append(
            {
                "seam": f"{index}->{index + 1}",
                "realized": realized,
                "achievable": achievable,
                "ratio": realized / max(achievable, 1e-9),
                "tail_part": int(left.part_ids[-1]),
                "head_part": int(right.part_ids[0]),
            }
        )

    endpoints = []
    for round_solution in solution.rounds:
        parts = list(round_solution.part_ids)
        if len(parts) < 2:
            continue
        width = min(max(u2, 1), len(parts) // 2)
        for side, part_id in (
            ("head", parts[0]),
            ("tail", parts[-1]),
        ):
            if side == "head" and round_solution.index == 0:
                continue  # 首段没有前驱，不算接缝端点
            if side == "tail" and round_solution.index == len(solution.rounds) - 1:
                continue
            distances = [step(part_id, other) for other in parts if other != part_id]
            endpoints.append(
                {
                    "round": round_solution.index,
                    "side": side,
                    "part": int(part_id),
                    "nearest_same": min(distances),
                    "mean_same": statistics.fmean(distances),
                    "embeddedness": min(distances) / max(statistics.fmean(distances), 1e-9),
                }
            )
        _ = width

    return {
        "seams": seams,
        "endpoints": endpoints,
        "realized_total": sum(item["realized"] for item in seams),
        "achievable_total": sum(item["achievable"] for item in seams),
        "endpoint_ids": sorted(item["part"] for item in endpoints),
        "embeddedness_median": (
            statistics.median(item["embeddedness"] for item in endpoints) if endpoints else 0.0
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="接缝精化逐步改进对照")
    parser.add_argument("--instance", default="data/one_pass_60.json")
    parser.add_argument("--regime", default="no_home")
    parser.add_argument("--cost-model", default="euclidean")
    parser.add_argument("--clusterer", default="cluster_blocks")
    parser.add_argument(
        "--clusterer-seed",
        type=int,
        default=0,
        help="聚类器种子；接缝消融的方差主要来自这里（boundary_stitched 本身是确定性的）",
    )
    parser.add_argument("--evals", type=int, default=120)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--u", type=int, default=4)
    parser.add_argument("--out-dir", default="results/seam_steps")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    instance = load_instance(args.instance)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    u2 = args.u // 2

    try:
        import matplotlib

        matplotlib.use("Agg")
        from msgrp.viz import plot_cluster_seams, save_figure
    except ImportError:  # pragma: no cover
        plot_cluster_seams = save_figure = None
        print("（未安装 matplotlib：只输出指标，不存图）")

    print(f"实例 {instance.name}: {instance.n_parts} 零件 / {instance.n_cups} 吸盘 / "
          f"{instance.n_groups} 组, 口径 {args.regime}, 预算 {args.evals}, seed {args.seed}")
    print()

    rows = []
    reference_ids: list[int] | None = None
    for step in STEPS:
        params = dict(step["params"])
        params["u"] = args.u
        evaluator = Evaluator(
            instance,
            COST_MODELS.build(args.cost_model),
            regime=args.regime,
            clusterer=CLUSTERERS.build(
                args.clusterer
                if args.clusterer == "sequential"
                else {
                    "name": args.clusterer,
                    "params": {"seed": args.clusterer_seed},
                }
            ),
        )
        algorithm = SEARCHERS.build("boundary_stitched", **params)
        started = time.perf_counter()
        result = algorithm.solve(evaluator, Budget(max_evaluations=args.evals, seed=args.seed))
        elapsed = time.perf_counter() - started
        if not result.feasible:
            print(f"  {step['key']:<14} 不可行，跳过")
            continue
        report = verify_solution(
            instance, evaluator.cost_model, result.solution, tables=evaluator.tables
        )
        detail = analyse(instance, evaluator, result.solution, u2)
        if reference_ids is None:
            reference_ids = detail["endpoint_ids"]
            changed = 0
        else:
            changed = len(set(reference_ids) ^ set(detail["endpoint_ids"]))
        figure_path = None
        if plot_cluster_seams is not None and not args.no_plot:
            axes = plot_cluster_seams(instance, result.solution, u2=u2)
            figure_path = str(
                save_figure(axes[0].figure, out_dir / f"{step['key']}_parts.png")
            )
        rows.append(
            {
                "step": step["key"],
                "note": step["note"],
                "params": params,
                "total": result.best_cost,
                "internal": result.solution.cost_breakdown["internal"],
                "connection": result.solution.cost_breakdown["connection"],
                "evaluations": result.evaluations,
                "seconds": elapsed,
                "verified": report.ok,
                "endpoints_changed_vs_S0": changed,
                "realized_seam": detail["realized_total"],
                "achievable_seam": detail["achievable_total"],
                "seam_ratio": detail["realized_total"]
                / max(detail["achievable_total"], 1e-9),
                "embeddedness_median": detail["embeddedness_median"],
                "per_seam": detail["seams"],
                "endpoints": detail["endpoints"],
                "figure": figure_path,
            }
        )
        print(
            "  {:<14} Z={:9.1f}  internal={:8.1f}  seam={:7.1f}  "
            "实际/可实现={:5.2f}x  端点变动={:2d}  evals={:3d}  {:5.1f}s  verify={}".format(
                step["key"],
                result.best_cost,
                rows[-1]["internal"],
                rows[-1]["connection"],
                rows[-1]["seam_ratio"],
                changed,
                result.evaluations,
                elapsed,
                "OK" if report.ok else "FAIL",
            )
        )

    if not rows:
        return 1

    print()
    print("=" * 108)
    print(f"{'步骤':<14}{'说明':<34}{'Z':>10}{'块内':>10}{'接缝':>9}{'接缝/Z':>9}{'实际/可实现':>12}")
    print("-" * 108)
    for row in rows:
        share = 100.0 * row["connection"] / max(row["total"], 1e-9)
        print(
            f"{row['step']:<14}{row['note']:<34}{row['total']:>10.1f}{row['internal']:>10.1f}"
            f"{row['connection']:>9.1f}{share:>8.1f}%{row['seam_ratio']:>10.2f}x"
        )
    print("-" * 108)
    base = rows[0]
    for row in rows[1:]:
        gain = 100.0 * (base["total"] - row["total"]) / base["total"]
        seam_gain = 100.0 * (base["connection"] - row["connection"]) / max(base["connection"], 1e-9)
        print(f"  {row['step']:<14} 相对 {base['step']}: 总成本 {gain:5.1f}%  "
              f"接缝 {seam_gain:5.1f}%  端点变动 {row['endpoints_changed_vs_S0']}")

    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "instance": instance.name,
                "regime": args.regime,
                "evals": args.evals,
                "seed": args.seed,
                "u": args.u,
                "steps": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print()
    print(f"逐步骤图与指标已写出: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
