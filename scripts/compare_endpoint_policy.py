"""对照：端点"算成本之前定死"（frozen）vs "允许成本搜索改写"（free）。

这是本方法的**核心语义选择**，不是调参：

* ``frozen``（默认）——端点由几何判据（到邻居片段簇心的距离）选出后**锁死**；
  成本搜索只能重排片段内部。于是端点零件是 ``(块序, 几何, 吸盘位姿)`` 的纯函数，
  与成本搜索无关，图上看到的星形必然就是"离那个簇簇心最近的 u/2 个"。
* ``free``——端点可以被成本搜索改写。因为块内代价占总目标 94% 以上，实测大部分
  端点会被改掉，几何判据只剩"初始种子"的作用。

脚本同时报告三件事：最终成本、接缝质量、以及**端点保真度**（最终落位的端点在
三种几何度量下的名次）。最后一项是判断"图上看起来对不对"的直接依据。

运行::

    python scripts/compare_endpoint_policy.py
    python scripts/compare_endpoint_policy.py --evals 300 --seed 0 --u 4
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
from msgrp.decomposition.boundary import build_block_structure  # noqa: E402
from msgrp.decomposition.clustering import CLUSTERERS  # noqa: E402
from msgrp.evaluation import Evaluator, verify_solution  # noqa: E402
from msgrp.search import SEARCHERS, Budget  # noqa: E402


def analyse(instance, evaluator, solution, u2: int) -> dict:
    """成本分解 + 接缝质量 + 端点保真度。"""
    tables = evaluator.tables
    cup_of = {
        int(p): int(c)
        for r in solution.rounds
        for p, c in zip(r.part_ids, r.cup_ids)
    }
    blocks = tuple(tuple(s) for s in evaluator.clusterer.partition(instance).segments)
    structure = build_block_structure(
        instance, evaluator.cost_model, blocks, tables=tables, part_cups=cup_of
    )
    block_order = [structure.labels[int(r.part_ids[0])] for r in solution.rounds]

    def step(a: int, b: int) -> float:
        pa = tables.positions[instance.part_index(a), cup_of[a]]
        pb = tables.positions[instance.part_index(b), cup_of[b]]
        return float(np.linalg.norm(pa - pb))

    # ---- 接缝 ----
    seams = []
    for index in range(len(solution.rounds) - 1):
        left, right = solution.rounds[index], solution.rounds[index + 1]
        realized = float(right.connection)
        achievable = min(step(a, b) for a in left.part_ids for b in right.part_ids)
        seams.append({"realized": realized, "achievable": achievable})
    realized_total = sum(s["realized"] for s in seams)
    achievable_total = sum(s["achievable"] for s in seams)

    # ---- 端点保真度：最终落位的端点在该块里排第几 ----
    part_xy = instance.part_positions[:, :2]
    tcp_xy = structure.tcp_positions[:, :2]
    ranks = {"part": [], "tcp": [], "near": []}
    endpoints = []
    n_rounds = len(solution.rounds)
    for position, block in enumerate(block_order):
        for side, neighbour, pid in (
            ("head", block_order[position - 1] if position > 0 else None,
             int(solution.rounds[position].part_ids[0]) if u2 else None),
            ("tail", block_order[position + 1] if position + 1 < n_rounds else None,
             int(solution.rounds[position].part_ids[-1]) if u2 else None),
        ):
            if neighbour is None or pid is None:
                continue
            members = list(structure.blocks[block])
            if pid not in members:
                continue
            rows = np.asarray([structure.row_of(p) for p in members])
            rows_n = np.asarray([structure.row_of(p) for p in structure.blocks[neighbour]])
            cen_part = part_xy[rows_n].mean(axis=0)
            cen_tcp = tcp_xy[rows_n].mean(axis=0)
            d_part = np.linalg.norm(part_xy[rows] - cen_part, axis=1)
            d_tcp = np.linalg.norm(tcp_xy[rows] - cen_tcp, axis=1)
            d_near = structure.pair_cost[np.ix_(rows, rows_n)].min(axis=1)
            i = members.index(pid)
            for key, values in (("part", d_part), ("tcp", d_tcp), ("near", d_near)):
                ranks[key].append(int(np.argsort(values).tolist().index(i)) + 1)
            endpoints.append({"block": block, "side": side, "part": pid})

    def share_first(key: str) -> float:
        values = ranks[key]
        return 100.0 * sum(1 for r in values if r == 1) / len(values) if values else 0.0

    return {
        "realized_seam": realized_total,
        "achievable_seam": achievable_total,
        "seam_ratio": realized_total / max(achievable_total, 1e-9),
        "rank1_part_space": share_first("part"),
        "rank1_tcp_space": share_first("tcp"),
        "rank1_nearest_part": share_first("near"),
        "mean_rank_part_space": float(np.mean(ranks["part"])) if ranks["part"] else 0.0,
        "mean_rank_tcp_space": float(np.mean(ranks["tcp"])) if ranks["tcp"] else 0.0,
        "endpoints": endpoints,
        "seams": seams,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="端点冻结 vs 自由 的对照")
    parser.add_argument("--instance", default="data/one_pass_60.json")
    parser.add_argument("--regime", default="no_home")
    parser.add_argument("--cost-model", default="euclidean")
    parser.add_argument("--clusterer", default="cluster_blocks")
    parser.add_argument("--evals", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--u", type=int, default=4)
    parser.add_argument("--sweeps", type=int, default=6,
                        help="接缝精化轮数（frozen 每轮只动内部，收敛更慢，默认给 6）")
    parser.add_argument("--out-dir", default="results/endpoint_policy")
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

    print(f"实例 {instance.name}: {instance.n_parts} 零件 / {instance.group_sizes()} 吸盘组, "
          f"口径 {args.regime}, 预算 {args.evals}, seed {args.seed}, u = {args.u}")
    print()

    rows = []
    for policy, space in (("frozen", "tcp"), ("frozen", "part"), ("free", "tcp")):
        evaluator = Evaluator(
            instance,
            COST_MODELS.build(args.cost_model),
            regime=args.regime,
            clusterer=CLUSTERERS.build(args.clusterer),
        )
        algorithm = SEARCHERS.build(
            "boundary_stitched",
            u=args.u,
            max_sweeps=args.sweeps,
            endpoint_criterion="centroid",
            endpoint_policy=policy,
            centroid_space=space,
        )
        label = f"{policy}/{space}"
        started = time.perf_counter()
        result = algorithm.solve(evaluator, Budget(max_evaluations=args.evals, seed=args.seed))
        elapsed = time.perf_counter() - started
        if not result.feasible:
            print(f"  {label} 不可行")
            continue
        report = verify_solution(
            instance, evaluator.cost_model, result.solution, tables=evaluator.tables
        )
        detail = analyse(instance, evaluator, result.solution, u2)
        figure_path = None
        if plot_cluster_seams is not None and not args.no_plot:
            axes = plot_cluster_seams(instance, result.solution, u2=u2)
            figure_path = str(
                save_figure(
                    axes[0].figure, out_dir / f"{policy}_{space}_parts.png"
                )
            )
        rows.append(
            {
                "policy": policy,
                "centroid_space": space,
                "label": label,
                "total": result.best_cost,
                "internal": result.solution.cost_breakdown["internal"],
                "connection": result.solution.cost_breakdown["connection"],
                "evaluations": result.evaluations,
                "seconds": elapsed,
                "verified": report.ok,
                "figure": figure_path,
                **{k: v for k, v in detail.items() if k not in ("endpoints", "seams")},
                "endpoints": detail["endpoints"],
                "seams": detail["seams"],
            }
        )
        print(
            "  {:<12} Z={:8.1f}  internal={:7.1f}  seam={:7.1f}  实际/可实现={:4.2f}x  "
            "端点rank1(零件空间/TCP/最近)={:3.0f}%/{:3.0f}%/{:3.0f}%  evals={:3d}  {:4.1f}s".format(
                label,
                rows[-1]["total"],
                rows[-1]["internal"],
                rows[-1]["connection"],
                rows[-1]["seam_ratio"],
                rows[-1]["rank1_part_space"],
                rows[-1]["rank1_tcp_space"],
                rows[-1]["rank1_nearest_part"],
                result.evaluations,
                elapsed,
            )
        )

    if not rows:
        return 1

    print()
    print("=" * 112)
    print(f"{'策略':<14}{'Z':>10}{'块内':>10}{'接缝':>9}{'接缝/Z':>9}{'实际/可实现':>13}"
          f"{'端点rank1(TCP)':>16}{'平均名次':>10}{'eval':>6}")
    print("-" * 112)
    for row in rows:
        share = 100.0 * row["connection"] / max(row["total"], 1e-9)
        print(
            f"{row['label']:<14}{row['total']:>10.1f}{row['internal']:>10.1f}"
            f"{row['connection']:>9.1f}{share:>8.1f}%{row['seam_ratio']:>12.2f}x"
            f"{row['rank1_tcp_space']:>15.0f}%{row['mean_rank_tcp_space']:>10.2f}"
            f"{row['evaluations']:>6d}"
        )
    print("-" * 112)
    base = rows[0]
    for row in rows[1:]:
        delta = 100.0 * (row["total"] - base["total"]) / base["total"]
        seam_delta = 100.0 * (row["connection"] - base["connection"]) / max(
            base["connection"], 1e-9
        )
        print(
            f"{row['label']:<14} 相对 {base['label']}: 总成本 {delta:+.1f}%   "
            f"接缝 {seam_delta:+.1f}%"
        )

    summary = {
        "instance": instance.name,
        "regime": args.regime,
        "evals": args.evals,
        "seed": args.seed,
        "u": args.u,
        "rows": rows,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print()
    print(f"图与指标已写出: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
