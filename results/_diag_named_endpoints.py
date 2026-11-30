"""定向诊断：frozen 解里"看起来不靠边"的那两个端点（cluster 3 的 T、cluster 2 的 H）。

对每个被点名的端点回答四个问题：
1) 它在**零件空间**（图上看到的）里排第几？
2) 它在**TCP 空间**（判据用的）里排第几？
3) 用**最终吸盘**重算判据后，它还该不该被选中？（判定"位姿漂移"）
4) 它离邻居簇的最近零件多远？与最优比差多少？
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from msgrp.core.cost_models import EuclideanCost
from msgrp.data import load_instance
from msgrp.decomposition.boundary import build_block_structure, select_endpoints
from msgrp.decomposition.clustering import ClusterBlockClusterer
from msgrp.evaluation import Evaluator
from msgrp.search import SEARCHERS, Budget

INSTANCE = "data/one_pass_60.json"
U = 4
U2 = U // 2

inst = load_instance(INSTANCE)
ev = Evaluator(inst, EuclideanCost(), regime="no_home", clusterer=ClusterBlockClusterer(seed=0))
res = SEARCHERS.build(
    "boundary_stitched", u=U, max_sweeps=6, endpoint_criterion="centroid",
    endpoint_policy="frozen",
).solve(ev, Budget(max_evaluations=300, seed=0))
sol = res.solution

blocks = tuple(tuple(s) for s in ev.clusterer.partition(inst).segments)
cup_of = {int(p): int(c) for r in sol.rounds for p, c in zip(r.part_ids, r.cup_ids)}
S_final = build_block_structure(inst, ev.cost_model, blocks, tables=ev.tables, part_cups=cup_of)
S_relax = build_block_structure(inst, ev.cost_model, blocks, tables=ev.tables)

block_order = [S_final.labels[int(r.part_ids[0])] for r in sol.rounds]
print(f"Z = {sol.total_cost:.1f}   block_order(块下标) = {block_order}")
print(f"图上 'cluster k' 对应 block_order[k]")
print()

# 判据在**最终吸盘**下会怎么选
criterion_now = select_endpoints(S_final, block_order, U2, gamma=0.1, criterion="centroid")
# 判据在**松弛矩阵**（无实现位姿，即初始状态）下会怎么选
criterion_relax = select_endpoints(S_relax, block_order, U2, gamma=0.1, criterion="centroid")

part_xy = inst.part_positions[:, :2]
tcp_xy = S_final.tcp_positions[:, :2]

print(f"{'cluster':<8}{'方向':<5}{'零件':>5}{'  ':>2}{'零件空间名次':>12}{'TCP名次':>9}"
      f"{'离邻居最近名次':>14}{'最终判据还选它吗':>16}{'初始判据选它吗':>14}")
report = []
for position, block in enumerate(block_order):
    r = sol.rounds[position]
    for side, neighbour, pid in (
        ("head", block_order[position - 1] if position > 0 else None,
         int(r.part_ids[0]) if U2 else None),
        ("tail", block_order[position + 1] if position + 1 < len(block_order) else None,
         int(r.part_ids[-1]) if U2 else None),
    ):
        if neighbour is None or pid is None:
            continue
        members = list(S_final.blocks[block])
        rows = np.asarray([S_final.row_of(p) for p in members])
        rows_n = np.asarray([S_final.row_of(p) for p in S_final.blocks[neighbour]])
        cen_part = part_xy[rows_n].mean(axis=0)
        cen_tcp = tcp_xy[rows_n].mean(axis=0)
        d_part = np.linalg.norm(part_xy[rows] - cen_part, axis=1)
        d_tcp = np.linalg.norm(tcp_xy[rows] - cen_tcp, axis=1)
        d_near = S_final.pair_cost[np.ix_(rows, rows_n)].min(axis=1)
        i = members.index(pid)
        rank_part = int(np.argsort(d_part).tolist().index(i)) + 1
        rank_tcp = int(np.argsort(d_tcp).tolist().index(i)) + 1
        rank_near = int(np.argsort(d_near).tolist().index(i)) + 1
        want_head, want_tail = criterion_now[block]
        still = pid in (want_head if side == "head" else want_tail)
        relax_head, relax_tail = criterion_relax[block]
        was = pid in (relax_head if side == "head" else relax_tail)
        print(f"{position:<8}{side:<5}{pid:>5}{'':>2}{rank_part:>12}{rank_tcp:>9}"
              f"{rank_near:>14}{('是' if still else '否'):>16}{('是' if was else '否'):>14}")
        report.append(
            {
                "cluster": position, "block": block, "side": side, "part": pid,
                "neighbour": neighbour, "rank_part": rank_part, "rank_tcp": rank_tcp,
                "rank_near": rank_near, "chosen_by_final_criterion": still,
                "chosen_by_initial_criterion": was,
                "d_part": float(d_part[i]), "best_d_part": float(d_part.min()),
                "d_tcp": float(d_tcp[i]), "best_d_tcp": float(d_tcp.min()),
                "d_near": float(d_near[i]), "best_d_near": float(d_near.min()),
            }
        )

print()
print("=" * 96)
print("被点名的两个端点逐项细节")
for item in report:
    if (item["cluster"], item["side"]) not in ((3, "tail"), (2, "head")):
        continue
    print(f"\ncluster {item['cluster']} (block {item['block']}) {item['side']} 零件 {item['part']}，"
          f"邻居是 block {item['neighbour']}：")
    print(f"  零件空间: 到邻居簇心 {item['d_part']:.1f}（该块最小 {item['best_d_part']:.1f}），名次 {item['rank_part']}")
    print(f"  TCP 空间: 到邻居簇心 {item['d_tcp']:.1f}（该块最小 {item['best_d_tcp']:.1f}），名次 {item['rank_tcp']}")
    print(f"  离邻居最近零件: {item['d_near']:.1f}（该块最小 {item['best_d_near']:.1f}），名次 {item['rank_near']}")
    print(f"  用**最终吸盘**重算判据后仍被选中: {item['chosen_by_final_criterion']}")
    print(f"  用**初始松弛矩阵**重算判据时被选中: {item['chosen_by_initial_criterion']}")

stale = [x for x in report if not x["chosen_by_final_criterion"]]
print()
print(f"16 个端点里，用最终吸盘重算判据后**不再**被选中的: {len(stale)} 个 -> "
      f"{[(x['cluster'], x['side'], x['part']) for x in stale]}")
