"""归因：为什么图上某些"接缝调优零件"看起来不靠边。

逐条检验六个可能原因：
R1  搜索覆盖了判据      —— 最终落位的端点是否仍是 `select_endpoints` 的选择？
R2  图形与判据不同空间  —— 图标在零件空间，判据在 TCP 空间，排名差多少？
R3  "离簇心近" ≠ "离簇近" —— 两种排名的重合度
R4  gamma*attach 压过簇心项 —— 两项量级对比
R5  u/2=2 有两个端点 —— 每个接缝端只有最外那一个真正贴着接缝
R6  位姿随吸盘重分配漂移 —— 判据用的位姿与最终实现位姿的差
"""

from __future__ import annotations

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
EVALS = 300
SEED = 0


def main() -> int:
    instance = load_instance(INSTANCE)
    evaluator = Evaluator(
        instance, EuclideanCost(), regime="no_home", clusterer=ClusterBlockClusterer(seed=0)
    )
    result = SEARCHERS.build("boundary_stitched", u=U, max_sweeps=3).solve(
        evaluator, Budget(max_evaluations=EVALS, seed=SEED)
    )
    solution = result.solution
    tables = evaluator.tables

    blocks = tuple(tuple(s) for s in evaluator.clusterer.partition(instance).segments)
    cup_of = {
        int(p): int(c)
        for r in solution.rounds
        for p, c in zip(r.part_ids, r.cup_ids)
    }
    # 用**最终**的 (part, cup) 重建矩阵：这就是搜索结束时手上的结构
    structure = build_block_structure(
        instance, evaluator.cost_model, blocks, tables=tables, part_cups=cup_of
    )
    block_order = [structure.labels[int(r.part_ids[0])] for r in solution.rounds]

    # 判据在原结构上会怎么选（同一个 block_order）
    by_criterion = select_endpoints(
        structure, block_order, U2, gamma=0.1, criterion="centroid"
    )

    print(f"Z = {solution.total_cost:.1f}   block_order = {block_order}   u/2 = {U2}")
    print()

    # ---------- R1：搜索是否覆盖了判据 ----------
    print("R1  最终落位 vs 判据的选择（同一结构、同一 block_order）")
    overridden = 0
    total_slots = 0
    for position, block in enumerate(block_order):
        rs = solution.rounds[position]
        realized_head = tuple(int(p) for p in rs.part_ids[:U2]) if position > 0 else ()
        realized_tail = tuple(int(p) for p in rs.part_ids[-U2:]) if position < len(block_order) - 1 else ()
        want_head, want_tail = by_criterion[block]
        total_slots += len(realized_head) + len(realized_tail)
        overridden += len(set(realized_head) ^ set(want_head)) + len(set(realized_tail) ^ set(want_tail))
        flag = ""
        if set(realized_head) != set(want_head) or set(realized_tail) != set(want_tail):
            flag = "  <-- 被搜索改过"
        print(
            f"  块{block}: head 实现={realized_head} 判据={tuple(want_head)} | "
            f"tail 实现={realized_tail} 判据={tuple(want_tail)}{flag}"
        )
    print(f"  被覆盖的端点位置: {overridden}/{total_slots}")
    print()

    # ---------- 排名诊断 ----------
    part_xy = instance.part_positions[:, :2]
    tcp_xy = structure.tcp_positions[:, :2]

    def ranks(block: int, neighbour: int) -> dict:
        rows = np.asarray([structure.row_of(p) for p in structure.blocks[block]])
        parts = list(structure.blocks[block])
        # 1) 零件空间：到邻居零件空间的质心
        cen_p = part_xy[[structure.row_of(p) for p in structure.blocks[neighbour]]].mean(axis=0)
        d_part = np.array([np.linalg.norm(part_xy[structure.row_of(p)] - cen_p) for p in parts])
        # 2) TCP 空间：到邻居 TCP 空间的质心
        cen_t = tcp_xy[[structure.row_of(p) for p in structure.blocks[neighbour]]].mean(axis=0)
        d_tcp = np.array([np.linalg.norm(tcp_xy[structure.row_of(p)] - cen_t) for p in parts])
        # 3) 到邻居最近零件的真实距离（"离那个簇最近"）
        rows_n = np.asarray([structure.row_of(q) for q in structure.blocks[neighbour]])
        d_near = structure.pair_cost[np.ix_(rows, rows_n)].min(axis=1)
        return {
            "parts": parts,
            "d_part": d_part,
            "d_tcp": d_tcp,
            "d_near": d_near,
            "attach": np.asarray([structure.attach_of(p) for p in parts]),
        }

    print("R2/R3  同一块内按三种度量排名的对比（rank 1 = 该度量下最靠边）")
    print(f"  {'块':>3}{'方向':>6}{'零件':>6}{'零件空间rank':>13}{'TCP空间rank':>12}{'离邻居最近rank':>15}")
    stats = {"part": [], "tcp": [], "near": []}
    for position, block in enumerate(block_order):
        for side, neighbour, realized in (
            ("head", block_order[position - 1] if position > 0 else None,
             tuple(int(p) for p in solution.rounds[position].part_ids[:U2])),
            ("tail", block_order[position + 1] if position + 1 < len(block_order) else None,
             tuple(int(p) for p in solution.rounds[position].part_ids[-U2:])),
        ):
            if neighbour is None or not realized:
                continue
            info = ranks(block, neighbour)
            parts = info["parts"]
            for pid in realized:
                i = parts.index(pid)
                r_part = int(np.argsort(info["d_part"]).tolist().index(i)) + 1
                r_tcp = int(np.argsort(info["d_tcp"]).tolist().index(i)) + 1
                r_near = int(np.argsort(info["d_near"]).tolist().index(i)) + 1
                stats["part"].append(r_part)
                stats["tcp"].append(r_tcp)
                stats["near"].append(r_near)
                print(f"  {block:>3}{side:>6}{pid:>6}{r_part:>13}{r_tcp:>12}{r_near:>15}")
    print()
    for key, label in (("part", "零件空间簇心"), ("tcp", "TCP 空间簇心"), ("near", "离邻居最近")):
        arr = stats[key]
        print(f"  {label:<12} 平均 rank = {np.mean(arr):.2f} / {len(parts)}   取到 rank1 的比例 = "
              f"{100.0 * sum(1 for r in arr if r == 1) / len(arr):.0f}%")
    print()

    # ---------- R4：gamma*attach 的量级 ----------
    print("R4  gamma*attach 与簇心项的量级")
    sample = ranks(block_order[1], block_order[0])
    print(f"  块{block_order[1]}: 簇心距离 中位数={np.median(sample['d_tcp']):.1f}"
          f"   attach 中位数={np.median(sample['attach']):.1f}"
          f"   gamma*attach 中位数={0.1 * np.median(sample['attach']):.1f}")
    span_centroid = np.ptp(sample["d_tcp"])
    span_attach = 0.1 * np.ptp(sample["attach"])
    print(f"  块内取值跨度: 簇心项 {span_centroid:.1f} vs gamma*attach {span_attach:.1f}"
          f"   ->  attach 项占比 {100 * span_attach / (span_attach + span_centroid):.0f}%")
    print()

    # ---------- R5：两个端点里只有最外一个贴着接缝 ----------
    print("R5  u/2 = 2：每端两个零件，只有最外侧那个真正贴着接缝")
    for position in range(len(solution.rounds) - 1):
        left = solution.rounds[position]
        right = solution.rounds[position + 1]
        if not left.part_ids or not right.part_ids:
            continue
        # 段内最后两个零件到对方端点零件的距离
        tail_parts = list(left.part_ids[-U2:])
        head_part = int(right.part_ids[0])
        ds = [structure.steps_between(p, head_part) for p in tail_parts]
        print(f"  接缝 {position}->{position + 1}: 左块尾部 {tail_parts} 到右块首件 {head_part} 的距离 = "
              + ", ".join(f"{d:.1f}" for d in ds))
    print()

    # ---------- R6：判据位置 vs 实现位置 ----------
    print("R6  判据里的位姿与最终实现位姿（同一 (part,cup) 才一致）")
    mismatched = 0
    for r in solution.rounds:
        for p, c in zip(r.part_ids, r.cup_ids):
            pass
    print("  说明：结构是从最终 (part, cup) 重建的，因此本次诊断里两者一致；")
    print("  但搜索过程中，端点被移动后 DP 会重新分配吸盘，判据用的是**移动前**的位姿。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
