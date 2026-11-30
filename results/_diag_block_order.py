"""块序（π）到底怎么定的、以及"固定首块"这个限制损失多少。

`_order_candidates` 只枚举"首块固定为 0"的排列：
    for tail in permutations(range(1, K)): order = [0, *tail]
即 (K-1)! 个，再按"整体反向不变"折半 → (K-1)!/2。
但本问题的解是一条**开放路径**（no_home 下两端自由），旋转顺序并不保持成本，
所以"固定首块"其实是把 1/K 的可行顺序排除掉了。

下面在同一张初始矩阵上，把两种候选集的**精确目标函数值**都算一遍做对比。
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from msgrp.core.cost_models import EuclideanCost
from msgrp.data import load_instance
from msgrp.decomposition.boundary import (
    build_block_structure,
    decode,
    select_endpoints,
)
from msgrp.decomposition.clustering import ClusterBlockClusterer
from msgrp.evaluation import Evaluator

INSTANCE = "data/one_pass_60.json"
U2 = 2

inst = load_instance(INSTANCE)
ev = Evaluator(inst, EuclideanCost(), regime="no_home", clusterer=ClusterBlockClusterer(seed=0))
blocks = tuple(tuple(s) for s in ev.clusterer.partition(inst).segments)
S = build_block_structure(inst, ev.cost_model, blocks, tables=ev.tables)
K = S.n_blocks
print(f"K = {K} 个片段，规模 {S.sizes}")

# 算法里用的初始块内顺序：最近邻 + or-opt(1)
sys.path.insert(0, "src")
from msgrp.search.boundary_search import _nn_order, _or_opt  # noqa: E402

inner = {b: _or_opt(S, _nn_order(S, b), 2) for b in range(K)}


def cost_of(order) -> float:
    endpoints = select_endpoints(S, order, U2, gamma=0.1, criterion="centroid")
    return float(ev.evaluate(decode(S, order, inner, endpoints)).total_cost)


# 候选集 1：算法当前用的（首块固定 0，反向折半）
restricted = []
for tail in itertools.permutations(range(1, K)):
    order = [0, *tail]
    if K >= 3 and order[1] > order[-1]:
        continue
    restricted.append(list(order))

# 候选集 2：全部顺序，仅按反向折半（正确的对称性破除）
full = []
for perm in itertools.permutations(range(K)):
    if K >= 3 and perm[0] > perm[-1]:
        continue
    full.append(list(perm))

# 候选集 3：恒等序（不优化）
identity = list(range(K))

results = {}
for name, orders in (
    ("恒等序（不优化）", [identity]),
    ("当前候选集（首块固定 0）", restricted),
    ("全排列（仅反向折半）", full),
):
    scored = [(cost_of(o), o) for o in orders]
    best = min(scored)
    results[name] = (best[0], best[1], len(orders))
    print(f"{name:<26} 候选数 {len(orders):>3}   最优 Z = {best[0]:>9.1f}   顺序 = {best[1]}")

print()
r = results["当前候选集（首块固定 0）"][0]
f = results["全排列（仅反向折半）"][0]
i = results["恒等序（不优化）"][0]
print(f"固定首块 相对 全排列：Z 高 {r - f:.1f}（{100 * (r - f) / f:+.2f}%）")
print(f"固定首块 相对 恒等序：Z 低 {i - r:.1f}（{100 * (i - r) / i:+.2f}%）")
print(f"全排列   相对 恒等序：Z 低 {i - f:.1f}（{100 * (i - f) / i:+.2f}%）")

best_full = results["全排列（仅反向折半）"][1]
print()
print("全排列找到的最优顺序:", best_full)
print("它是否在当前候选集里:", best_full in restricted)
