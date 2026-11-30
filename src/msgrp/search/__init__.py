"""搜索层：预算、统一记账与元启发式算法。

本层提供三样东西：

**统一记账。** 所有算法都只通过 :class:`~msgrp.search.base.Objective` 访问精确
评估器；评估计数、候选缓存、预算与当前最优解都由该包装器持有。因此"哪个算法绝对
更好"这件事受同一套账约束，跨算法可比。

**预算与闸门。** :class:`~msgrp.search.base.Budget` 支持评估次数、墙钟时间与
候选调用次数三种上限；后者用于防止"邻域被穷尽 ⇒ 候选全部命中缓存 ⇒ 唯一评估
计数停滞 ⇒ 空转"。

**算法名册。** 目前有 16 个搜索算法，全部按论文/来源命名，可用
``msgrp registries`` 查看：

* 基线：``random_restart``、``nearest_neighbour``、``insertion_local_search``
  （见 :mod:`msgrp.search.local_search`）；
* 标准元启发式：``abc``（人工蜂群）、``ga``（遗传算法）
  （见 :mod:`msgrp.search.metaheuristics`）、``sa``（模拟退火，
  见 :mod:`msgrp.search.sa`）；
* 文献迁移算法：``dutta``（KMCMSS 约束聚类+路由）、``hga``（µ+λ 混合遗传）
  （见 :mod:`msgrp.search.metaheuristics`）、``vrdabc``（可变表示离散人工蜂群，
  见 :mod:`msgrp.search.vrdabc`）、``aco``（蚁群）、``tong``（混合 ACO+ABC，
  见 :mod:`msgrp.search.aco`）；
* 结构无关基线：``aco_flat``（不分簇的纯排列蚁群，候选直接进精确代价，
  见 :mod:`msgrp.search.aco_flat`）；
* 结构先验算法：``boundary_stitched``（块内构造 + 块序枚举 + 首尾窗口邻域搜索，
  见 :mod:`msgrp.search.boundary_search`）；
* 块序种群算法：``block_islands``（块序并行成岛 + 层内个体变异 + 块方向解析 +
  自适应规模，见 :mod:`msgrp.search.block_islands`）。

* 全序实验变体：``block_islands_v2``（完整块序空间 + UCB / 逐步减半规模策略 +
  岛内 OX 交叉，见 :mod:`msgrp.search.block_islands_v2`）。

排列算子（邻域、交叉、选择）统一放在 :mod:`msgrp.search.operators`。
"""

from __future__ import annotations

from .aco import AntColonySearch, TongHybridSearch
from .aco_flat import FlatAntColonySearch
from .aedga import AedgaSearch
from .base import (
    ATTEMPT_FACTOR,
    MIN_ATTEMPTS,
    SEARCHERS,
    Budget,
    BudgetExhausted,
    Objective,
    SearchAlgorithm,
    SearchResult,
)
from .block_islands import (
    ACCEPTANCE_RULES,
    BLOCK_MUTATORS,
    ORIENTATION_SOLVERS,
    SIZING_POLICIES,
    BlockIslandSearch,
)
from .block_islands_v2 import FullOrderIslandSearch, SuccessiveHalvingSizing, UcbSizing
from .boundary_search import BoundaryStitchedSearch
from .local_search import (
    InsertionLocalSearch,
    NearestNeighbourSearch,
    RandomRestartSearch,
)
from .metaheuristics import AbcSearch, DuttaSearch, GaSearch, HgaSearch
from .sa import SimulatedAnnealingSearch
from .vrdabc import VRDABCSearch

__all__ = [
    # 基础设施
    "SEARCHERS",
    "Budget",
    "BudgetExhausted",
    "Objective",
    "SearchAlgorithm",
    "SearchResult",
    "MIN_ATTEMPTS",
    "ATTEMPT_FACTOR",
    # 基线
    "RandomRestartSearch",
    "NearestNeighbourSearch",
    "InsertionLocalSearch",
    # 标准元启发式
    "AbcSearch",
    "GaSearch",
    "SimulatedAnnealingSearch",
    # 文献迁移算法
    "DuttaSearch",
    "HgaSearch",
    "AedgaSearch",
    "VRDABCSearch",
    "AntColonySearch",
    "TongHybridSearch",
    "FlatAntColonySearch",
    # 结构先验
    "BoundaryStitchedSearch",
    # 块序种群
    "BlockIslandSearch",
    "FullOrderIslandSearch",
    "UcbSizing",
    "SuccessiveHalvingSizing",
    "BLOCK_MUTATORS",
    "ORIENTATION_SOLVERS",
    "ACCEPTANCE_RULES",
    "SIZING_POLICIES",
]
