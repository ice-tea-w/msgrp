# 架构

## 1. 分层

```
core        基础词汇：Pose、Part、Cup、CupGroup、Instance、Solution、
            CostModel、路径记账。不依赖任何其他层。
  ▲
data        实例（构件）生成 + JSON 持久化。
  ▲
decomposition   抽象接口与注册表背后的三个阶段。
  ▲
evaluation  把各阶段组合成一个方案、精确记账、可认证
            下界、暴力枚举参考实现、校验。
  ▲
search      预算、统一记账、面向访问顺序的元启发式。
  ▲
experiments  运行配置、随机种子循环、表格、结果文件。
  ▲
cli / scripts / viz    面向用户的入口点。
```

依赖只向上指向。`core` 层对求解器一无所知，这正是代价模型、成本口径与实例能够独立
于算法而变化的原因。

## 2. 一次评估的数据流

```
ordered_part_ids
   │
   ├─ Clusterer.partition()          → PartitionResult(segments, group_ids?)
   │
   ├─ Assigner.prepare()             → PoseTables (P, M, 3)，每个实例只构建一次
   │     └─ Assigner.assign()
   │           ├─ build_cost_matrix()          最优轮次代价的 K x K_g 矩阵
   │           │     └─ 每个 (segment, group) 上的局部 DP   ← 精确，遵守可行性
   │           └─ assign_segments_to_groups()  匈牙利算法 ← 精确
   │
   └─ Evaluator._build_round()       → RoundSolution(entry/internal/connection/exit)
                                        → Solution(total_cost, makespan)
```

搜索所能看到的一切就是 `Objective(evaluator).cost(sequence) -> float`，它持有评估
计数器、候选解缓存与当前最优解。因此算法无法报告通过其他代码路径得到的数值，不同
算法之间的预算也具有可比性。

## 3. 设计决策及其理由

**用注册表替代条件分支。** 每个可替换的族
（`COST_MODELS`、`CUP_LAYOUTS`、`PART_LAYOUTS`、`FORBIDDEN_RULES`、`CLUSTERERS`、
`ORDERERS`、`ASSIGNERS`、`LOCAL_SOLVERS`、`GROUP_SOLVERS`、`LOWER_BOUNDS`、
`SEARCHERS`，以及块序种群的 `BLOCK_MUTATORS`、`ORIENTATION_SOLVERS`、
`ACCEPTANCE_RULES`、`SIZING_POLICIES`）都是一个 `Registry`，并且每项实验都在 JSON 中
**按名字**引用策略。新增一个策略只需要一个装饰器，而不是去改 `if` 内部。

**默认精确求解阶段 3。** 本框架的目的在于研究阶段 1–2，而不让分配启发式污染
测量结果。贪心变体之所以存在，只是为了能够*度量*精确性的价值
（`LOCAL_SOLVERS`、`GROUP_SOLVERS`，配置
`configs/experiment_ablation.json`）。

**成本口径是一等对象。** 它改变了分解的最优性结构（参见
`docs/problem_definition.md` §4），因此它是 `Evaluator` 的显式参数，被记录在每一个
解文件中，并且两种口径都由测试覆盖。

**可行性是数据，而非代码。** 可达性、碰撞或禁抓区域以 `Instance.forbidden` 的
形式输入，并被 DP、匈牙利算法步骤、下界与校验器遵守。因此新增一个物理约束无需
触碰任何一个算法。

**向量化的核心实现，可读的参考实现。** `build_tcp_poses` 与 DP 为了速度做了
向量化；`tcp_pose`、`reference_local_dp` 与 `brute_force_segment_assignment`
虽慢但正确性一目了然。测试套件与 `scripts/verify_framework.py` 断言快速路径与
慢速路径的结果一致。

**校验是一等产物。** `verify_solution` 通过 `msgrp.core.paths`（与评估器不同的
代码路径）重新计算一个方案，并检查结构性不变量。实验运行器在写出结果之前会调用
它，失败会被报告出来，而不是被悄悄吞掉。

**预算与来源信息是结果的一部分。** 每一条记录都嵌入构件规格、随机种子、
评估／时间预算、可认证下界（并明确注明它以所报告的划分为条件）以及运行环境。
`RunConfig.to_dict()` 会与每个结果文件一同写出。

**跨变体比较会以精确方式重新计分。** 贪心的内层求解器报告的是其自身序列真实代价
的上界，因此使用不同分配器的两个变体实际上报告的是不同的函数。为此运行器会用
精确分配器（`reevaluate_exact`，默认开启）对每个返回的序列重新计分，并在原始的
`best`/`mean` 旁边报告 `exact_cost` / `best_exact` / `mean_exact`，此外还有
`reported_minus_exact`（对精确变体为 0，对贪心变体为正，可作为合理性信号）。

## 4. 文件落点

| 关注点 | 文件 |
|---|---|
| 位姿代数、TCP 耦合 | `core/geometry.py` |
| 实体、运动参数、成本口径 | `core/types.py` |
| 实例 + 可行性 + 有效性检查 | `core/instance.py` |
| 解容器、代价分解明细 | `core/solution.py` |
| 代价模型 | `core/cost_models.py` |
| 轨迹记账（“路径长度”） | `core/paths.py` |
| 构件（实例）生成 | `data/generators.py` |
| 持久化、旧格式读取 | `data/io.py` |
| 阶段接口 + 注册表 | `decomposition/interfaces.py` |
| 阶段 1 基线 | `decomposition/clustering.py` |
| 阶段 2 代理排序器 | `decomposition/ordering.py` |
| 阶段 3 精确求解器 | `decomposition/assignment.py` |
| **接缝结构**（零件对矩阵、端点指派、幂等解码器） | `decomposition/boundary.py` |
| 阶段组合 + 记账 | `evaluation/pipeline.py` |
| 可认证下界 | `evaluation/bounds.py` |
| 暴力枚举参考实现 | `evaluation/reference.py` |
| 独立校验 | `evaluation/verification.py` |
| 指标（gap、PoD、均衡比） | `evaluation/metrics.py` |
| 预算、统一记账与尝试次数闸门 | `search/base.py` |
| 排列算子（邻域 / 交叉 / 选择） | `search/operators.py` |
| 基线算法 | `search/local_search.py` |
| 标准元启发式（abc / ga / dutta / hga） | `search/metaheuristics.py` |
| 模拟退火（`sa`） | `search/sa.py` || VRDABC | `search/vrdabc.py` |
| 蚁群与混合 ACO+ABC（aco / tong） | `search/aco.py` |
| **不分簇的纯排列蚁群**（`aco_flat`，结构无关对照基线） | `search/aco_flat.py` |
| **接缝感知块级搜索**（`boundary_stitched`） | `search/boundary_search.py` |
| **块序种群 / 岛模型**（`block_islands`：变异算子、方向 DP、接受准则、规模策略四个注册表） | `search/block_islands.py` |
| **全序实验变体**（`block_islands_v2`：完整块序、UCB / 逐步减半、岛内 OX 交叉） | `search/block_islands_v2.py` |
| 实验 | `experiments/config.py`, `experiments/runner.py` |

## 5. 测试策略

| 层级 | 断言内容 | 位置 |
|---|---|---|
| 单元 | 位姿代数、代价公式、注册表语义、IO 往返、排列算子 | `tests/test_geometry_and_costs.py`, `tests/test_search_and_registry.py`, `tests/test_operators.py` |
| 参考实现 | DP == 字典 DP == 穷举枚举 | `tests/test_assignment.py` |
| 端到端 | 流水线代价 == 在全部排列、切分与吸盘组映射上的穷举最优解 | `tests/test_pipeline.py` |
| 认证 | 每个下界 ≤ 最优值 | `tests/test_bounds.py` |
| 聚类 | 容量可行性、零件覆盖、空簇修复、目标函数可插拔 | `tests/test_clustering.py` |
| 算法契约 | **每个注册算法**都必须：预算内跑完、可行、按种子可复现、不劣于零件编号序、解能通过独立复算；退化实例（1~2 零件）不挂 | `tests/test_search_algorithms.py` |
| **一次性抓取口径** | 进入/退出恒为 0、目标 = 内部 + 接缝、整体反向不变、片段↔组必须是双射、旧下界拒绝工作、新下界 ≤ 穷举最优 | `tests/test_no_home.py` |
| **接缝编码** | 零件对矩阵对称/非退化、端点互斥、指派最小化和（穷举对拍）、解码幂等、块序反转使头尾互换、窗口切分 | `tests/test_boundary_encoding.py` |
| **块序种群** | `flatten` 与 `decode` 等价、genome 与 π 正交、变异不跨块/不返回恒等移动、方向 DP == 穷举、反转不改变块内代价、规模策略语义、预算与可复现 | `tests/test_block_islands.py` |
| 兼容性 | 旧数据集可按位精确地重新生成；已发布的方案可复现 | `tests/test_data.py`, `tests/test_pipeline.py` |
| 报告 | 与上述相同的检查，以可读的 PASS/FAIL 报告形式给出 | `scripts/verify_framework.py` |

```bash
python -m unittest discover -s tests -t . -v   # 202 个测试（-t . 见下）
python scripts/verify_framework.py             # 5 项认证检查
```
