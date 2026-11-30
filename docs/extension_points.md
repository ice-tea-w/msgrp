# 扩展点

本框架的设计使得一条研究路线可以在**不改动现有算法**的情况下推进：新增一个类、
用装饰器把它注册进去、再补一个测试。本文档把研究想法映射到确切的改动点。

图例：**ready（已就绪）** = 改动点已经存在，只需一个新的实现；
**partial（需要改动数据模型）** = 支撑性基础设施已存在，但还需要改动数据模型；
**new（需新增模块）** = 需要新增一个模块。

---

## 1. 阶段 1 —— 聚类 / 轮次划分

| # | 想法 | 改动点 | 状态 |
|---|---|---|---|
| C1 | **路径感知的带容量聚类**：最小化*真实*轮次代价（MST + 复位位往返）的每轮代理量，而不是最小化紧致度 | `GreedyCapacitatedClusterer.objective_value` 接受 `radius` / `mst` / `home_roundtrip` / `round_proxy`，也接受**任意可调用对象** `(points, instance) -> float`；在 `decomposition/clustering.py` 中注册 `Clusterer` 的一个新子类 | 已就绪 |
| C2 | **协同聚类**：联合求解划分*与*片段→吸盘组分配（最小费用流 / 集合划分），而不是在固定划分上运行匈牙利算法 | `LocalDPHungarianAssigner.assign_segments_to_groups(cost_matrix)` —— 把匈牙利步骤替换成一个带容量的流模型，其列对应 (round, group) 配对；代价矩阵已经可用 | 已就绪 |
| C3 | **内生的轮次数 / 柔性容量**：让 `K` 与每轮次负载成为决策变量（最后一轮出现空吸盘、某些吸盘组被使用两次） | `RunConfig`/`PartitionResult.group_ids` 已经允许逐轮次的吸盘组映射；新增一个会输出不均匀片段的聚类器，以及一个能容忍 `size < capacity` 的 `PartitionResult` 消费方（DP 与匈牙利算法已经可以做到） | 已就绪 |
| C4 | **鲁棒聚类**：应对位姿不确定性 / 漏抓 | 新增一个在零件位置上优化分布鲁棒目标的 `Clusterer`；如果把不确定性表达在聚类器内部，则 `Instance` 无需改动 | 已就绪 |
| C5 | **节拍（min-max）目标**：均衡各轮次代价，而不是最小化总代价 | `Objective(objective="makespan")` 已经按 `Solution.makespan` 计分；把它与 `evaluation.metrics.balance_report` 配合使用 | 已就绪 |

可供对比的参考实现：`SequentialClusterer`（旧实现）、
`BalancedKMeansClusterer`（KMCMSS 风格）、`GreedyCapacitatedClusterer`。

---

## 2. 阶段 2 —— 零件吸取顺序

| # | 想法 | 改动点 | 状态 |
|---|---|---|---|
| P1 | **增量精确评估**：一次移动只改变 1–2 个片段，因此只刷新代价矩阵中受影响的行 | `LocalDPHungarianAssigner.build_cost_matrix` 返回 `(matrix, local_results)`；在多次调用之间保留它们，只重算发生变化的行。位姿表（`PoseTables`）本来就对每个实例只构建一次 | 已就绪 |
| P2 | **代理预筛 + 精确校验**：对所有邻居用廉价的回归代理评估，只对前 k 个做精确评估 | 包装目标函数：`search/base.Objective` 是通往评估器的唯一路径，因此一个筛选包装层可以不加改动地与每一个算法组合 | 已就绪 |
| P3 | **元启发式 / 学习引导的搜索** | 实现 `SearchAlgorithm._run(instance, objective, rng)`；预算、记账、缓存与尝试次数闸门都会被继承。**已迁移完成**：`abc`、`ga`、`dutta`、`hga`（`search/metaheuristics.py`）、`vrdabc`（`search/vrdabc.py`）、`aco`、`tong`（`search/aco.py`）、`boundary_stitched`（`search/boundary_search.py`）、`block_islands`（`search/block_islands.py`），共 12 个算法在册；`RunConfig.algorithm_params` 无需改代码即可传参。剩余空间：神经构造式启发式、学习得到的邻域选择 | 已就绪（部分已实现） |
| P4 | **多目标搜索**（总时间 vs. 完工时间 vs. 能耗 vs. 吸盘磨损） | `Objective` 只对一个标量计分，但搜索可以读取 `Solution` 的任意字段（`makespan`、`balance_ratio`、`cost_breakdown`），并在 `_run` 内部定义自己的标量化方式或 Pareto 存档 | 已就绪 |
| P5 | **运动学真实感**：加速度受限的时间计算、接近／退出安全高度、腕部姿态可达性 | `CostModel` 子类（`TrapezoidalTimeCost` 是一个可用的例子）；姿态通过 `CostModel.rotation_delta` / yaw 数组进入。可达性转化为禁忌（不可行）配对（见 A1）。完整的 6 自由度位姿需要把 `build_tcp_poses` 推广（通用形式的 `tcp_pose` 已经存在） | 需要改动数据模型 |
| P6 | **可变的片段边界**：把切分位置纳入搜索，而不是使用固定容量 | 表示形式是一个排列，因此若搜索要改变对排列的*解释*，就需要一个自定义聚类器：实现一个读取候选解中编码的片段长度向量的聚类器。`Clusterer.partition(instance, ordered_part_ids)` 是唯一需要的钩子 | 需要改动数据模型 |
| P7 | **接缝感知的分块编码**（已实现）：k-means 定划分，块顺序与首尾端点由搜索决定 | `decomposition/boundary.py`（组受限的零件对矩阵、互斥端点指派、幂等解码器）+ `search/boundary_search.py`（块序枚举 + 首尾窗口邻域搜索）+ `cluster_blocks` 聚类器。**前提是 `no_home` 口径**：那里分解间隙恰好等于接缝项。剩余空间：把窗口动作与阶段 3 的吸盘分配联合求解（即 A4 的最小切片），让"接缝那一端用哪个吸盘"也成为决策变量 | 已就绪 |
| P8 | **块序种群 / 岛模型**（已实现）：把块序提升为种群，块内顺序作为个体，按进度分配预算 | `search/block_islands.py`：`Genome`（与 π 正交）+ `Island` + 四个注册表（`BLOCK_MUTATORS` / `ORIENTATION_SOLVERS` / `ACCEPTANCE_RULES` / `SIZING_POLICIES`）。块方向是**可解析求解**的二元链状 MRF（整块反转不改变块内路径长度）。剩余空间：把 UCB / successive-halving 换进 `SIZING_POLICIES`；把方向 DP 与阶段 3 的吸盘分配联合起来（当前方向 DP 用当前解的实现位姿预测，再由一次精确评估确认） | 已就绪 |

---

## 3. 阶段 3 —— 吸盘分配

| # | 想法 | 改动点 | 状态 |
|---|---|---|---|
| A1 | **可达性 / 碰撞约束**（禁忌配对） | 已端到端支持：设置 `Instance.forbidden`（生成器：`forbidden_rule="random"`，或者从运动学模型构建掩码）。DP、匈牙利算法、下界与校验器都会遵守它 | 已就绪 |
| A2 | **多吸盘协同抓取**（一个零件由 `k` 个吸盘共同吸取） | `Part.demand_cups` 已存在；在 DP 扩展到分组需求之前，`LocalDPHungarianAssigner.assign` 会抛出一个明确的错误。实现方式：把状态扩展为 `(used-cup set, last cup set of the current part)` —— 或者把局部问题当作集合打包／DP 来求解，对每个零件枚举吸盘子集，并以每轮次的背包容量为约束 | 需要改动数据模型 |
| A3 | **可靠性 / 负载感知的分配**（吸取成功概率、零件重量、质心） | `Cup.max_load`、`Cup.reliability`、`Part.weight` 都会经由 IO 传递；新增一个局部求解器（注册到 `LOCAL_SOLVERS`），其可行性测试会拒绝违反负载或可靠性约束的分配。由于 DP 把不可行配对视为 `+inf`，可靠性的*机会约束*就变成了一个可行性谓词 | 需要改动数据模型 |
| A4 | **跨轮次耦合**（吸盘磨损均衡、工具组切换、轮次之间共用吸盘） | 这会破坏使当前分解保持精确的轮次独立性。实现为一个新的 `Assigner`，它一次性接收全部片段（接口本身已经如此），并在各轮次上求解拉格朗日松弛 / 列生成；需明确报告精确性的损失 | 需新增模块 |
| A5 | **联合问题的精确认证**（小规模实例）与**更宽的吸盘组** | `evaluation/reference.brute_force_plan` 对极小实例枚举整个空间；`solve_segment_assignment` 在 `m > 62` 时会报错（`_masks_by_popcount` 中的位掩码限制）—— 改用字典键控的状态空间或动态位宽即可支持 `m ≥ 64` | 已就绪 |

---

## 4. 跨阶段与方法论改动点

| # | 想法 | 改动点 | 状态 |
|---|---|---|---|
| X1 | **吸盘布局 ↔ 路径的协同设计（双层）**：吸盘组中心 / 组内间距成为设计变量 | `CUP_LAYOUTS` 的工厂函数接收整个 `InstanceConfig`，因此一个设计好的布局就是一个新的生成器；外层循环针对内层流水线（`Evaluator`）优化布局参数。双层目标只需要 `experiments/runner.py` | 已就绪 |
| X2 | **形式化**（问题命名、NP-hard 性、多项式可解的特例） | `docs/problem_definition.md` §6 已经陈述了这些特例；证明与命名属于论文的内容，但本框架让这些论断保持可检验 | 已就绪 |
| X3 | **基准测试集 + 基线** | `scripts/generate_datasets.py` 生成实例集；`configs/*.json` 定义各项研究；每个结果都嵌入其配置 | 已就绪 |
| M1 | **解耦代价** | `evaluation/metrics.price_of_decoupling(decoupled_cost, joint_cost)`；在搜索循环中用精确评估器得到 `Z_joint`，用几何 `Orderer` 得到 `Z_decoupled` | 已就绪 |
| M2 | **更强的可认证下界**（分配松弛、1-tree、拉格朗日） | 实现 `LowerBound.compute(...)` 并在 `LOWER_BOUNDS` 中注册它；`tests/test_bounds.py` 已经针对暴力枚举断言有效性契约，因此新下界一经注册即获得认证 | 已就绪 |
| M3 | **等算力 vs. 等评估次数的对比研究** | `RunConfig.max_evaluations` / `time_limit_s`；两者都会随每个结果一起记录（`configs/experiment_ablation.json`、`configs/experiment_equal_compute.json`） | 已就绪 |
| M4 | **跨分配变体的公平比较** | `RunConfig.reevaluate_exact`（默认开启）会用精确分配器对每个返回的序列重新计分，并把 `exact_cost` 报告在变体自身目标值的旁边。**切勿跨变体比较所报告的目标值**：贪心的内层求解器报告的是其自身序列真实代价的上界，因此两个变体报告的是不同的函数 | 已就绪 |
| M5 | **解耦代价的实测** | 把同一次搜索运行两遍，一遍用精确评估器（`Evaluator` 默认设置），一遍用代理排序器（`ORDERERS`），然后计算 `price_of_decoupling(Z_proxy, Z_exact)` | 已就绪 |

---

## 5. 新增组件的检查清单

1. **新增类**，放在对应的模块中（`decomposition/clustering.py`、
   `ordering.py`、`assignment.py`、`search/local_search.py`、
   `evaluation/bounds.py`、`core/cost_models.py`、`data/generators.py`）。
2. **注册它**：`@REGISTRY("name", doc="one-line meaning")`。
3. **在类 docstring 中说明它实际优化的目标**——基于代理的组件必须写明这一点，
   否则所报告的数值会悄悄改变含义。
4. 对于任何声称优化真实目标的部分，**使用精确评估器**（`Objective`）；
   切勿在搜索内部调用代价代理。
5. **新增一个测试**，断言你所依赖的性质：相对 `evaluation/reference` 的最优性、
   相对暴力枚举的有效性，或者对所生成解的校验。
6. **新增一个配置**放在 `configs/` 中，并在本文档中提及该改动点。

## 6. 该结构所防止的反模式

* 从算法中直接调用评估器——会绕过计数器、缓存与预算；每个算法都必须经由
  `Objective`。
* 在 `Clusterer` 内部重新优化顺序——划分与顺序是两个相互独立的阶段；一个会重排
  顺序的聚类器会悄悄改变消融实验所度量的内容。应当返回集合，让 `Orderer`（或
  搜索）去对它们排序。
* 给一个声称最小化真实代价的搜索加上代理目标——这正是 `Objective` 存在的理由。
* 报告代价却不带成本口径：`Solution.regime` 被写入每个文件正是出于这个原因。
