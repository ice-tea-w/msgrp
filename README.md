# MSGRP —— 多吸盘抓取路径规划问题（Multi-Suction Gripper Routing Problem）

面向“用**多吸盘末端执行器**抓取一组散乱零件”这一问题的研究框架，
该问题分解为三个阶段：

| 阶段 | 含义 | 代码 |
|---|---|---|
| 1. 聚类 | 哪些零件在同一轮次中被抓取（受容量约束） | `msgrp.decomposition.clustering` |
| 2. 零件吸取顺序 | 零件的访问序列 | `msgrp.decomposition.ordering`, `msgrp.search` |
| 3. 吸盘分配 | 哪个物理吸盘抓取哪个零件 | `msgrp.decomposition.assignment` |

本问题的标志性特征是**吸取顺序与吸盘分配之间的耦合**：吸盘 `j` 安装在 TCP 坐标系
中的 `O_j` 处，因此用吸盘 `j` 抓取零件 `i` 时，要求 TCP 到达 `X_ij = T_i ∘ O_j^{-1}`。
于是运动代价取决于（零件, 吸盘）配对，而不仅仅取决于零件本身。

框架遵循一条核心方法学原则，即*真实解嵌入评价*（real-solution-embedded
evaluation）：**候选方案按其完整 `(part, cup)` 序列的真实代价来评分**，且第 3 阶段
被精确求解。因此，搜索需要决策的一切都被限制在第 1–2 阶段之内。

---

## 安装

```bash
python -m pip install -r requirements.txt        # numpy、scipy
python -m pip install -e .                       # 可选，安装 `msgrp` 命令行工具
python -m pip install -e ".[viz,yaml]"           # 可选附加项（matplotlib、PyYAML）
```

包位于 `src/` 下；全部功能也可在不安装的情况下运行：

```bash
# Windows（PowerShell）
$env:PYTHONPATH = "src"
python -m msgrp registries
```

## 快速上手

```bash
# 列出所有已注册的策略（代价模型、聚类器、排序器、分配器、下界、搜索器）
python -m msgrp registries

# 1. 生成 / 载入一个实例
python scripts/generate_datasets.py                       # 写出 data/*.json 与索引
python -m msgrp describe --instance data/legacy_30.json

# 2. 构建并对一个方案评分（全部三个阶段），给出可认证下界
python -m msgrp plan --instance data/legacy_30.json --clusterer balanced_kmeans

# 3. 在评估预算下搜索访问顺序
python -m msgrp search --instance data/legacy_30.json \
    --algorithm insertion_local_search --evals 200 --seeds 0 1 2

# 4. 运行一个配置好的实验（变体 x 算法 x 随机种子，含下界与校验）
python scripts/run_experiment.py configs/experiment_smoke.json

# 5. 认证框架本身（几何、精确性、下界、legacy 复现）
python scripts/verify_framework.py
```

## 仓库结构

```
msgrp/
├── configs/                 实例与实验配置（JSON）
├── docs/                    问题定义、架构说明、扩展点
├── scripts/                 数据集生成、实验运行器、认证
├── src/msgrp/
│   ├── core/                数据模型、几何、代价模型、路径计账
│   ├── data/                实例（构件）生成 + JSON 持久化
│   ├── decomposition/       抽象接口背后的三个阶段
│   ├── evaluation/          方案精确计账、下界、参考实现、校验
│   ├── search/              预算、统一计账、排列算子、16 个搜索算法
│   ├── experiments/         运行配置、随机种子循环、结果报告
│   ├── viz/                 可选的 matplotlib 绘图
│   └── cli.py               `msgrp` 命令行接口
└── tests/                   226 个单元测试（标准库 unittest，兼容 pytest）
```

### 搜索算法名册（`msgrp registries` 可查）

| 类别 | 算法 | 来源 |
|---|---|---|
| 基线 | `random_restart`、`nearest_neighbour`、`insertion_local_search` | 本框架自带 |
| 标准元启发式 | `abc`（人工蜂群）、`ga`（遗传算法）、`sa`（模拟退火） | 经典实现 |
| 文献迁移 | `vrdabc`（可变表示离散人工蜂群） | Wang 等 2024, ESWA 254:124349 |
| 文献迁移 | `dutta`（KMCMSS 约束聚类+路由） | Dutta 等 2025, 多车场 mTSP |
| 文献迁移 | `hga`（µ+λ 混合遗传，STX 交叉） | 混合遗传 mTSP |
| 文献迁移 | `aco`（蚁群）、`tong`（混合 ACO+ABC） | 旧管线 module3 系列 |
| 文献迁移 | `aedga`（自适应经验离散 GA：负载-距离初始化 + 聚类局部搜索 + 自适应算子选择） | Chen 等 2026, 多趟采摘调度 |
| **结构无关基线** | **`aco_flat`**（不分簇的纯排列蚁群，候选直接进精确代价） | 本框架（对照用） |
| **结构先验** | **`boundary_stitched`**（块序枚举 + 首尾窗口邻域搜索） | 本框架（接缝感知编码，见下） |
| **块序种群** | **`block_islands`**（块序并行成岛 + 层内个体变异 + 方向解析 + 自适应规模） | 本框架（见下） |
| **全序实验变体** | **`block_islands_v2`**（完整块序空间 + UCB / 逐步减半 + 岛内 OX 交叉） | 本框架（实验性，见下） |

全部经 `SearchAlgorithm._run` 接入，共用同一套统一记账（评估计数 / 候选缓存 /
预算 / 尝试次数闸门），因此横向数值可直接比较。横向对比配置见
`configs/experiment_heuristics.json`。

### 一次性抓取口径与"接缝"创新点

`CostRegime.NO_HOME` 描述"工具一次性吸起全部零件、没有复位点"的场景：
`n_parts <= n_cups`，片段数与吸盘组数相等（片段↔组为双射），两端自由。该口径有一个
结构性质：**分解间隙恰好等于片段之间的衔接项（接缝）**——而阶段 3 的精确分配器按
构造完全不管接缝，于是这块差额是搜索唯一还没利用的空间。

`boundary_stitched` 专门针对它，分四步：① 由聚类器给出划分并构建**组受限的零件对
代价矩阵**（静态，60 零件约 0.16 s）；② 块内最近邻 + or-opt 构造；③ 块序枚举（`K<=6`
时精确）、每个顺序用真实目标函数打分；④ **首尾窗口邻域搜索**——在每块的头/尾窗口里做
"换人 / 换序 / 与块内互换"，每次动作都用精确目标函数评估。

配套的 `cluster_blocks` 聚类器把"`K = 组数` 的带容量 k-means"与"按排列切块"结合起来，
使搜索能控制块顺序，而划分本身仍由 k-means 决定。

```powershell
python -m msgrp gen --config configs/instance_one_pass_60.json --out data/one_pass_60.json
python scripts/study_seams.py                                   # 四臂消融（钉扎 / 窗口各值多少）
python -m msgrp experiment --config configs/experiment_boundary.json
```

### 块序种群与自适应规模（`block_islands`）

`boundary_stitched` 枚举块序但**只保留最优的一个**。这条路径有一个实测弱点：块序排名
会被"层内顺序"翻转 —— 同一批块序，按簇内 id 序排时第一名，在层内序做 60 次爬山之后
会掉到最末（极差反而从 14% 扩大到 28%）。于是本框架把块序**显式提升为种群**：

```
S = Π × ∏ I_k        Π = 块序（岛的身份，no_home 下 |Π| = (K-1)!/2）
                     I_k = 第 k 块的层内排列（岛内的个体）
```

* **岛** = 一个块序；岛与岛互不重叠，淘汰一个岛不会丢掉别的岛也能找到的解；
* **个体** = 一份层内顺序；`inner` 以块 id 为键、与 π 正交，因此同一个体可在岛间迁移；
* **三套算子分工**：π 由"迁移 / 出生"改动（不是变异）；块方向由**解析 DP** 求解
  （对称代价下整块反转不改变块内路径长度，实测 `internal` 极差 0.0，方向只改接缝）；
  层内顺序才由随机变异负责；
* **两阶段规模**：探索阶段所有岛等额，之后按真实进度缩减表现差的岛、把腾出的槽位
  补给好的岛（保护期内不缩减）。

四层都可替换（按注册表名）：变异算子 `adjacent_swap / insertion / segment_move /
reverse / seam_move / block_reverse / mixed`、方向求解 `exact / enumerate / identity`、
接受准则 `elitist / threshold / sa`、规模策略 `equal / racing / halving`。

```powershell
python scripts/study_islands.py --evals 400 --seeds 0 1 2 --bound no_home_mst
python -m msgrp experiment --config configs/experiment_islands.json
```

在 `one_pass_60` / `no_home` / 400 次评估 / 3 个种子上（`scripts/study_islands.py`）：
`boundary_stitched` 5037.6（确定性）、`block_islands` 完整臂**均值 4735.3**（最好
4656.7）；关闭 π 多样性后均值退化到 5036.6，关闭方向通道后 4896.1 —— 规模自适应在
"2 岛 / 400 次评估"这一档贡献接近 0，它的价值要在岛多、预算大时才体现。

### 全序实验变体（`block_islands_v2`）

`block_islands` 的块序候选固定首块（`(K-1)!/2`），只覆盖全空间 `K!/2` 的 `1/K`
——`K=5` 时是 12/60。`block_islands_v2` 枚举**完整块序空间**，并额外提供两个规模
策略（`ucb`、`sh` 逐轮砍半）与岛内 OX 交叉：

```powershell
python -m msgrp search --instance data/one_pass_60.json `
    --algorithm block_islands_v2 --regime no_home --clusterer cluster_blocks `
    --evals 5000 --seeds 0 1 2 `
    --params '{max_islands=12, evals_per_island=50, sizing=racing}'

python scripts/study_islands_v2.py --evals 400 2000 5000 --seeds 0 1 2   # 全臂对照
```

实测（`one_pass_60` / `no_home` / 5000 次评估 / 8 个种子）：全序候选 + 与默认相同的
12 岛 + `racing`，均值 **4323.1**，默认 `block_islands` **4532.2**（−4.6%，8/8 种子
更优，配对 t≈3.7）。但把候选**全部同时成岛**（60 岛）会因预算稀释而全面变差：同样
5000 次评估下 60 岛只跑 23 代、12 岛能跑 140 代。结论是**广度必须与预算/准入一起
放大**，而不是简单地把所有块序同时放进去。完整表格与诊断见
[`results/islands_v2/REPORT.md`](results/islands_v2/REPORT.md)。

**每个块序保留多组个体**（例如 10 个 123、10 个 132、10 个 213）只需把
`max_size` 设为 `2P` 并配 `sizing=equal`。在 K=3 基例（`data/one_pass_30_k3.json`，
30 零件 / 3×10 吸盘）上实测 5 个种子：`P=10` 在 2000/5000 次评估下均值
**2481–2510**，单块序基线 **2564**（约 −2.6%~−3.2%）；`P=20` 回落，
400 次评估下 `P=5` 反而更好。`sizing=racing` 会按表现重分个体数（2000 档最优
2465.9）。详见 [`results/islands_population/REPORT.md`](results/islands_population/REPORT.md)。

## 框架保证的性质

以下四条性质由构造强制保证，并由测试覆盖：

1. **第 3 阶段是精确的。** 在划分固定、轮次内顺序固定的情况下，位掩码 DP
   返回可证明最优的吸盘分配，匈牙利算法步骤返回可证明最优的“轮次→吸盘组”映射。
   在 `per_round` 计账口径下，分解后的目标函数*等于*真实目标函数，
   因此除第 1–2 阶段之外不残留任何间隙。
2. **每个解都可被独立复算。**
   `msgrp.evaluation.verification.verify_solution` 通过另一条代码路径重放一个解，
   并检查全部结构不变量（每个吸盘在每个轮次中只使用一次、所用吸盘不越出其所属
   吸盘组、禁忌配对未被使用、每个零件只被抓取一次）。
3. **结果自带其认证书与预算。** 每次运行都记录代价模型、成本口径、所用构件、
   随机种子、评估/时间预算，以及带间隙的可认证下界（下界以所报告的划分为条件，
   该条件被显式说明）。
4. **各变体在同一目标函数上比较。** `reevaluate_exact`（默认开启）用精确分配器
   对每个返回序列重新评分并报告 `exact_cost`，因为贪心式内层求解器报告的是其自身
   序列真实代价的一个上界——跨变体比较原始目标值等于在比较不同的函数。
5. **下界与口径绑定。** 含"进入/退出"项的下界（`trivial`、`mst_relaxation`）在
   `no_home` 口径下会变成**无效界**（LB > OPT），因此它们在那里返回 `valid=False`；
   `no_home_mst` 才是该口径的有效界。

## 绘图

`msgrp.viz` 是可选层（需要 matplotlib），没有任何代码会自动导入它：

```powershell
python -m msgrp plan --instance data/one_pass_60.json --regime no_home `
    --clusterer cluster_blocks --bound no_home_mst `
    --plot-seams results/seams.png --seam-u2 2
python scripts/study_seams.py --evals 120 --plot results/seams_study.png
```

`plot_cluster_seams` 画两张并排的图：左边是**零件空间**（每簇一种颜色，用于接缝调优
的零件用**同一颜色压暗的星形**标出，并标 `H`/`T` 表示它朝前驱还是朝后继）；右边是
**TCP 空间**的真实轨迹，片段之间的衔接段用粗虚线单独画出并标注实际代价——`no_home`
口径下，真实目标与分解目标的差额恰好就是这些虚线的总和。

![接缝可视化](results/seams_one_pass_60.png)

### 接缝零件选择的逐步改进（每次修改都留图）

第一版端点选择用的是"任选组内吸盘"的 min 松弛矩阵，它会把**埋在簇内部**的零件判成
"贴着邻居"（实测端点到自己簇最近零件只有 2.8，而平均 205）。三处修正逐项打开，
每一步都存一张图便于对照：

```powershell
python scripts/study_seam_steps.py --evals 300 --seed 0
# → results/seam_steps/S{0..4}_*_parts.png + summary.json
```

| 步骤 | 改动 |
|---|---|
| S0 | 改造前行为（松弛矩阵 + 窗口内少量动作） |
| S1 | + 用当前最优解的**真实 (part, cup) 位姿**重建矩阵（消掉 min 松弛） |
| S2 | + 端点候选穷举（并把"移到端点"而不是"交换"，不再扰乱块内路径） |
| S3 | + 接缝级联合枚举（一次换掉两侧端点） |
| S4 | + 精确目标函数下的块内 or-opt（块内占总目标 95% 以上） |

关键指标是 **实际 / 可实现最优**：固定当前吸盘分配，只换端点零件时该接缝能做到多小。
它把"端点选得准不准"从目标函数的涨落里分离出来。实测（60 零件、300 次评估）：
改造前的解是 **2.60×**，修正后降到 **1.34–1.40×**。

## 与旧管线的兼容性

legacy 数据集（`generated_tool_and_parts.json`）可直接载入，legacy 的螺旋吸盘布局与
均匀零件布局被**逐位（bit-for-bit）**复现，旧管线已发布的方案（`part_path_result.json`，
30 个零件，Z = 6473.355892164276）由精确分配求解器精确地复现——包括各轮次的吸盘序列：

```bash
python -m unittest tests.test_pipeline.TestLegacyReproduction -v
python scripts/verify_framework.py          # 校验 4
```

## 文档索引

* [`docs/full_flow.md`](docs/full_flow.md) —— **完整流程图**（入口 → 实例 → 评估器
  准备 → 预算/记账 → 16 个搜索算法 → 三阶段评估 → 认证与结果文件），含 PNG 与
  Mermaid 源码；重新生成：`python scripts/draw_full_flow.py`。
* [`docs/entry_points.md`](docs/entry_points.md) —— **启动接口与命令行全表**：
  四类入口（库 CLI / 控制台脚本 / 仓库脚本 / Python API）、每个命令的参数与实测输出、
  环境变量、退出码约定、一页速查、常见问题。
* [`docs/problem_definition.md`](docs/problem_definition.md) —— 记法、三阶段分解、
  代价计账口径、复杂度。
* [`docs/architecture.md`](docs/architecture.md) —— 各模块职责、数据流，
  以及这些结构性决策背后的理由。
* [`docs/extension_points.md`](docs/extension_points.md) —— 从研究方向（聚类、排序、
  分配、下界、双向搜索与布局协同设计）到需要改动的确切类与文件，
  以及每一项应当补充的测试。

## 约定

* 同一实例内单位保持一致（长度单位、秒）。角度在内部以弧度表示，在 JSON 中以度表示。
* 每个可插拔族都配有注册表，因此策略通过配置文件按名称选取，而不是硬编码在代码中。
* 扩展管线从不需要修改既有算法：新增一个类、将其注册、写一个测试。
