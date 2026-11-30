# 文献算法基线与复现说明

## 1. 为什么选这五篇

从 `论文精选/` 与 `论文实现/` 中按“与 one-pass 多吸盘路径规划的结构/应用接近程度”选五篇：

| # | 论文 | 与本文的关系 | 复现状态 |
|---|---|---|---|
| 1 | Dutta et al. (2025), *A heuristic with clustering-routing approach for the Multi-depot Multiple Traveling Salesman Problem* | **最接近**：先聚类再路由，正是本文要对比的 cluster-first route-second 路线 | 已有迁移实现 `dutta` |
| 2 | Tong et al. (2025), *A hybrid artificial bee colony algorithm with high robustness for the multiple traveling salesman problem* | 多车场 mTSP 的混合 ACO+ABC，强路由元启发式 | 已有迁移实现 `tong` |
| 3 | *A hybrid genetic algorithm for the min–max Multiple Traveling Salesman Problem*（论文实现/paper2） | 多车辆 min-max 路由的混合 GA，代表 HGA 路线 | 已有迁移实现 `hga` |
| 4 | Wang et al. (2024), *A variable-representation discrete artificial bee colony algorithm for a constrained hybrid flow shop* | 可变表示离散 ABC；与“排列 + 离散算子”直接相关 | 已有迁移实现 `vrdabc` |
| 5 | Chen et al. (2026), *An adaptive experience-based discrete genetic algorithm for multi-trip picking robot task scheduling in smart orchards* | **应用最接近**：采摘机器人多趟任务调度，自适应离散 GA | 新增 `aedga`（风格迁移） |

没有选：深度强化学习 CVRP、学习型 CVRP、车间调度/装配任务分配、无人机协同等——它们的
决策变量与 one-pass 抓取顺序差距更大，迁移成本高且可比性弱。

## 2. 复现口径

所有算法共用同一套评估器与记账：

- 候选 = 完整零件排列；
- 聚类器 `cluster_blocks` 切段；
- 阶段 3 位掩码 DP + 匈牙利精确分配；
- 成本 = 完整 `(part,cup)` 序列的真实目标；
- 预算 = 唯一精确评估次数（2k/5k），10 seeds，逐种子配对；
- 参数用各实现默认值，未针对测试实例调参；这是“原样迁移”的对照，不是“调优后的最强基线”。

## 3. 各实现的来源与差异

### 3.1 `dutta`（KMCMSS）

- 来源：旧管线 `search_dutta` → `src/msgrp/search/metaheuristics.py::DuttaSearch`
- 保留：约束 k-means 构造、4 种“选择与交换”位置映射、成功计数 + 轮盘赌规则池、
  停滞再生、2-opt。
- 差异：搜索变量是全局排列（按 capacity 切段），不是给定分组内的路径；
  `select_and_interchange` 改为安全交换，避免原实现可能覆盖零件、产生非法排列。

### 3.2 `tong`（HABC / ACO+ABC）

- 来源：旧管线 `module3_tong.py` → `src/msgrp/search/aco.py::TongHybridSearch`
- 保留：信息素构造、2-opt、蜂群邻域、参数 `TONG_POP_SIZE` / `TONG_ITERS` /
  `TONG_RHO` / `TONG_Q`。
- 差异：随机数生成器从 `random.Random` 换成 `numpy.Generator`，逐位复现旧结果不可能，
  但结构与参数一致。

### 3.3 `hga`（min–max mTSP 的 µ+λ 混合 GA）

- 来源：旧管线 HGA → `src/msgrp/search/metaheuristics.py::HgaSearch`
- 保留：插入法构造、STX 交叉、局部搜索、多样性重启。
- 差异：原问题是 min-max mTSP（多车辆、最小化最长路线），这里迁移为单排列 +
  切段评估；接受准则由注入的 `objective` 决定。

### 3.4 `vrdabc`（可变表示离散 ABC）

- 来源：`src/msgrp/search/vrdabc.py::VRDABCSearch`
- 保留：可变表示、改进插入算子、雇佣/观察/侦察蜂、双档案。
- 差异：论文 `selfEvo=20`，旧管线为控制单次评估成本取 5；本实现默认 5，
  可传 `selfevo=20` 回到论文值。

### 3.5 `aedga`（AEDGA 风格，新增）

- 来源：`src/msgrp/search/aedga.py::AedgaSearch`
- 保留三个核心机制：
  1. 负载-距离平衡初始化（最近邻序 + 绕 home 角度扫描序 + 随机序）；
  2. 聚类局部搜索（容量窗口内的 2-opt 试探）；
  3. 经验自适应算子选择（swap / insertion / reverse / or-opt 成功计数 + 轮盘赌）。
- **没有复现**：原文的 makespan 约束修复策略——one-pass 没有 makespan 约束，
  强行加入会改变问题。因此这是“AEDGA 风格”的迁移，不是逐行复现。
- 默认：`popsize=20, pc=0.9, pm=0.35, elite=2, local_prob=0.12, local_moves=4`。

## 4. 运行

```powershell
$env:PYTHONPATH = "src"; $env:PYTHONIOENCODING = "utf-8"

# 五篇文献算法 + V2 参照，60 零件 / 2k / 10 seeds
python scripts\study_baselines.py --instance data\one_pass_60.json --regime no_home `
  --evals 2000 --seeds 0 1 2 3 4 5 6 7 8 9 `
  --only DUTTA TONG HGA VRDABC AEDGA V2 `
  --out results\literature\one_pass_60

# 合并成表
python scripts\merge_baseline_arms.py --dir results\literature\one_pass_60
```

同样的命令替换 `--instance`、`--evals` 可做 60/100、2k/5k。

## 5. 结果

### 60 零件 / 2k / 10 seeds

| 算法 | 均值 | 相对 V2 | 胜/平/负 | p |
|---|---:|---:|---:|---:|
| V2（BOIS） | **4533.9** | — | — | — |
| VRDABC | 5452.1 | +20.25% | 0/0/10 | 0.00195 |
| AEDGA | 5947.8 | +31.19% | 0/0/10 | 0.00195 |
| HGA | 6042.7 | +33.28% | 0/0/10 | 0.00195 |
| DUTTA | 6718.3 | +48.18% | 0/0/10 | 0.00195 |
| TONG | 6928.3 | +52.81% | 0/0/10 | 0.00195 |

### 100 零件 / 2k / 5 seeds

| 算法 | 均值 | 相对 V2 | 胜/平/负 | p |
|---|---:|---:|---:|---:|
| V2（BOIS） | **9884.0** | — | — | — |
| VRDABC | 12353.1 | +24.98% | 0/0/5 | n/a |
| HGA | 13886.1 | +40.49% | 0/0/5 | n/a |
| DUTTA | 14259.4 | +44.27% | 0/0/5 | n/a |
| AEDGA | 14266.0 | +44.33% | 0/0/5 | n/a |
| TONG | 16424.8 | +66.18% | 0/0/5 | n/a |

**读法**：五篇文献算法里 **VRDABC 最强**，但仍比 V2 差 20–25%；其余差 31–66%。
这不是“文献算法本身弱”的结论：它们原问题（多车场 mTSP / 多趟调度）与 one-pass
多吸盘抓取不同，且这里用的是默认参数、未针对本问题调参。正文应写成“迁移后的对照”，
并明确 §3 的差异。

## 6. 论文里的写法建议

- 标题/正文统一用论文名或算法名（KMCMSS、HABC、HGA、VRDABC、AEDGA），不要用代码名；
- 明确写“adapted/migrated”，并给出差异表（本文件 §3），避免被审稿人认为冒充原算法；
- 主表把它们与 GA/ACO/ABC/SA 分栏：基础基线 vs 文献迁移基线；
- 若某个文献算法明显弱，不要只报均值，报“原问题不同 + 迁移差异”，否则不公平。
