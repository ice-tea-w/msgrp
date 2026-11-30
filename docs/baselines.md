# 基础启发式基线（GA / ACO / ABC / SA）

这四类算法在框架里是**结构无关基线**：只搜索“全体零件的一个排列”，不接触块、
接缝或吸盘。排列交给评估器后：

1. `clusterer.partition(instance, perm)` 切出轮次；
2. 阶段 ③ 对每个 `(片段, 吸盘组)` 做位掩码 DP，精确求解组内吸盘分配；
3. 匈牙利算法精确求解“片段 → 吸盘组”；
4. `_build_round` 用真实 `(part, cup)` 位姿核算成本。

因此四者的 `best_cost` 都是**精确分配后的真实成本**，与块序种群方法在同一目标函数上
可比。

## 算法与参数

| 臂 | 注册名 | 实现 | 关键参数（默认） | 说明 |
|---|---|---|---|---|
| GA | `ga` | `search/metaheuristics.py` | `popsize=20, pc=0.9, pm=0.2, elite=2` | 3 元锦标赛 + OX + swap 变异 + 精英 |
| ACO | `aco_flat` | `search/aco_flat.py` | `ant_count=32, alpha=1, beta=3, evaporation=0.3` | 纯排列蚁群，无 home 节点，精英沉积 |
| ABC | `abc` | `search/metaheuristics.py` | `psize=10, limit=20` | 雇佣 / 观察 / 侦察蜂，邻域为 swap |
| SA | `sa` | `search/sa.py` | `t0_ratio=0.05, t_end_ratio=5e-4, reheat_after=200` | 排列邻域 + Metropolis 接受 + 按预算降温 + 回火 |

> `aco`（带 home 虚拟节点）保留为旧管线参照；做 `no_home` 对比时建议用 `aco_flat`。

## 统一口径

- 表示：完整排列；解码器 `cluster_blocks`（所有人相同）；
- 成本：唯一入口 `objective(perm)`（精确评估器）；
- 预算：唯一评估次数（主口径），墙钟（辅口径）；
- 初始解：恒等序（基类先评估一次）；
- 种子：同一批种子，逐种子配对；
- 参数：在独立验证集上调好并冻结，测试种子不参与调参。

## 运行

```powershell
# 四类基线 + 块序种群参照（V2）
python scripts/study_baselines.py --evals 2000 5000 --seeds 0 1 2

# 只跑其中两个臂，先做冒烟
python scripts/study_baselines.py --only GA SA --evals 500 --seeds 0

# 单独跑某个算法
python -m msgrp search --instance data/one_pass_100_k10.json `
    --algorithm sa --regime no_home --clusterer cluster_blocks `
    --evals 5000 --seeds 0 1 2 `
    --params '{t0_ratio=0.05, t_end_ratio=5e-4, reheat_after=200}'
```

输出：`results/baselines/study.json` 与 `summary.md`（均值 / 最好 / 中位 / 标准差、
评估数、墙钟、gap、相对 V2 的均值差与逐种子胜负、Wilcoxon p 值）。

## 参数整定建议

| 算法 | 网格 |
|---|---|
| GA | `popsize {20,30,50}` × `pc {0.8,0.9,1.0}` × `pm {0.1,0.2,0.3}` |
| ACO | `ant_count {16,32,64}` × `beta {2,3,4}` × `evaporation {0.2,0.3,0.5}` |
| ABC | `psize {10,20,40}` × `limit {10,20,50}` |
| SA | `t0_ratio {0.01,0.05,0.1}` × `neighbour {mixed,swap}` × `reheat_after {0,100,200}` |

在 `one_pass_60`、种子 100–102、预算 2000 上选均值最优，冻结后跑测试种子 0–9。

## 注意

- 四类基线的每次评估几乎都是“新排列 → 冷 DP”，单次约 60 ms；块序种群方法约 7 ms。
  因此除了等评估次数，还要报告**等墙钟**下的结果。
- 不要给基线单独加“贪心吸盘分配”或“把吸盘编进染色体”：那会同时改变搜索空间与
  目标函数，数字不可比。
