# `block_islands_v2` 对照实验报告

- 实例：`data/one_pass_60.json`（60 零件；5 个吸盘组 × 12 个吸盘）
- 口径：`no_home`；代价模型 `euclidean`；聚类器 `cluster_blocks`（seed 0）
- 下界：`no_home_mst`（表中未列 gap，逐解校验全部通过）
- 所有臂共用同一套 `Objective` 记账：预算 = 唯一精确评估次数
- 机器：Windows / Python 3.13 / numpy；单进程串行

代码：`src/msgrp/search/block_islands_v2.py`；
脚本：`scripts/study_islands_v2.py`；
测试：`tests/test_block_islands_v2.py`（12 个用例）。

---

## 1. 臂定义

| 臂 | 算法 | 关键参数 | 说明 |
|---|---|---|---|
| A0_boundary | `boundary_stitched` | 默认 | 确定性参照（块序枚举只留一个） |
| A1_default | `block_islands` | 默认 | 现状基线（候选 = 固定首块 12 个，racing） |
| A2_wide_proxy | `block_islands` | `max_islands=60, evals_per_island=5` | 放宽岛数，但候选仍是 12 个 |
| B1_v2_full_racing | `block_islands_v2` | 60 岛，`racing`，无交叉 | 全序 + 全部成岛 |
| B2_v2_full_ucb | `block_islands_v2` | 60 岛，`ucb`，无交叉 | 全序 + 全部成岛 + UCB |
| B3_v2_full_ucb_x | `block_islands_v2` | 60 岛，`ucb`，`crossover_rate=0.3` | 再加岛内 OX |
| B4_v2_top12_racing | `block_islands_v2` | `max_islands=12, evals_per_island=50`，`racing`，无交叉 | **全序 + 与 A1 相同岛数** |
| B5_v2_top12_ucb | `block_islands_v2` | 同上，`ucb` | 隔离规模策略 |
| B6_v2_top12_ucb_x | `block_islands_v2` | 同上，`ucb` + OX | 隔离交叉 |
| B7_v2_full_sh | `block_islands_v2` | 60 岛，`sh`（逐轮砍半），`birth/revive=False` | 广撒网后集中 |
| B8_v2_full_sh_x | `block_islands_v2` | 同上 + OX | |

> B4/B5/B6 的候选池来自**完整块序空间**按接缝代理排序的前 k 个；A1 的候选池来自
> “固定首块”的 12 个。两者岛数、初始规模、代数在 5000 次评估下完全相同，因此
> **B4 vs A1 是纯粹的“候选池质量”对照**。

---

## 2. 结果（3 个种子：0/1/2，均值）

### 2.1 主表：全序 + 60 岛同时并存

| 臂 | 400 | 2000 | 5000 |
|---|---|---|---|
| A0_boundary | 5037.6 | 5037.6 | 5037.6 |
| A1_default | **4735.3** | **4634.6** | **4533.3** |
| A2_wide_proxy | 5013.5 | 4745.9 | 4533.3 |
| B1_v2_full_racing | 5232.5 | 4710.3 | 4610.6 |
| B2_v2_full_ucb | 4782.7 | 4720.6 | 4679.1 |
| B3_v2_full_ucb_x | 4782.7 | 4769.1 | 4577.1 |

### 2.2 全序 + 12 岛（与默认同岛数）

| 臂 | 400 | 2000 | 5000 |
|---|---|---|---|
| B4_v2_top12_racing | 4960.2 | **4570.0** | **4283.3** |
| B5_v2_top12_ucb | 5059.8 | 4572.5 | 4486.2 |
| B6_v2_top12_ucb_x | 4972.4 | 4584.0 | 4315.0 |
| （A1_default 对照） | 4735.3 | 4634.6 | 4533.3 |

### 2.3 逐轮砍半（60 岛 → 2 岛）

| 臂 | 400 | 2000 | 5000 |
|---|---|---|---|
| B7_v2_full_sh | 5173.2 | 4649.9 | 4500.2 |
| B8_v2_full_sh_x | 5063.6 | 4685.6 | 4619.1 |
| （A1_default 对照） | 4735.3 | 4634.6 | 4533.3 |

### 2.4 8 种子扩展（5000 次评估，A1 vs B4）

| 指标 | A1_default | B4_v2_top12_racing |
|---|---|---|
| 均值 | 4532.2 | **4323.1** |
| 标准差 | 127.1 | 121.7 |
| 中位数 | 4576.5 | 4358.1 |
| 最好 | 4239.1 | **4081.6** |
| 逐种子胜场 | — | **8/8** |

配对差（A1 − B4）：均值 209.1，标准差 161.0，`t ≈ 3.67`（df = 7），相对改进 **4.61%**。

---

## 3. 诊断

1. **全序候选本身是净收益，但只在岛数不变时成立。** B4 在 2000 次评估起就优于 A1，
   5000 次评估下 8/8 种子更好（−4.6%）。此时两者岛数、初始规模、代数完全一致，
   差异只来自候选池。
2. **“所有块序同时成岛”是负收益。** B1/B2/B3 在 400/2000/5000 三档全部不如 A1。
   5000 次评估下 60 岛只够跑 23 代（每代 240 次评估），而 12 岛能跑 140 代（每代
   48 次）。预算被摊薄后，每个岛连“层内顺序”都还没爬完。
3. **UCB 不是稳定改进。** 12 岛档：2000 次与 racing 持平（4572.5 vs 4570.0），
   5000 次明显更差（4486.2 vs 4283.3）。60 岛档也一样互有胜负。
4. **岛内 OX 交叉没有稳定收益。** B6 略差于 B4（4315.0 vs 4283.3）；B8 差于 B7
   （4619.1 vs 4500.2）；仅在 60 岛 + UCB 的 5000 档 B3 好于 B2（4577.1 vs 4679.1）。
   可能原因：交叉只换一个块，而岛内个体本就共享同一 π，重组带来的新信息有限。
5. **逐轮砍半只在 5000 档勉强追平**（4500.2 vs 4533.3），低预算更差——砍半之前的
   “广撒网”阶段本身就很贵（60 岛 × 4 个体 ≈ 240 次评估的种子开销）。
6. **代理排序仍是准入瓶颈。** 全序候选按接缝代理取前 k，而块序排名会被层内顺序
   翻转（README 已记录 14% → 28% 的极差扩大），所以“代理前 12”未必是“真实前 12”。
   这解释了为什么 B4 的收益是温和的 4.6% 而不是数量级。

---

## 4. 结论与建议

- **默认仍用 `block_islands`**：在 400 次评估这一档它显著最好（4735.3），而 v2 的
  全序候选需要更多预算才能回本。
- **预算 ≥ 2000、且想要全序时**，用这条配置（本轮最优）：

  ```powershell
  python -m msgrp search --instance data/one_pass_60.json `
      --algorithm block_islands_v2 --regime no_home --clusterer cluster_blocks `
      --evals 5000 --seeds 0 1 2 `
      --params '{max_islands=12, evals_per_island=50, sizing=racing, crossover_rate=0}'
  ```

- **不要把 60 个块序同时放进去**。若确实想扩大候选池，正确方向是“预算感知的准入”：
  先用极小的真实评估给所有候选定级（而不是代理），再逐步翻倍幸存者的预算
  （successive halving 的正确形态），并把 `max_size` 放宽到能吸收集中后的预算。
  本轮 B7 的失败点在于：砍半从第 2~3 代开始，此时每个岛只有约 10 次评估，排名
  噪声很大，被砍掉的块序又不会回来（birth/revive 关闭）；2000 档更是在砍到 2 岛后
  只剩 1~2 代可以深挖。
- **交叉需要重新设计**：块内 OX 在两份已经高度同源的层内顺序之间交换信息太少。
  若要保留重组，更合理的是“整体重排某块的若干子段 + 方向位一起遗传”，或直接
  跨岛注入（migration），而不是同岛内 OX。

---

## 5. 复现

```powershell
$env:PYTHONPATH = "src"; $env:PYTHONIOENCODING = "utf-8"

# 主表 + top12 + sh（分别写 results/islands_v2、islands_v2_top12、islands_v2_sh）
python scripts/study_islands_v2.py --evals 400 2000 5000 --seeds 0 1 2
python scripts/study_islands_v2.py --evals 400 2000 5000 --seeds 0 1 2 `
    --only B4_v2_top12_racing B5_v2_top12_ucb B6_v2_top12_ucb_x `
    --out results/islands_v2_top12
python scripts/study_islands_v2.py --evals 400 2000 5000 --seeds 0 1 2 `
    --only B7_v2_full_sh B8_v2_full_sh_x --out results/islands_v2_sh

# 8 种子扩展
python scripts/study_islands_v2.py --evals 5000 --seeds 3 4 5 6 7 `
    --only A1_default B4_v2_top12_racing --out results/islands_v2_extra

# 契约测试
python -m unittest tests.test_block_islands_v2 tests.test_block_islands `
    tests.test_search_algorithms -v
```

---

## 6. 局限

- 单实例、单聚类器种子；结论不能直接外推到 `K=3` 或 `K=6` 的实例。
- 8 个种子只覆盖 5000 档；2000 档只有 3 个种子，效应量更小（约 1.4%）。
- 所有计时都是串行、单机；未做固定 wall-clock 的等算力对照。
- `block_islands_v2` 的完整枚举上限为 7 个块；`K > 7` 时退化为恒等块序（见模块
  docstring《用法》后的参数说明）。
