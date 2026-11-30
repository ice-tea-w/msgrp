# 固定序列下的分配器对照（E2 的干净版本）

## 为什么要重做

`results/ablation_lite` 的消融让每个分配变体各自跑搜索。`nearest_neighbour` 的 2-opt
用的是**该变体自己的目标函数**，所以换 `group_solver` 会改变搜索轨迹。按 `exact_cost`
重排后，NN 上 V1/V3（7390.8 / 7009.6）反而低于 V0（7419.5）——这不是“精确分配更差”，
而是搜索轨迹被混淆了。用这份数据写“精确分配更好”，审稿人一问就穿。

本实验把**序列固定**：同一批序列分别用四种分配器重打分，差异只来自分配器本身。

## 设置

- 实现：`scripts/study_assignment_fixed.py`
- 分配器：`dp_hu`（位掩码 DP + 匈牙利）、`greedy_hu`（贪心局部 + 匈牙利）、
  `dp_greedy`（DP + 贪心组指派）、`greedy_greedy`
- 序列池：identity、NN、insertion local search（5 seeds）、boundary / v2（仅 `no_home`）、
  8 条固定种子随机排列
- 两个口径：
  - `legacy_30` / `per_round` / `sequential`：11 条序列
  - `one_pass_60` / `no_home` / `cluster_blocks`：13 条序列
- 每条序列每个变体都独立 `verify_solution`；全部通过。

## 结果

### `per_round`（legacy_30）

| 变体 | 均值 | 均值差 vs DP+HU | 胜/平/负 |
|---|---|---|---|
| dp_hu | 9574.2 | - | - |
| greedy_hu | 9954.5 | +380.2 | 0/0/11 |
| dp_greedy | 9744.2 | +170.0 | 0/3/8 |
| greedy_greedy | 10137.4 | +563.2 | 0/0/11 |

**贪心反超精确：0/11。** 精确分配在每一条固定序列上都不劣于贪心，符合“匈牙利最小化的
矩阵就是真实轮次成本”的构造。局部 DP 的价值（约 +4.0%）大于组指派（约 +1.8%）。

### `no_home`（one_pass_60）

| 变体 | 均值 | 均值差 vs DP+HU | 胜/平/负 |
|---|---|---|---|
| dp_hu | 9153.3 | - | - |
| greedy_hu | 10468.3 | +1315.1 | 0/0/13 |
| dp_greedy | 9790.6 | +637.4 | 0/0/13 |
| greedy_greedy | 11168.8 | +2015.5 | 0/0/13 |

**贪心反超精确：0/13。** 在这批序列上，按片段内部成本最优的组映射在真实目标上也赢了。
这**不**证明一般性最优：`no_home` 下接缝项依赖组映射，原则上存在“内部成本略高、接缝
小得多”的映射。它只说明：在该实例与这批序列上，接缝没有翻转分配排序。

DP+HU 的最好序列成本 5037.6，贪心最好 6202.6（+23%）；即使在最好序列上，精确分配也
明显更重要。

## 对论文的含义

1. **可以写**：“固定划分与顺序时，阶段 3 的 DP+匈牙利在 `per_round` 下逐序列不劣于
   贪心分配；在 `no_home` 下它最小化片段内部成本，实验上也没有被贪心在真实目标上反超。”
2. **不能写**：“`no_home` 下阶段 3 对真实目标全局精确。”接缝依赖组映射，精确性只到
   内部成本为止。这句话必须保留。
3. **旧消融的 `exact_cost` 反转不能当证据**；如果论文要保留“精确分配更好”的消融，
   应引用本实验（固定序列），而不是 `results/ablation_lite`。
4. 下一步若要量化“接缝导致的分配次优性”，需要对固定序列枚举全部组排列（K=5 时 120 个），
   计算真实目标下的最优映射，再与匈牙利比较；这是 E2 的可选加强项。

## 复现

```powershell
$env:PYTHONPATH = "src"; $env:PYTHONIOENCODING = "utf-8"

python scripts/study_assignment_fixed.py --instance data/legacy_30.json `
    --regime per_round --clusterer sequential --seeds 0 1 2 3 4 --n-random 8 `
    --out results/assignment_fixed/legacy30_per_round

python scripts/study_assignment_fixed.py --instance data/one_pass_60.json `
    --regime no_home --clusterer cluster_blocks --seeds 0 1 2 3 4 --n-random 8 `
    --out results/assignment_fixed/onepass60_no_home
```
