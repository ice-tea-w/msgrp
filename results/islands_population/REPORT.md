# 每个块序保留多组个体（K=3 基例）

- 实例：`data/one_pass_30_k3.json`（30 零件；3 个吸盘组 × 10 个吸盘；每块 10 个零件）
- 来源配置：`configs/instance_one_pass_30_k3.json`（`python -m msgrp gen --config ...` 可重建）
- 口径：`no_home`；`euclidean`；聚类器 `cluster_blocks`（seed 0）
- 5 个种子（0–4），框架默认停滞规则（`stop_after_stall=8`、`max_kicks=4`、
  `max_generations=500`）
- 所有臂的 `no_home_mst` 下界与逐解校验均通过

## 臂定义

| 臂 | 形态 | 关键参数 |
|---|---|---|
| A0_boundary | `boundary_stitched` 参照 | — |
| A1_default | `block_islands`：**只有 1 个块序**（固定首块） | 默认 |
| P1_equal | 每个块序 **1** 个个体 | `max_size=2` |
| P3_equal | 每个块序 **3** 个个体 | `max_size=6` |
| P5_equal | 每个块序 **5** 个个体 | `max_size=10` |
| P10_equal | 每个块序 **10** 个个体（本次问题的形态） | `max_size=20` |
| P10_equal_x | 同上 + 岛内 OX 交叉 | `crossover_rate=0.3` |
| P20_equal | 每个块序 **20** 个个体 | `max_size=40` |
| P10_racing | 10 个起步，开发期按表现重分个体数 | `sizing=racing` |
| P10_sh | 10 个起步，逐轮砍掉差的块序（幸存者仍保留多组） | `sizing=sh` |

> 机制：`_run` 的初始规模是 `min(max_size // 2, remaining // (8K))`，所以
> `max_size = 2P` 就让每个岛恰好保留 `P` 个个体。K=3 时全序候选就是 3 个块序
> （`3! / 2`），因此 P10 的执行形态就是“10 个 123、10 个 132、10 个 213”。

## 结果（均值 / 最好 / 标准差）

### 400 次评估

| 臂 | mean | best | std |
|---|---|---|---|
| A1_default | 2557.9 | 2495.5 | 31.2 |
| P1_equal | 2526.3 | 2526.3 | 0.0 |
| P3_equal | 2516.5 | 2497.3 | 12.4 |
| **P5_equal** | **2505.5** | 2477.7 | 18.6 |
| P10_equal | 2545.3 | 2526.3 | 23.2 |
| P10_equal_x | 2532.6 | 2526.3 | 12.7 |
| P20_equal | 2565.3 | 2526.3 | 37.2 |
| P10_racing | 2525.8 | 2497.8 | 25.9 |
| P10_sh | 2517.5 | 2497.8 | 19.3 |

### 2000 次评估

| 臂 | mean | best | std | 实际用掉的评估 |
|---|---|---|---|---|
| A1_default | 2564.4 | 2528.1 | 18.2 | 178 |
| P1_equal | 2526.3 | 2526.3 | 0.0 | 113 |
| P3_equal | 2513.7 | 2497.3 | 11.3 | 409 |
| P5_equal | 2503.2 | 2477.7 | 19.9 | 694 |
| P10_equal | 2510.6 | 2421.0 | 61.2 | 1382 |
| P10_equal_x | 2499.8 | 2476.0 | 17.0 | 1664 |
| P20_equal | 2517.5 | 2487.1 | 25.5 | 2000 |
| **P10_racing** | **2465.9** | 2414.5 | 50.4 | 1687 |
| P10_sh | 2502.6 | 2416.0 | 52.1 | 1423 |

### 5000 次评估

| 臂 | mean | best | std | 实际用掉的评估 |
|---|---|---|---|---|
| A1_default | 2564.4 | 2528.1 | 18.2 | 178 |
| P1_equal | 2526.3 | 2526.3 | 0.0 | 113 |
| P3_equal | 2513.7 | 2497.3 | 11.3 | 409 |
| P5_equal | 2503.2 | 2477.7 | 19.9 | 732 |
| P10_equal | 2492.0 | 2404.8 | 72.7 | 1647 |
| **P10_equal_x** | **2480.7** | 2463.3 | 11.4 | 1574 |
| P20_equal | 2501.4 | 2462.6 | 29.2 | 3097 |
| P10_racing | 2487.9 | 2410.3 | 56.7 | 1562 |
| P10_sh | 2491.9 | 2410.3 | 58.5 | 1576 |

## 结论

1. **块序多样性本身有稳定收益。** A1（只有 1 个块序）在 2000/5000 档都是 2564.4；
   任何多块序臂都在 2466–2526 之间，约 **2–4%** 的改进。
2. **“每个块序保留多组”确实优于“每组只放 1 个”。** P1 固定在 2526.3（三次运行
   完全一致，因为 1 个个体的链很快收敛），P5/P10 降到 2503/2492。
3. **但“组数”不是越多越好。** P20（20 个/块序）在 5000 档回落到 2501.4，且消耗
   3097 次评估；P10 与 P5 是甜点区。400 档更明显：P10 反而比 P5 差 40（16 代 vs
   37 代，深度不够）。
4. **真正拉开差距的是“把个体数变成可调资源”**：`P10_racing` 在 2000 档最好
   （2465.9），因为它把表现差的块序的个体让给表现好的块序。
5. **岛内 OX 交叉没有稳定增益。** P10x 与 P10 的差（2000: −10.8；5000: −11.3）
   都在标准差（17–73）以内；交叉只换一个块，两个个体的层内序又同源，信息量有限。
6. **大多数臂在 ~700 次评估内就停住**（框架的停滞规则生效），所以 2000 与 5000
   两档对 A1/P1/P3/P5 完全一样；只有 P10/P20 还有东西可学。这也说明“多组个体”
   的价值在于**能把更多预算继续转化为改进**，而不是“组数”本身。

## 建议的配置

```powershell
# 每个块序固定 P 个个体：max_size = 2P，sizing = equal
python -m msgrp search --instance data/one_pass_30_k3.json `
    --algorithm block_islands_v2 --regime no_home --clusterer cluster_blocks `
    --evals 2000 --seeds 0 1 2 3 4 `
    --params '{max_islands=3, max_size=20, sizing=equal, crossover_rate=0}'

# 想让它自动把个体数从差的块序挪给好的块序：sizing=racing
#    （2000 档最优：2465.9）
--params '{max_islands=3, max_size=20, sizing=racing, crossover_rate=0}'

# 想砍掉差的块序、幸存者保留多组：sizing=sh
--params '{max_islands=3, max_size=20, sizing=sh, warmup_evals=2, birth=false, revive=false}'
```

- 预算 400 左右：`P=5`（`max_size=10`）比 `P=10` 更好。
- 预算 ≥ 2000：`P=10` 起，配合 `sizing=racing`。
- `K` 越大，`K!/2` 个块序越多，`P` 应相应减小（预算 = `P × K!/2 × 代数`）。

## 复现

```powershell
python -m msgrp gen --config configs/instance_one_pass_30_k3.json --out data/one_pass_30_k3.json
python scripts/study_islands_population.py --evals 400 2000 5000 --seeds 0 1 2 3 4
```

## 局限

- 单实例（K=3）、单聚类器种子、5 个随机种子；2000/5000 档的组间差异多在 1–2%，
  落在标准差附近，不能据此宣称“10 一定优于 5”。
- 所有臂都使用框架默认停滞规则；不同 `stop_after_stall` 会改变“用掉多少预算”，
  从而改变排序。
- 交叉只在岛内进行；跨岛注入（migration）尚未实现。
