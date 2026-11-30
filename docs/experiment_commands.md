# 实验命令清单（更新：V2 早停已修，等墙钟需重跑，168 runner 已修）

## 0. 当前状态

- **E1 主基线 30/60/100 已完成**：见 [REPORT_main.md](results/baselines/REPORT_main.md)。
- **V2 关早停 30/5k 已跑完**：均值 **2453.8**，用满 5000 evals，仍比 SA 的 2225.8 差 10.2%。
  → 30 零件 / 5k 是小 K 的真实边界案例，不是早停造成的。
- **现有 `equal_time/one_pass_60_60s` / `_300s` 的 SA 数字作废**：SA 的降温系数按
  `max_evaluations=1e6` 推导，时间限制下几乎不降温。已给 SA 增加 `schedule_evals` 参数，
  必须用 `--sa-schedule-evals` 重跑。
- **168 已完成**：V2 13080.8 vs SA 20395.7（+55.9%），V2 87 s vs SA 505 s。
- **等墙钟 60 s 已完成**：V2 4423.8 vs SA 5255.3（V2 10/10 胜）。
- **等墙钟 300 s 需重跑**：SA 计划 8000 步但只跑了 1710 次评估，温度没降完；
  用 `--sa-schedule-evals 1700` 重跑到 `equal_time_sched/one_pass_60_300s_cal`。
- **168 runner 已修**：`-Arms V2,SA` / `-Seeds 0,1,2` 现在会正确拆分；已实测通过。

## 1. 现在请跑

### 1.1 等墙钟（60 s 已完成；300 s 需重跑）

```powershell
cd "C:\Users\ice_tea\Desktop\桌面文件夹\路径规划\msgrp"

# 60 秒，60 零件（已完成，保留命令便于复现）
python scripts\study_baselines.py --instance data\one_pass_60.json --regime no_home `
  --evals 1000000 --time-limit 60 --seeds 0 1 2 3 4 5 6 7 8 9 --only V2 SA `
  --sa-schedule-evals 1800 `
  --out results\baselines\equal_time_sched\one_pass_60_60s

# 300 秒，60 零件（SA 实际约 1700 evals，降温步数按 1700 设）
python scripts\study_baselines.py --instance data\one_pass_60.json --regime no_home `
  --evals 1000000 --time-limit 300 --seeds 0 1 2 3 4 5 6 7 8 9 --only V2 SA `
  --sa-schedule-evals 1700 `
  --out results\baselines\equal_time_sched\one_pass_60_300s_cal
```

30 / 100 零件同理替换 `--instance`，`schedule_evals` 参考：

| 实例 | 60 s | 300 s |
|---|---:|---:|
| 30 / K=3 | 2000 | 10000 |
| 100 / K=10 | 600 | 3000 |

每个实例每个时限约 20–50 min（2 臂 × 10 seeds × 时限）。

### 1.2 168 零件扩展性（已完成）

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\run_main_baselines.ps1 `
  -Instance large_168 -Evals 2000 -Seeds 0,1,2 -Arms V2,SA -OutRoot results/baselines/scaling
```

- 结果：V2 13080.8 vs SA 20395.7（+55.9%），V2 87 s vs SA 505 s。
- 无需重跑；输出在 `results/baselines/scaling/large_168/summary.md`。

### 1.3 E2c 接缝消融（多布局，推荐）

`boundary_stitched` 是确定性的：只换搜索种子会得到完全相同的结果。接缝消融的方差
应来自**不同的零件布局**，所以先生成 10 个 60 零件实例，再逐个跑 S0–S5：

```powershell
# 生成 10 个布局（只改 config 的 seed 与 name）
python scripts\generate_instance_variants.py --config configs\instance_one_pass_60.json `
  --out-dir data\instances_one_pass_60 --seeds 0 1 2 3 4 5 6 7 8 9 --prefix layout

# 对 10 个实例跑 S0–S5，预算 300，自动汇总
python scripts\study_seam_steps_multi.py --instance-dir data\instances_one_pass_60 `
  --evals 300 --out results\seam_steps_instances
```

- 预计 10–20 min（每个实例约 1 min）
- 输出：`results/seam_steps_instances/summary.md`
- 说明：每个实例的 S0–S5 都跑一遍；汇总表给均值/标准差、接缝占比、实际/可实现比、
  端点变动，以及相对 S0 的总成本/接缝改进。
- 如果只想快速冒烟：先生成 2 个布局到临时目录，再对该目录跑 `--evals 50`，约 1–2 min。
  注意 `--instance-dir` 模式下 `--seeds` 会被忽略，跑的是目录里的全部 `*.json`。

## 2. 可选补跑（不影响主结论）

如果时间允许，只差一个 300 s 点：

1. `results/baselines/equal_time_sched/one_pass_60_300s_cal/summary.md`

60 s 等墙钟与 168 的结果已经够支撑“anytime + 优势随 K 增大”的主线；
300 s 只是把时间曲线补完整。不做也可以写，但 300 s 那一格先留空。

## 3. 暂缓（等结果回来再决定）

- **E4 敏感性**：聚类种子 / 布局密度 / 组容量 / 预算，需要网格运行器。
- **E5 精确最优**：n≤10 暴力、n=30 MIP/CP-SAT。
- **强下界**：assignment relaxation / 1-tree / Lagrangian。

## 4. 旧结果的处理

- `results/baselines/equal_time/one_pass_60_60s` 与 `..._300s` 保留作“反例”，不要写进论文；
  新结果写到 `equal_time_sched/`，避免覆盖。
- `results/baselines/v2_no_stop/one_pass_30_k3` 可以写进论文的“小 K 边界”讨论。
