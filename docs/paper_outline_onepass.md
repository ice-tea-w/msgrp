# 论文工作稿：one-pass 多吸盘抓取的接缝感知块序种群搜索

> 状态：Intro / Method / Results 初稿 + 11 张可入稿图；待 Related Work、Discussion 与 300 s 等墙钟。
> 范围：只写 one-pass（`no_home`）；`per_round` / `continuous` 只作为背景与精确性对照。
> 主贡献：算法（接缝感知编码 + 块序种群）；“真实解嵌入评价”作为实现原则，不作为标题主张。

## 1. 标题与一句话主张

**中文**：面向一次性抓取的多吸盘路径规划：接缝感知的块序种群搜索

**English**: *Seam-Aware Block-Order Population Search for One-Pass Multi-Suction Gripper Routing*

**主张**：one-pass 多吸盘抓取的真实目标与三阶段分解目标之差，恰好等于片段之间的接缝；
把“块序 + 首尾端点”显式作为搜索空间，并用块序种群并行搜索，能在**低预算**与**较大 K**
上显著优于排列型元启发式，并在**单位算力质量（anytime）**上占优。

**最重要的实验发现**：V2 相对 SA 的优势随 K 增大——2k 预算下 K=3/5/10/14 分别为
+0.7% / +8.5% / +20.8% / **+55.9%**；K=3 且预算 5k 时 SA 反而更好。论文应围绕
“结构越强（K 越大）、算力越紧，接缝搜索越值钱”来组织，而不是宣称全面 SOTA。

## 2. 三条贡献

1. **问题与理论**：one-pass MSGRP 形式化；接缝恒等式；整体反向对称；单吸盘 `per_round`
   退化为 TSP，给出 NP-hard 结论。
2. **算法**：接缝感知的块序编码（块序枚举 + 端点窗口 + 联合接缝枚举）＋ 块序岛种群
   （方向解析 DP、自适应规模）。
3. **实验**：30/60/100/168 零件、10 seeds、与 GA/ACO/ABC/SA 及强基线对比，含消融、
   扩展性与敏感性。

## 3. 章节骨架

### 1 Introduction
> 初稿已完成：[intro_draft.md](intro_draft.md)。
- 工业场景：散乱零件、一次性吸起、无复位点；为什么“顺序 × 吸盘分配”耦合。
- 现有方法：cluster-first route-second / 排列型元启发式；它们把吸盘分配放在评价内部，
  搜索看不到接缝。
- 三条贡献 + 主要结果预览（E1 数字）。

### 2 Related Work
三条线，最后落到一张 10–15 行特征对比表（问题、容量、吸盘分配、接缝、精确子问题）：
1. clustered VRP / mTSP（Dutta 2025、Tong 2025、HGA）；
2. 机器人多吸盘 / 抓取序列（gripper sequencing、pick-and-place）；
3. 分解 + 精确子问题（route-first cluster-second、exact assignment）。

### 3 Problem Formulation
- 符号：零件 `P`、吸盘 `S`、吸盘组 `G`、TCP 耦合 `X_ij = T_i ∘ O_j^{-1}`。
- one-pass 口径：`n_parts <= n_cups`，片段 ↔ 组双射，两端自由。
- 目标：`Z = Σ internal + Σ connection`；接缝恒等式；整体反向对称。
- 复杂度：单吸盘 `per_round` 退化为 TSP → NP-hard；固定划分/顺序下阶段 3 多项式。
- **边界**：阶段 3 的“精确”只对片段内部成本；`no_home` 下接缝依赖组映射，不是全局精确。

### 4 Method
> 初稿已完成：[method_draft.md](method_draft.md)（含图 1–4 引用）。
- 4.1 精确阶段 3：位掩码 DP（`O(n m 2^m)`）+ 匈牙利（`O(K^3)`）。
- 4.2 接缝感知编码：块序 π、块内序、首尾端点；`no_home` 下 |Π| = (K-1)!/2（固定首块）
  或 K!/2（v2 全序）。
- 4.3 `boundary_stitched`：块内 NN + or-opt；块序枚举（K≤6 精确）；首尾窗口邻域；
  每次动作都用精确目标评估。
- 4.4 `block_islands` / `v2`：岛 = 块序，个体 = 层内序；方向解析 DP；自适应规模
  （equal / racing / halving）；v2 的 UCB / SH / 交叉作为消融。
- 4.5 复杂度与参数：K≤7 全枚举，K>7 采样；m≤62；预算记账。

### 5 Experimental Design
- 实例：`one_pass_30_k3`、`one_pass_60`、`one_pass_100_k10`（168 作为扩展性）。
- 基线：GA、ACO_flat、ABC、SA、NN、insertion；强基线 LKH/OR-Tools 或 n=30 MIP。
- 预算：2k/5k 评估；60/300 s 等墙钟。
- 调参：种子 100–102 调参，0–9 测试；参数冻结。
- 指标：mean/best/median/std、evals、wall-clock、evals/s、相对改进、Wilcoxon p、
  胜/平/负；gap 只作为“有效下界”报告，不称 optimality gap。
- 统计：10 seeds、配对 Wilcoxon、Holm 校正、95% bootstrap CI。

### 6 Results
- 6.1 主对比（E1）：表 + 收敛曲线；重点是相对强基线的效应量。
- 6.2 消融（E2）：接缝 S0–S4；种群 π/方向/sizing/交叉；固定序列分配器对照。
- 6.3 扩展性（E3）：N/K vs 时间/质量；K≤7 与 K>7 的分界。
- 6.4 敏感性（E4）：聚类种子、布局密度、组容量、预算。
- 6.5 案例（E5）：60 零件轨迹图 + 接缝高亮；legacy_30 复现。

### 7 Discussion / Limitations
- K≤7 全枚举、K>7 采样；m≤62；168 零件只跑到 2k/3 seeds，尚未做预算-时间曲线。
- `no_home` 下阶段 3 只对内部成本精确；下界松（MST 放松）。
- 欧氏代价、无碰撞/可达性、合成实例、无真机。
- 与 clustered VRP/mTSP 的关系：不是新的组合问题，而是“接缝可搜索”的结构性观察。

### 8 Conclusion

## 4. 实验矩阵与状态

| 组 | 内容 | 状态 |
|---|---|---|
| E2a | 固定序列分配器对照（legacy_30 / per_round） | 已完成：DP+HU 0/11 被反超；均值 +380.2（贪心局部）、+170.0（贪心组） |
| E2b | 固定序列分配器对照（one_pass_60 / no_home） | 已完成：0/13 被反超；均值 +1315.1 / +637.4 / +2015.5 |
| E1 | 30/60/100 零件、10 seeds、2k/5k、GA/ACO/ABC/SA/V2 | 已完成；30/5k 上 SA 显著更好（−10.66%），60/5k、100/5k 基本打平（+0.87%、+1.99%） |
| E1b | V2 关早停（30/5k） | 已完成：2453.8（5000 evals），仍比 SA 的 2225.8 差 10.2%；30 零件为小 K 边界案例 |
| E1c | 等墙钟 60/300 s（V2 vs SA） | 60 s 已完成：V2 4423.8 vs SA 5255.3（V2 10/10 胜）；300 s 待用 `--sa-schedule-evals 1700` 重跑 |
| E1d | 168 零件 / K=14（V2 vs SA，2k，3 seeds） | 已完成：13080.8 vs 20395.7（+55.9%），87 s vs 505 s |
| E2c | 接缝 S0–S5、种群开关，多布局 10 实例 | 已完成：10 layouts × S0–S5 / 300 evals；S2 +15.9%，S5 +19.6%（图 `fig06_ablation`） |
| E3 | 30/60/100/168 × K=3/5/10/14 扩展性 | 168 / K=14 / 2k 已完成；其余预算与时间曲线待跑 |
| E6 | 五篇文献算法迁移（DUTTA/TONG/HGA/VRDABC/AEDGA） | 60/2k/10 seeds、100/2k/5 seeds 已完成；见 `results/literature/REPORT.md` |
| E4 | 聚类种子、布局密度、组容量、预算 | 待跑 |
| E5 | 小规模精确最优（n≤10 暴力，n=30 MIP） | 待跑 |

## 5. 图表清单

1. 问题示意：零件、吸盘组、TCP 耦合 `X_ij`。
2. 接缝分解：片段内部 vs 接缝项（用一条真实轨迹标注）。
3. 算法流程：精确阶段 3 → 接缝编码 → 块序枚举/岛种群。
4. 收敛曲线：cost vs evals（5 个基线 + V2）。
5. 箱线图：逐实例 / 逐预算。
6. 消融柱状图：S0–S4 + 种群开关。
7. 扩展性：N/K vs wall-clock / quality。
8. 案例：60 零件 TCP 轨迹 + 接缝高亮。

## 6. 写作待办

- [x] E1 数字回填第 6.1 节；相对 GA/ABC/ACO 效应量大，但相对 SA 在 5k 基本打平
      （30/5k 甚至显著更差），主张已改为“低预算 + 较大 K + 单位算力质量”。
- [x] E1b 修 V2 早停（30/5k）：2453.8，仍不如 SA；30 零件按边界案例处理。
- [x] E1c 60 s 等墙钟：V2 4423.8 vs SA 5255.3（10/10 胜）。
- [ ] E1c 300 s 等墙钟：用 `--sa-schedule-evals 1700` 重跑后再写。
- [x] E2c 接缝消融：10 个布局已完成；表 4 与 `fig06_ablation` 已回填。
- [x] 五篇文献算法迁移 + 60/100 零件 2k 对比（表 5；见 `results/literature/REPORT.md`）。
- [x] Method 初稿：[method_draft.md](method_draft.md)。
- [x] Introduction 初稿：[intro_draft.md](intro_draft.md)。
- [x] 可入稿图整理到 `results/paper_ready/`（11 张，`figures.tex` 可直接 `\input`）。
- [ ] 强下界或小规模精确最优；决定 gap 的表述。
- [ ] 公式与符号表；NP-hard 证明；`no_home_mst` 有效性证明。
- [ ] 图表统一风格（300 dpi / 矢量），从 JSON 自动生成。
- [ ] 复现附录：命令、种子、硬件、版本；git init；清理 `_tmp_*` 与 `debug.log`。
