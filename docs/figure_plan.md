# 论文图规划（one-pass / BOIS）

> 目标：T-ASE / RA-L 类期刊；正文 7–8 张图，附录 3–4 张。
> 现有图在 `results/paper/`；**可入稿副本已整理到 `results/paper_ready/`**
> （见其 `MANIFEST.md` 与 `figures.tex`）。

## 0. 当前状态（2026-11-17）

- **11 张可入稿图已完成**（含 CD），见 `results/paper_ready/MANIFEST.md` 与 `figures.tex`：
  问题、接缝、管线、搜索空间、收敛、消融、案例、箱线、CD、运行时、K 趋势。
- CD 图已按 Nemenyi 规则重画（2k/5k），横条表示“不显著组”。
- 300 s 等墙钟仍是可选项；不影响正文图。

下面的“现有图审计”保留为 2026-11-11 的历史记录，其中“缺失/待修”的描述已经过时。

## 1. 历史审计（2026-11-11，已过时）

| 文件 | 内容 | 状态 | 问题 |
|---|---|---|---|
| `fig1_convergence.pdf/png` | 收敛曲线（10 臂） | **已完成** | 2k / 10 seeds；BOIS + 4 基础 + 5 文献，数据在 `convergence_k10_all.json` |
| `fig2_box_5000` | 5k 下 10 seeds 箱线图（K=10） | 可用 | 只有 K=10 / 5k 一个切面；标签用 BOIS，与正文 V2 不统一 |
| `fig3_cd_5000` | Friedman/Nemenyi“CD 图” | **需修/需删** | 代码把每个算法的线都拉到最右端，没有画“不显著组”的横条；caption 却声称“connected by a bar are not significantly different” |
| `fig4_runtime_5000` | 5k 下墙钟（log 轴，K=10） | 可用 | 只有 K=10；没有 K 扫描/扩展性 |
| `fig5_instance` | 100 零件 BOIS 轨迹 | **已修** | 已改为 `no_home` 连续链，不再画 home 边，并标注接缝 |
| `fig7_seam_concept` | 60 零件接缝分解（零件空间 + TCP 空间） | **新增** | 双面板；接缝数值见 CSV，正文只标总接缝 |
| `fig6_architecture` | 评测/搜索管线 | 可用 | 只画管线，没有画“块序 π / 岛 / 内层序”的搜索空间 |
| `fig_k_trend` | K 趋势（绝对 + 相对） | **完成** | 还没放进 `figures.tex` |

## 2. 建议的正文图（按叙事顺序）

| # | 图 | 要传达的信息 | 数据/脚本 | 状态 | 优先级 |
|---|---|---|---|---|---|
| 1 | 问题与 TCP 耦合 | 同一零件用不同吸盘抓取 → 不同 TCP 位姿 `X_ij = T_i O_j^{-1}`；顺序与分配耦合 | `fig01_problem_coupling`（`paper_narrative_figures.py`） | **完成** | **P0** |
| 2 | 接缝恒等式 + 案例 | 真实目标 = 片段内部 + 接缝；分解间隙恰为接缝；端点 `H/T` 与接缝段可标注 | `fig7_seam_concept.pdf/png`（由 `paper_figures.py --fig seam` 生成） | **完成** | **P0** |
| 3 | 方法流程图 + 搜索空间 | 顶层流程图（含 budget 判定/回环）；底部 M1–M3 展开 TCP/块序方向/精确分配；岛 = 块序 π | `fig03_method_flowchart` + `fig04_search_space` | **完成** | **P0** |
| 4 | 收敛/anytime | V2 在低预算先降下来；SA 后程追上；支撑“单位算力质量” | `fig05_convergence`（`collect_convergence.py` + `paper_figures.py --fig convergence`） | **完成**（2k/10 seeds） | **P0** |
| 5 | K 趋势 | 2k 下 K=3/5/10/14 为 +0.7/+8.5/+20.8/+55.9%；5k 下 K=3 反转 | `results/baselines/fig_k_trend` | 完成 | **P0** |
| 6 | 统计：箱线 + CD | 分布、离群种子、显著性；替代“只看均值” | `fig2_box` + 修好的 `fig3_cd`（`fig11_cd_5000`） | **完成** | P1 |
| 7 | 消融：S0–S5 + 种群 | 端点穷举是主贡献；π/方向/sizing 的作用 | `fig06_ablation`（E2c 10 layouts）+ `results/islands_v2` | **完成**（消融图；种群组件仍用表/文） | **P0** |
| 8 | 扩展性/运行时 | 5–10× 单次评估成本优势；K=3/5/10/14 的墙钟 | 扩展 `fig4_runtime` 到多实例；K 趋势左图已有成本 | 部分有 | P1 |

## 3. 现有图的具体修法

### 3.1 `fig5_instance`：已改成 no_home 的连续链

`fig_instance()` 原先对每个 round 画 `home → pts → home`，在 `no_home` 下多画了 2×K 条
不存在的边。现已改成：`round1 pts → round2 pts → … → roundK pts` 一条连续链，
接缝段用粗虚线 + 成本标注，不再画 home。60 零件的接缝概念图另见 `fig7_seam_concept`。

### 3.2 `fig3_cd`：已修

`_cd_diagram()` 现在按 Nemenyi 规则计算“极大的连续不显著组”，在轴上方画横条；
2k/5k 都已重画，分别收为 `fig12_cd_2000`（附录）与 `fig11_cd_5000`（正文候选）。
caption 已明确“同一横条跨越的算法在 5% 水平不显著不同”。

### 3.3 `fig1_convergence`：先采数据

**已完成**：`convergence_k10_all.json` 与 10 臂 `fig1_convergence.pdf/png` 已生成
（2k / 10 seeds；BOIS + 4 基础 + 5 文献），并作为 `fig05_convergence` 收入
`paper_ready`。若要把曲线画到 5k，重跑：

```powershell
python scripts\collect_convergence.py --instance data\one_pass_100_k10.json `
  --evals 2000 --seeds 0 1 2 3 4 5 6 7 8 9 `
  --out results\paper\convergence_k10.json
python scripts\paper_figures.py --fig convergence
```

- 5 个臂 × 10 seeds × 2,000 evals，约 1.5–2 h；想画到 5k 就改成 `--evals 5000`，
  时间约 4–6 h。
- 收敛图建议画 mean + min–max 包络；如果只画 2 个种子，包络没有意义。

### 3.4 `fig2_box` / `fig4_runtime`：至少补 2k 或 K=5

现在两张都只看 K=10 / 5k。审稿人会说“只在一个实例上做统计”。
最低成本的做法：把 2k 也画出来（双面板），或把 K=5 的箱线图放附录。
运行时图则建议扩成 K=3/5/10/14 的墙钟（log 轴），与 K 趋势图互补。

### 3.5 命名统一

图里用 **BOIS (ours)**，正文/Results 初稿用 **V2**。投稿前必须统一：
建议正文首次出现写 “BOIS (block-order island search, denoted V2 in experiments)”，
之后统一用 BOIS；或者全部改回 V2。不要在图和正文之间来回切换。

## 4. 附录/备用图

- **多样化对比图**：radar / heatmap / bump / bubble / dumbbell + 2×2 composite，已放在
  `results/paper_ready/appendix/`（`fig14`–`fig19`）。
- 30/60/100 三个实例的逐实例箱线图（现在只有 K=10）。
- 2k 下的 CD 图（如果保留 CD）。
- 敏感性热图：聚类种子 × 布局密度 / 组容量 × 预算（E4，待跑）。
- 固定序列分配器对照的柱状图（表 3 已够，图可选）。
- S0–S5 的逐步骤零件图（`results/seam_steps/S*_parts.png`）可作为附录示意，
  但正文只保留汇总图。

## 5. 页面预算

- **RA-L（6 页）**：图 1（问题+耦合）、图 2（接缝+案例）、图 3（搜索空间+管线）、
  图 4（收敛）、图 5（K 趋势）、图 6（消融）。统计表放正文，箱线/CD 放附录。
- **T-ASE（8–10 页）**：上述 6 张 + 箱线/CD + 运行时/扩展性；案例图可独立。

## 6. 优先级

1. **已完成**：问题（fig01）、接缝（fig02）、管线（fig03）、搜索空间（fig04）、
   收敛（fig05）、消融（fig06）、案例（fig07）、箱线（fig08）、运行时（fig09）、
   K 趋势（fig10）。
2. **P1**：2k 箱线 → K 扫描运行时。
3. **P2**：敏感性、逐实例箱线、分配器柱状图。
