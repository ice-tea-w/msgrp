# 可入稿图（paper_ready）

整理时间：2026-11-17。只收**当前可以直接放进论文**的图。

## 清单

| 文件 | 内容 | 数据来源 | 状态 |
|---|---|---|---|
| `fig01_problem_coupling.pdf/png` | 问题示意：多吸盘工具、TCP 耦合、同一零件用不同吸盘得到不同 TCP | 手写示意 | **可入稿** |
| `fig02_seam_concept.pdf/png/csv` | 60 零件 / K=5 的接缝分解：零件空间 + TCP 空间 | `data/one_pass_60.json` + `results/run/search.solution.json` | **可入稿** |
| `fig03_method_flowchart.pdf/png` | 方法总览：顶层流程图（含 budget 判定/回环）+ 底部 M1–M3 方法细节 | `scripts/plot_method_flowchart.py` | **可入稿** |
| `fig04_search_space.pdf/png` | BOIS 搜索空间：块序 π、内层序 $I_k$、岛模型 | 手写示意 | **可入稿** |
| `fig05_convergence.pdf/png/csv` | K=10 / 2000 evals 的 anytime 曲线（10 臂：BOIS + 4 基础 + 5 文献，10 seeds） | `results/paper/convergence_k10_all.json` | **可入稿**（仅 2k） |
| `fig06_ablation.pdf/png/csv` | 接缝消融 S0–S5：总成本分解 + 端点质量（10 个布局） | `results/seam_steps_instances/study.json` | **可入稿** |
| `fig07_instance.pdf/png/csv` | 100 零件 / K=10 的 no_home 连续 TCP 轨线 | `results/v2_8x5_2k.solution.json` | **可入稿**（案例图） |
| `fig08_box_5000.pdf/png/csv` | K=10 / 5k / 10 seeds 的箱线图 | `results/baselines/one_pass_100_k10/combined.json` | **可入稿**（仅一个实例） |
| `fig11_cd_5000.pdf/png/csv` | Nemenyi CD 图（5k，5 算法，10 seeds） | 同上 | **可入稿** |
| `fig12_cd_2000.pdf/png/csv` | Nemenyi CD 图（2k，附录用） | 同上 | 附录/备用 |
| `fig13_literature.pdf/png/csv` | 五篇文献迁移算法对比（60/100 零件，2k） | `results/literature/*/combined.json` | 附录/备用 |
| `fig09_runtime_5000.pdf/png/csv` | K=10 / 5k 的墙钟（log 轴） | 同上 | **可入稿**（仅一个实例） |
| `fig10_k_trend.pdf/png/csv` | K=3/5/10/14 的绝对成本与相对差（BOIS vs SA） | 30/60/100/168 合并结果 | **可入稿**（IEEE 样式） |

## 推荐正文顺序

1. `fig01_problem_coupling` —— 问题与 TCP 耦合
2. `fig02_seam_concept` —— 接缝恒等式
3. `fig03_method_flowchart` —— 流程图 + M1–M3 方法细节
4. `fig04_search_space` —— 搜索空间/岛模型
5. `fig05_convergence` —— anytime 曲线
6. `fig06_ablation` —— 接缝消融
7. `fig07_instance` —— 100 零件案例
8. `fig08_box_5000` —— 统计分布
8b. `fig11_cd_5000` —— Nemenyi CD（可与箱线合并成双面板）
9. `fig09_runtime_5000` —— 运行时
10. `fig10_k_trend` —— K 趋势
11. `fig12_cd_2000` —— 2k CD（附录）
12. `fig13_literature` —— 文献迁移算法对比（附录）

RA-L 6 页版可只留 1/2/3/5/6/10，把 4/7/8/9 放附录；T-ASE 版可以全放。

## 未收录

- **旧版 `fig3_cd_5000`（已修复）**：之前的版本没有画 clique；现在 `fig11_cd_5000`
  已按 Nemenyi 规则重画，旧文件仅保留作历史。
- **`results/seams_one_pass_60.png`**：旧版文档风格，已被 `fig02_seam_concept` 取代。
- **`results/seam_steps/S*_parts.png`**：单步诊断图，放附录而不是正文。

## 使用

```latex
\graphicspath{{results/paper_ready/}}
\input{results/paper_ready/figures.tex}
```

`figures.tex` 已按上面的顺序写好 11 个 `figure`/`figure*` 环境与 caption（2k CD 只放附录，未进主文件）。

## 补充对比图

`results/paper_ready/appendix/` 另有 6 张**不同图表类型**的对比图（radar / heatmap /
bump / bubble / dumbbell / 2×2 composite），见 [appendix/APPENDIX.md](appendix/APPENDIX.md) 与
[appendix/figures_appendix.tex](appendix/figures_appendix.tex)。

## 注意

- `fig05_convergence` 只采到 2,000 evals；想画到 5,000 需重跑
  `collect_convergence.py --evals 5000`（5 臂 × 10 seeds，约 4–6 h）。
- `fig08` / `fig09` 只有 K=10 / 5k 一个切面；审稿人可能要求补 2k 或 K=5。
- `fig03_method_flowchart` 由 `scripts/plot_method_flowchart.py` 生成；`fig03_method_overview`
  是同一内容的三栏静态版本，保留作备选。
- `fig07_instance` 只画 TCP 空间，不混画零件空间（两者差一个吸盘偏移）。
- 正文/图统一用 **BOIS**；`V2` 只是实验脚本里的旧名。
