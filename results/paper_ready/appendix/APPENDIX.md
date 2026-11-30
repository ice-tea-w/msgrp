# 补充对比图（appendix）

这组图用**不同的图表类型**展示同一批对比，避免正文里全是柱状/折线。
数据来自主基线与文献迁移算法的合并结果；caption 可直接用于附录。

| 文件 | 类型 | 内容 |
|---|---|---|
| `fig14_radar_baselines` | radar | 5 个基础算法在 6 个场景（30/60/100 × 2k/5k）下的相对表现；每轴 `100 × best/cost`，100 = 该场景最好，越外圈越好 |
| `fig15_heatmap_gap` | heatmap | 各算法相对 BOIS 的成本差（%）；绿色 = 比 BOIS 好 |
| `fig16_bump_budget` | bump/rank | 预算从 2k 加到 5k 时排名变化；30 零件上 SA 反超 BOIS |
| `fig17_bubble_tradeoff` | bubble | 成本 vs 墙钟；气泡大小 = K；BOIS 在左下（又快又低） |
| `fig18_literature_dumbbell` | dumbbell | 五篇文献算法在 60 / 100 零件上相对 BOIS 的差距 |
| `fig19_all_algorithms_composite` | 2×2 复合 | 一张图里同时放 10 个算法：gap bar+dot / violin / bubble / heatmap |

## 使用

```latex
\graphicspath{{results/paper_ready/appendix/}}
\input{results/paper_ready/appendix/figures_appendix.tex}
```

正文空间不够时，建议只保留 `fig14`（radar）和 `fig18`（dumbbell），其余放在线补充材料。
如果只允许一张补充图，用 `fig19_all_algorithms_composite`：它把 10 个算法放进四个不同图表里
（bar+dot / violin / bubble / heatmap）。
