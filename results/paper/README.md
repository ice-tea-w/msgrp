# IEEE 论文图（T-ASE / RA-L）

> **可入稿图已整理到 [`results/paper_ready/`](../paper_ready/)：**
> 见 [MANIFEST.md](../paper_ready/MANIFEST.md) 与 [figures.tex](../paper_ready/figures.tex)。
> 补充对比图（radar/heatmap/bump/bubble/dumbbell）在
> [`paper_ready/appendix/`](../paper_ready/appendix/)。
> 本目录保留生成脚本与全部中间图。

生成脚本：[`scripts/paper_figures.py`](../../scripts/paper_figures.py)；
曲线数据采集：[`scripts/collect_convergence.py`](../../scripts/collect_convergence.py)。

## 图清单

| 文件 | 内容 | 数据来源 | 版式 |
|---|---|---|---|
| `fig1_convergence.pdf/png` | 收敛曲线（10 臂：BOIS + 4 基础 + 5 文献；均值 + 包络） | `results/paper/convergence_k10_all.json` | 双栏 7.16 in |
| `fig2_box_5000.pdf/png` | 5,000 次评估下 10 个种子的箱线图 | `results/baselines/one_pass_100_k10/combined.json` | 单栏 |
| `fig3_cd_5000.pdf/png` | Friedman + Nemenyi 临界差异图（**已修**，含 clique 横条） | 同上 | 单栏 |
| `fig4_runtime_5000.pdf/png` | 等评估次数下的墙钟时间（log 轴） | 同上 | 单栏 |
| `fig5_instance.pdf/png` | 100 零件 / K=10 的 **no_home 连续 TCP 轨线**（不混画零件空间） | `data/one_pass_100_k10.json` + `results/v2_8x5_2k.solution.json` | 单栏 |
| `fig7_seam_concept.pdf/png` | 60 零件 / K=5 的接缝分解（零件空间 + TCP 空间） | `data/one_pass_60.json` + `results/run/search.solution.json` | 双栏 7.16 in |
| `fig_ablation.pdf/png` | 接缝消融 S0–S5（总成本分解 + 端点质量） | `results/seam_steps_instances/study.json` | 双栏 |
| `fig_problem_coupling.pdf/png` | 问题/TCP 耦合示意（叙事图） | 手写 | 双栏 |
| `fig_search_space.pdf/png` | BOIS 搜索空间/岛模型（叙事图） | 手写 | 双栏 |
| `fig6_architecture.tex` | 架构图（TikZ，投稿用） | 手写 | 双栏 7.16 in |
| `fig6_architecture.pdf/png` | 架构图预览（matplotlib，无 LaTeX 时用） | 同 TikZ 内容 | 双栏 |

**状态**：
- `fig3_cd` 已按 Nemenyi 规则重画，横条表示“不显著组”；2k/5k 都已生成。
- `fig5_instance` 已从 `home → parts → home` 改为 `no_home` 连续链，不再画 home 边。
- `fig1_convergence` 已采到 2,000 evals / 10 seeds / 10 臂（BOIS + 4 基础 + 5 文献）；
  5,000 档需重跑 `collect_convergence.py`。

每张图旁边有同名 `.csv`，记录画图用的原始数值。

## 生成

```powershell
cd "C:\Users\ice_tea\Desktop\桌面文件夹\路径规划\msgrp"
$env:PYTHONPATH="src"; $env:PYTHONIOENCODING="utf-8"

# 主对比四张（箱线 / CD / 运行时）+ 实例 + 接缝 + 架构
python scripts/paper_figures.py --fig box cd runtime instance seam architecture --budget 5000

# 收敛图（10 臂；基础 5 臂 + 文献 5 臂，2000 evals × 10 seeds）
python scripts/paper_figures.py --fig convergence --convergence results/paper/convergence_k10_all.json --budget 2000

# 全部
python scripts/paper_figures.py --fig all

# 叙事图（问题/TCP 耦合、搜索空间）
python scripts/paper_narrative_figures.py

# 多样化对比图（radar/heatmap/bump/bubble/dumbbell）
python scripts/plot_comparison_gallery.py
```

## TikZ 架构图

当前机器没有 LaTeX（`pdflatex` 不存在），所以 `fig6_architecture.tex` 只生成了源码，
`fig6_architecture.pdf/png` 是内容相同的 matplotlib 预览。编译方式二选一：

1. **Overleaf**：上传 `fig6_architecture.tex`，编译器选 pdfLaTeX，直接下载 PDF；
2. **本地**：安装 MiKTeX / TeX Live 后

   ```powershell
   cd results\paper
   pdflatex fig6_architecture.tex
   ```

TikZ 源使用 Times 字体、0.5 pt 线宽、双栏宽度，和正文风格一致。

## 样式约定

- 字体：Times New Roman + STIX 数学字体；正文 8 pt，图例 7 pt；
- 单栏 3.5 in、双栏 7.16 in；PDF 矢量 + 300 dpi PNG 预览；
- 配色：Okabe–Ito 色盲友好；
- 线宽：坐标轴 0.6 pt、曲线 1.2 pt、网格 0.4 pt；
- PDF 字体以 Type 42 嵌入（`pdf.fonttype=42`），满足 IEEE PDF eXpress。

## 数据口径

- 成本统一为 `exact_cost`（真实目标），`no_home`、`cluster_blocks`（seed 0）、`euclidean`；
- 主对比为 10 个种子（`one_pass_100_k10`），箱线/CD/运行时均基于同一批；
- 收敛图为 **10 臂 × 10 seeds（2000 evals）**：基础 5 臂在
  `convergence_k10.json`，文献 5 臂在 `convergence_k10_{DUTTA,TONG,HGA,VRDABC,AEDGA}.json`，
  合并为 `convergence_k10_all.json`；
- 实例轨迹图使用 `block_islands_v2` 在 K=10 上的一个解（Z≈10399.9）。

## 备注：为什么不用 scienceplots / scikit-posthocs

本机 pip 安装被沙箱临时目录权限拦截，所以脚本内置了 IEEE 样式与
Friedman/Nemenyi CD 计算（`scipy` 已随项目安装），不依赖这两个包。
如果之后想换 `scienceplots` 的 `ieee` 样式，只需在 `use_ieee_style()` 里
`plt.style.use(["science", "ieee"])`，其余代码不变。
