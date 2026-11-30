# 文献迁移算法对比（60 / 100 零件）

- 口径：`no_home`；`cluster_blocks`（seed 0）；`euclidean`；预算 2,000 evals
- 成本：`exact_cost`（真实目标）
- 参数：各实现默认值，未针对实例调参
- 选择理由与迁移差异：[`docs/literature_baselines.md`](../../docs/literature_baselines.md)

## 60 零件 / 2k / 10 seeds

| 算法 | 均值 | 最好 | 标准差 | 相对 V2 | 胜/平/负 | p |
|---|---:|---:|---:|---:|---:|---:|
| V2（BOIS） | **4533.9** | 4308.3 | 97.3 | — | — | — |
| VRDABC | 5452.1 | 4882.3 | 260.9 | +20.25% | 0/0/10 | 0.00195 |
| AEDGA | 5947.8 | 5457.6 | 304.8 | +31.19% | 0/0/10 | 0.00195 |
| HGA | 6042.7 | 5547.1 | 252.8 | +33.28% | 0/0/10 | 0.00195 |
| DUTTA | 6718.3 | 6396.2 | 177.6 | +48.18% | 0/0/10 | 0.00195 |
| TONG | 6928.3 | 6335.1 | 479.4 | +52.81% | 0/0/10 | 0.00195 |

## 100 零件 / 2k / 5 seeds

| 算法 | 均值 | 最好 | 标准差 | 相对 V2 | 胜/平/负 | p |
|---|---:|---:|---:|---:|---:|---:|
| V2（BOIS） | **9884.0** | 9737.6 | 87.3 | — | — | — |
| VRDABC | 12353.1 | 12315.1 | 25.8 | +24.98% | 0/0/5 | n/a |
| HGA | 13886.1 | 13391.0 | 368.3 | +40.49% | 0/0/5 | n/a |
| DUTTA | 14259.4 | 13303.5 | 640.3 | +44.27% | 0/0/5 | n/a |
| AEDGA | 14266.0 | 13326.0 | 579.2 | +44.33% | 0/0/5 | n/a |
| TONG | 16424.8 | 15824.5 | 571.7 | +66.18% | 0/0/5 | n/a |

## 读法

1. **VRDABC 是五篇里迁移后最强的**，但仍比 V2 差 20–25%；其余差 31–66%。
2. 这不是“文献算法本身弱”：它们原问题（多车场 mTSP / 多趟调度）与 one-pass 多吸盘
   抓取不同，且这里没有做实例级调参。这张表回答的是“原样迁移是否够用”，答案是不够。
3. V2 在 60 零件上 10/10 全胜；100 零件只有 5 个种子，p 值不适用，只能报描述统计。
4. 若审稿人要求“调参后的强基线”，应对每个文献算法单独做验证集调参，
   并固定参数后在测试种子上重跑；当前结果不能替代那项工作。

## 复现

```powershell
$env:PYTHONPATH = "src"; $env:PYTHONIOENCODING = "utf-8"

# 60 零件，10 seeds
python scripts\study_baselines.py --instance data\one_pass_60.json --regime no_home `
  --evals 2000 --seeds 0 1 2 3 4 5 6 7 8 9 `
  --only DUTTA TONG HGA VRDABC AEDGA V2 --out results\literature\one_pass_60
python scripts\merge_baseline_arms.py --dir results\literature\one_pass_60

# 100 零件，5 seeds
python scripts\study_baselines.py --instance data\one_pass_100_k10.json --regime no_home `
  --evals 2000 --seeds 0 1 2 3 4 `
  --only DUTTA TONG HGA VRDABC AEDGA V2 --out results\literature\one_pass_100_k10
python scripts\merge_baseline_arms.py --dir results\literature\one_pass_100_k10
```
