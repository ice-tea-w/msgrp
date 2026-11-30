# 基础启发式 vs 块序种群

- instance: `data\one_pass_60.json`
- regime: `no_home`
- clusterer: `{'name': 'cluster_blocks', 'params': {'seed': 0}}`

所有臂都只搜索零件排列；轮次由聚类器切分，吸盘由阶段 ③ 精确分配。

## budget = 1000000

```
budget = 1000000
arm         mean      best    median     std  evals   t(s)     gap  vs_ref  ok
------------------------------------------------------------------------------
SA        6915.8    6378.1    6905.3   238.0   1710 300.19  832.2%  +58.8%  10
V2        4355.4    4223.9    4321.6   114.1   5542 300.07  520.7%       -  10
```

- **SA vs V2**：均值差 -2560.4，0胜/0平/10负，Wilcoxon p = 0.00195
