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
SA        7107.9    6881.2    7100.0   117.0   8004 300.05  878.4%  +63.2%  10
V2        4356.6    4223.9    4321.6   108.5   5247 300.06  520.9%       -  10
```

- **SA vs V2**：均值差 -2751.3，0胜/0平/10负，Wilcoxon p = 0.00195
