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
SA        7313.2    6958.7    7237.3   257.7   1803  60.03  905.4%  +67.7%  10
V2        4361.4    4223.9    4321.6   114.1   5406  60.01  521.6%       -  10
```

- **SA vs V2**：均值差 -2951.9，0胜/0平/10负，Wilcoxon p = 0.00195
