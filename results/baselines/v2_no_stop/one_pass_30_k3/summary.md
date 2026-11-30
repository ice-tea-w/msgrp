# 基础启发式 vs 块序种群

- instance: `data\one_pass_30_k3.json`
- regime: `no_home`
- clusterer: `{'name': 'cluster_blocks', 'params': {'seed': 0}}`

所有臂都只搜索零件排列；轮次由聚类器切分，吸盘由阶段 ③ 精确分配。

## budget = 5000

```
budget = 5000
arm         mean      best    median     std  evals   t(s)     gap  vs_ref  ok
------------------------------------------------------------------------------
V2        2453.8    2410.6    2448.6    24.9   5000 117.49  246.2%       -  10
```

