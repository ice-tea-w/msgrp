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
SA        5255.3    4948.0    5158.8   315.4   1227  60.03  670.0%  +18.8%  10
V2        4423.8    4265.1    4391.6   122.8   3433  60.02  534.1%       -  10
```

- **SA vs V2**：均值差 -831.4，0胜/0平/10负，Wilcoxon p = 0.00195
