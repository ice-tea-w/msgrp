# 基础启发式 vs 块序种群

- instance: `C:\Users\ice_tea\Desktop\桌面文件夹\路径规划\msgrp\data\one_pass_100_k10.json`
- regime: `no_home`
- clusterer: `{'name': 'cluster_blocks', 'params': {'seed': 0}}`

所有臂都只搜索零件排列；轮次由聚类器切分，吸盘由阶段 ③ 精确分配。

## budget = 2000

```
budget = 2000
arm         mean      best    median     std  evals   t(s)     gap  vs_ref  ok
------------------------------------------------------------------------------
ABC      12929.7   12521.1   12853.1   292.1   2000  63.01  495.6%       -  10
```


## budget = 5000

```
budget = 5000
arm         mean      best    median     std  evals   t(s)     gap  vs_ref  ok
------------------------------------------------------------------------------
ABC      12278.9   11385.8   12366.0   391.7   5000 130.60  466.0%       -  10
```

