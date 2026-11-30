# 基础启发式 vs 块序种群

- instance: `C:\Users\ice_tea\Desktop\桌面文件夹\路径规划\msgrp\data\one_pass_60.json`
- regime: `no_home`
- clusterer: `{'name': 'cluster_blocks', 'params': {'seed': 0}}`

所有臂都只搜索零件排列；轮次由聚类器切分，吸盘由阶段 ③ 精确分配。

## budget = 2000

```
budget = 2000
arm         mean      best    median     std  evals   t(s)     gap  vs_ref  ok
------------------------------------------------------------------------------
V2        4533.9    4308.3    4540.3    97.3   2000  35.28  546.1%       -  10
```

