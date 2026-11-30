# 基础启发式 vs 块序种群

- instance: `C:\Users\ice_tea\Desktop\桌面文件夹\路径规划\msgrp\data\large_168.json`
- regime: `no_home`
- clusterer: `{'name': 'cluster_blocks', 'params': {'seed': 0}}`

所有臂都只搜索零件排列；轮次由聚类器切分，吸盘由阶段 ③ 精确分配。

## budget = 2000

```
budget = 2000
arm         mean      best    median     std  evals   t(s)     gap  vs_ref  ok
------------------------------------------------------------------------------
SA       20395.7   17657.9   19856.1  2485.1   2000 504.57  695.3%       -   3
```

