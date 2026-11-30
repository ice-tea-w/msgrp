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
ACO       6867.0    6440.1    6904.1   273.5   1984 183.37  793.7%       -  10
```


## budget = 5000

```
budget = 5000
arm         mean      best    median     std  evals   t(s)     gap  vs_ref  ok
------------------------------------------------------------------------------
ACO       6603.8    6116.0    6499.2   385.7   3395 124.17  768.3%       -  10
```

