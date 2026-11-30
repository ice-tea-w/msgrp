# block_islands vs block_islands_v2

- instance: `data/one_pass_60.json`
- regime: `no_home`
- clusterer: `{'name': 'cluster_blocks', 'params': {'seed': 0}}`

## budget = 5000

```
budget = 5000
arm                         mean      best     std  internal     seam  evals   t(s)     gap  isl  gen  ok
---------------------------------------------------------------------------------------------------------
A1_default                4531.6    4239.1   150.1    4069.0    462.5   5000  42.14  542.1%   12  140   5
B4_v2_top12_racing        4347.0    4213.3    98.2    4052.6    294.4   5000  40.37  523.0%   12  137   5
```
