# block_islands vs block_islands_v2

- instance: `data/one_pass_60.json`
- regime: `no_home`
- clusterer: `{'name': 'cluster_blocks', 'params': {'seed': 0}}`

## budget = 400

```
budget = 400
arm                         mean      best     std  internal     seam  evals   t(s)     gap  isl  gen  ok
---------------------------------------------------------------------------------------------------------
B7_v2_full_sh             5173.2    5057.3    82.9    4400.7    772.6    400   3.04  627.7%   60    5   3
B8_v2_full_sh_x           5063.6    4932.2   109.9    4414.1    649.4    400   3.10  612.0%   60    5   3
```

## budget = 2000

```
budget = 2000
arm                         mean      best     std  internal     seam  evals   t(s)     gap  isl  gen  ok
---------------------------------------------------------------------------------------------------------
B7_v2_full_sh             4649.9    4571.3    59.2    4131.0    518.9   2000  14.36  566.5%   60    8   3
B8_v2_full_sh_x           4685.6    4632.6    38.2    4150.6    534.9   2000  14.90  571.6%   60    9   3
```

## budget = 5000

```
budget = 5000
arm                         mean      best     std  internal     seam  evals   t(s)     gap  isl  gen  ok
---------------------------------------------------------------------------------------------------------
B7_v2_full_sh             4500.2    4378.8   105.2    4108.6    391.6   5000  35.46  545.0%   60   29   3
B8_v2_full_sh_x           4619.1    4458.4   114.0    4314.2    304.9   5000  36.87  549.3%   60   30   3
```
