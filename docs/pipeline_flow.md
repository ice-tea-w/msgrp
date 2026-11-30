# 当前流水线的完整流程图

两张图：

- ![主链路](pipeline_flow.png) —— `docs/pipeline_flow.png`
- ![接缝算法内部](boundary_search_flow.png) —— `docs/boundary_search_flow.png`

重新生成：`python scripts/draw_pipeline_flow.py`

> 含入口层、策略注册表、15 个搜索算法（含 `block_islands_v2` / `aco_flat`）与
> 认证/结果文件的**完整版**见 [`full_flow.md`](full_flow.md)。

下面同时给出 Mermaid 源码（Obsidian / VSCode / GitHub 可直接渲染）。

---

## 1. 主链路：实体生成 → 实例 → 评估器 → 搜索 → 一次评估 → 成本

```mermaid
flowchart TD
    subgraph P1["① 实体生成（data/generators.py）"]
        A["InstanceConfig<br/>n_groups · cup_cols×cup_rows · cup_spacing<br/>part_layout · n_parts · field_size · home · motion · forbidden_rule · seed"]
        B["CUP_LAYOUTS[name]<br/>→ cups + cup_groups<br/>（每组 cup_rows×cup_cols 个吸盘）"]
        C["PART_LAYOUTS[name]<br/>→ parts（抓取位姿 T_i）"]
        D["FORBIDDEN_RULES[name]<br/>→ forbidden 掩码（不可行配对）"]
        E["motion(v,ω,a) + home(X_0)"]
        A --> B & C & D & E
    end

    subgraph P2["② 实例"]
        F["Instance（不可变）<br/>parts · cups · cup_groups · home · motion · field_size · forbidden"]
        G{"validate()<br/>组内吸盘唯一占有 · id 唯一<br/>容量够用 · 每个零件至少一个可行吸盘"}
        H[("data/*.json<br/>save_instance / load_instance")]
    end
    B & C & D & E --> F
    F --> G
    G -- "通过" --> H
    H -. "legacy 格式也可读入" .-> F

    subgraph P3["③ 评估器准备（evaluation/pipeline.py:Evaluator.__init__）"]
        I1["cost_model.bind(instance.motion)"]
        I2["build_pose_tables<br/>X_ij = T_i · O_j^-1（式 2）"]
        I3[("PoseTables<br/>positions(P,M,3) · yaws(P,M)<br/>allowed 掩码 · home")]
        I4["assigner.prepare(instance, cost_model)"]
        I1 --> I2 --> I3 --> I4
    end
    F --> I1

    subgraph P4["④ 搜索（可选，search/base.py）"]
        J1["Budget<br/>max_evaluations · time_limit_s · attempts · seed"]
        J2["Objective<br/>候选缓存 + 唯一评估计数 + 尝试次数闸门"]
        J3["SEARCHERS[name]._run(instance, objective, rng)<br/>12 个算法，都只产出零件排列"]
        J1 --> J2 --> J3
    end
    I4 --> J1
    J3 --> L["候选排列 perm（零件 id 的排列，不含吸盘）"]

    subgraph P5["⑤ 一次评估（evaluation/pipeline.py:Evaluator.evaluate）"]
        M1["阶段 ① 聚类<br/>clusterer.partition(instance, perm)<br/>→ PartitionResult(segments)"]
        M2["阶段 ② 排序<br/>仅当没有给排列时：orderer.order 逐段"]
        M3["阶段 ③a build_cost_matrix<br/>每个 (片段, 吸盘组)：<br/>位姿切片 → entry/exit（仅 per_round）<br/>→ 位掩码 DP（已用吸盘集合 × 最后吸盘）"]
        M4[("(片段,组,口径) DP 记忆化")]
        M5["阶段 ③b 片段 → 吸盘组<br/>匈牙利算法（K×K_g，精确）<br/>no_home 要求 K = 组数（双射）"]
        M6["核算 _build_round<br/>TCP 位姿 → internal / entry / connection / exit / suction"]
        M7["Solution<br/>total_cost = Σ · makespan = max · balance_ratio · cost_breakdown"]
        M1 --> M2 --> M3
        M3 <--> M4
        M3 --> M5 --> M6 --> M7
    end
    L --> M1
    M7 --> N1["认证：LOWER_BOUNDS[name] → LB 与 gap"]
    M7 --> N2["校验：verify_solution → 另一条代码路径复算"]
    M7 --> N3["指标：PoD / 均衡比 / 实验报告"]
```

### 成本是怎么算出来的（`_build_round`，三种口径）

设片段内访问序列为 `(v_1,a_1), …, (v_n,a_n)`，`X_p = X_{v_p a_p}` 是 TCP 位姿。

```
internal    = Σ_{p=1}^{n-1} C(X_p, X_{p+1})          三种口径都有
suction     = n · t_suction + t_release               三种口径都有
```

| 口径 | entry | connection | exit |
|---|---|---|---|
| `per_round` | `C(X_0, X_1)` 每段 | — | `C(X_n, X_0)` 每段 |
| `continuous` | 仅首段 | `C(上一段末, X_1)`，r > 0 | 仅末段 |
| `no_home` | **0** | `C(上一段末, X_1)`，r > 0 | **0** |

`Solution.total_cost = Σ (entry + internal + connection + exit + suction)`，
`makespan = max`。所有累加都只发生在 `core/paths.py`，因此评估、下界、校验三条路径
在构造上一致。

---

## 2. `boundary_stitched` 的内部步骤

```mermaid
flowchart TD
    A["入口：instance, objective, rng<br/>要求 clusterer.uses_permutation = True"]
    B["base = clusterer.partition(instance)<br/>→ blocks（片段 = 簇）"]
    C["① build_block_structure<br/>组受限零件对矩阵 pair[p,q]<br/>+ attach[p] + affinity[p,B] + centroid_distance[p,B]"]
    D["② 块内初始顺序（代理，不花预算）<br/>最近邻 → or-opt(1)"]
    E{"③ 块序 π<br/>K ≤ 6 ?"}
    E1["枚举全部等价块序<br/>（固定首块 + no_home 下打破整体反向）"]
    E2["按片段重心的最近邻贪心链"]
    F["④ 初始端点（不花预算）<br/>select_endpoints：到邻居片段簇心的距离 + γ·attach<br/>匈牙利指派保证两端互斥 → decode（幂等）"]
    G["⑤ 接缝精化循环（max_sweeps 轮）"]
    G1["5a 刷新：从当前最优解读出真实 (part,cup)<br/>→ 重建 pair 矩阵（无松弛）<br/>→ 重选端点 → 重新 decode<br/>→ 更优才接受并替换矩阵"]
    G2{"5b endpoint_policy"}
    G2a["frozen（默认）<br/>端点锁死：成本搜索只在片段内部 or-opt<br/>（断言段首/段尾 u/2 个逐位不变）"]
    G2b["free<br/>端点穷举 + 接缝联合枚举 + 块内 or-opt"]
    H["⑥ 返回 objective.best_sequence / best_cost / best_solution"]
    A --> B --> C --> D --> E
    E -- "是" --> E1 --> F
    E -- "否" --> E2 --> F
    F --> G --> G1 --> G2
    G2 -- frozen --> G2a --> H
    G2 -- free --> G2b --> H
```

右侧五条说明（图里也有）：

1. **frozen**：端点由几何定死并锁住 ⇒ 端点是 `(块序, 几何, 吸盘位姿)` 的纯函数。
2. **free**：端点可被成本改写；实测 16 个端点位置里 12 个被改掉。
3. 三个开关：`endpoint_criterion`（centroid / min_affinity）、
   `centroid_space`（tcp / part）、`gamma`（attach 权重）。
   注意 **tcp 与 part 会选出不同的零件**——工具吸盘偏移 x∈[-160,160]、y∈[-120,200]，
   实测同一零件的 TCP 位置相对零件位置可平移 ~200。
4. 为什么接缝值得单独优化：`no_home` 下真实目标 = `Σ块内 + Σ衔接`，而阶段 ③ 只优化
   `Σ块内`，衔接项就是唯一的残余差额（实测占 6–10%）。
5. 已知残余问题：端点锁住后块内 DP 仍会重分配吸盘 ⇒ 端点 TCP 位姿漂移；吸盘分配仍是
   「块内最优」而非「接缝感知」。

---

## 3. 每一步对应的代码

| # | 步骤 | 代码 |
|---|---|---|
| 1 | 实例配置 | `data/generators.py:InstanceConfig` |
| 2 | 吸盘/零件/可行性/运动 | `CUP_LAYOUTS` · `PART_LAYOUTS` · `FORBIDDEN_RULES`（均在 `data/generators.py`） |
| 3 | 实例 + 校验 | `core/instance.py:Instance.problems/validate` |
| 4 | 持久化 | `data/io.py:save_instance/load_instance` |
| 5 | TCP 位姿表 | `core/geometry.py:build_tcp_poses`（式 2）、`decomposition/assignment.py:build_pose_tables` |
| 6 | 代价模型 | `core/cost_models.py:CostModel.step`（euclidean / motion_time / weighted_time / trapezoidal_time） |
| 7 | 预算 | `search/base.py:Budget` |
| 8 | 统一记账 | `search/base.py:Objective.cost` |
| 9 | 搜索算法 | `search/local_search.py`、`search/metaheuristics.py`、`search/vrdabc.py`、`search/aco.py`、`search/boundary_search.py` |
| 10 | 阶段 ① | `decomposition/clustering.py:Clusterer.partition` |
| 11 | 阶段 ② | `decomposition/ordering.py:Orderer.order` |
| 12 | 阶段 ③a | `decomposition/assignment.py:build_cost_matrix → local_segment_cost → solve_segment_assignment` |
| 13 | 阶段 ③b | `decomposition/assignment.py:assign_segments_to_groups → hungarian_assign` |
| 14 | 核算 | `evaluation/pipeline.py:_build_round` + `core/paths.py:path_cost` |
| 15 | 解容器 | `core/solution.py:RoundSolution / Solution` |
| 16 | 下界 | `evaluation/bounds.py`（`trivial` / `mst_relaxation` / `no_home_mst`） |
| 17 | 校验 | `evaluation/verification.py:verify_solution` |
| 18 | 指标 | `evaluation/metrics.py` |
| 19 | 实验 | `experiments/config.py:RunConfig`、`experiments/runner.py:run` |

---

## 4. 三个容易搞混的点

1. **搜索不是必须的。** `Evaluator.evaluate()` 可以直接吃一条排列或不给参数；搜索只是
   决定"用哪条排列"。所以"成本"这条链路与"搜索"是解耦的。
2. **候选排列里没有吸盘。** 搜索只产零件顺序；吸盘由阶段 ③ 精确求解。想改吸盘分配，
   改的是 `Assigner`，不是算法。
3. **口径是解的一部分。** `Solution.regime` 写进每个结果文件；下界与校验都会按它分支，
   口径不匹配的下界会返回 `valid=False` 而不是给出一个无效的界。
