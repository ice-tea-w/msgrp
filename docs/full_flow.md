# 完整流程图

![MSGRP 完整流程](full_flow.png)

- 图片：`docs/full_flow.png`
- 生成脚本：`python scripts/draw_full_flow.py`
- 左栏是主链路，右栏是策略注册表、15 个搜索算法、两个新算法
  （`block_islands_v2` / `aco_flat`）、成本口径、认证与结果文件。
- 更细的接缝算法步骤见 [`pipeline_flow.md`](pipeline_flow.md) 与
  [`boundary_search_flow.png`](boundary_search_flow.png)。

---

## Mermaid 源码（Obsidian / VSCode / GitHub 可直接渲染）

```mermaid
flowchart TD
    subgraph ENTRY["入口（全部落到同一套记账）"]
        E1["库 CLI：python -m msgrp<br/>registries / gen / describe<br/>plan / search / experiment"]
        E2["仓库脚本 scripts/*.py<br/>generate_datasets / run_experiment<br/>study_* / verify_framework"]
        E3["Python API 与测试<br/>Evaluator · run(RunConfig)<br/>unittest：226 用例"]
    end

    subgraph INSTANCE["实例层"]
        CFG["实例来源<br/>InstanceConfig（JSON / CLI 参数）<br/>或 data/*.json（load_instance，兼容 legacy）"]
        GEN["生成器（注册表按名字装配）<br/>CUP_LAYOUTS → cups + cup_groups<br/>PART_LAYOUTS → parts（T_i）<br/>FORBIDDEN_RULES → forbidden 掩码<br/>motion(v, ω, a) · home(X0) · field_size"]
        INS["Instance（不可变）<br/>parts · cups · cup_groups · home · motion · forbidden<br/>validate()：吸盘唯一占有 / id 唯一 /<br/>容量够用 / 每件至少一个可行吸盘<br/>保存 / 读取 data/*.json"]
        CFG --> GEN --> INS
    end

    subgraph EVALPREP["评估器准备"]
        EP["Evaluator.__init__<br/>cost_model.bind(instance.motion)<br/>build_pose_tables：X_ij = T_i · O_j^-1<br/>→ positions(P,M,3) · yaws(P,M) · allowed<br/>assigner.prepare()：DP 记忆化缓存"]
    end

    subgraph SEARCH["搜索层（可选，预算驱动）"]
        BUD["Budget<br/>max_evaluations · time_limit_s<br/>max_attempts · seed"]
        OBJ["Objective（统一记账的唯一入口）<br/>tuple(perm) → 缓存 → Evaluator.evaluate<br/>→ total_cost / makespan<br/>维护 best_cost / best_sequence"]
        ALG["SEARCHERS[name]._run(instance, objective, rng)<br/>15 个算法，全部只产出「零件排列」<br/>候选 → objective(perm)：精确代价，无代理裁决"]
        V2["block_islands_v2（新）<br/>岛 = 块序 π；个体 = 层内顺序 Genome（与 π 正交）<br/>K ≤ 7 全枚举 K!/2；K > 7 用 64 候选池<br/>（恒等 + 每起点簇心 NN + 固定种子随机）<br/>规模：equal / racing / ucb / sh<br/>方向：exact DP；重组：岛内 OX"]
        AF["aco_flat（新，结构无关基线）<br/>全排列空间；τ(n×n) + 可见度 1/d<br/>蚂蚁按 τ^α·η^β 构造 → objective(seq)<br/>精英沉积 + 挥发 + 裁剪<br/>不接触聚类器/片段/接缝"]
        BUD --> OBJ --> ALG
        ALG -.-> V2
        ALG -.-> AF
    end

    subgraph STAGES["一次评估：三阶段 + 核算"]
        S1["阶段 ① 聚类：划分轮次<br/>clusterer.partition(instance, perm)<br/>→ PartitionResult.segments<br/>（无排列时：partition(instance) → 每段跑 orderer）"]
        S2["阶段 ② 排序：轮内访问序<br/>orderer.order(instance, segment,<br/>cost_model=…)（仅在未给排列时）"]
        S3A["阶段 ③a 轮内精确分配：位掩码 DP<br/>每个 (片段, 吸盘组)：位姿切片 → entry/exit<br/>状态 = (已用吸盘集合, 最后吸盘) → O(n·m·2^m)<br/>按 (片段零件序, 吸盘列, 口径) 记忆化"]
        S3B["阶段 ③b 片段 → 吸盘组：精确映射<br/>LOCAL_SOLVERS / GROUP_SOLVERS<br/>（默认 dp + 匈牙利）<br/>no_home 要求片段数 = 组数（双射）"]
        S4["④ 核算 _build_round<br/>TCP 位姿 → internal = Σ step(X_p, X_{p+1})<br/>entry / exit（per_round）<br/>connection（continuous / no_home）<br/>suction = n·t_suction + t_release"]
        S1 --> S2 --> S3A --> S3B --> S4
    end

    subgraph OUTPUT["产物与认证"]
        SOL["Solution<br/>total_cost = Σ · makespan = max<br/>balance_ratio · cost_breakdown"]
        LB["LOWER_BOUNDS → LB 与 gap =(Z−LB)/LB<br/>与口径绑定；no_home 用 no_home_mst"]
        VER["verify_solution<br/>另一条代码路径复算 + 结构不变量"]
        MET["metrics：PoD / 均衡比"]
        EXP["experiments.run<br/>name.json + name.config.json<br/>name.solution.json"]
        SOL --> LB
        SOL --> VER
        SOL --> MET
        SOL --> EXP
    end

    E1 --> CFG
    E2 --> CFG
    E3 --> CFG
    INS --> EP
    EP --> BUD
    ALG --> S1
    S4 --> SOL

    classDef entry fill:#e0e7ff,stroke:#334155
    classDef cfg fill:#dbeafe,stroke:#334155
    classDef proc fill:#e5e7eb,stroke:#334155
    classDef art fill:#dcfce7,stroke:#334155
    classDef algo fill:#fef3c7,stroke:#334155
    classDef out fill:#fde2e4,stroke:#334155
    class E1,E2,E3 entry
    class CFG cfg
    class GEN,INS,BUD,OBJ,S1,S2,S3A,S3B,S4 proc
    class EP algo
    class ALG,V2,AF algo
    class SOL,LB,VER,MET,EXP out
```

---

## 一页看懂：主链路

```
入口（CLI / scripts / API）
   → 实例（InstanceConfig → generators → Instance.validate → data/*.json）
   → 评估器准备（bind 代价模型 → TCP 位姿表 X_ij → assigner.prepare + DP 缓存）
   → 预算与记账（Budget → Objective：唯一评估计数 / 缓存 / 尝试次数闸门）
   → 搜索（15 个算法，只产出零件排列）
   → ① 聚类切段 → ② 轮内排序 → ③a 位掩码 DP → ③b 匈牙利 → ④ 核算
   → Solution → 下界 / 校验 / 指标 / 实验文件
```

## 两个容易被忽略的点

1. **搜索与成本是解耦的**：`Evaluator.evaluate()` 可以直接吃一条排列；搜索只是决定
   “用哪条排列”。候选里没有吸盘——吸盘由阶段 ③ 精确求解。
2. **口径是解的一部分**：`per_round` / `continuous` / `no_home` 会改变分解的最优性
   结构；下界与校验都按 `Solution.regime` 分支，口径不匹配的界会返回
   `valid=False`，而不是给出无效的界。
