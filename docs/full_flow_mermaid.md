# 完整流程图（Mermaid 版，dsh-mermaid-smooth 渲染）

本文件中的 `mermaid` 围栏在 DSH Web / 桌面版中由插件 **dsh-mermaid-smooth** 直接渲染
（可缩放、拖拽、下载 SVG、图/源码切换）。同一份内容的静态 PNG 版见
[`full_flow.png`](full_flow.png)，生成脚本见 [`draw_full_flow.py`](../scripts/draw_full_flow.py)。

```mermaid
flowchart TD
    classDef entry fill:#e0e7ff,stroke:#475569,color:#0f172a
    classDef data fill:#dcfce7,stroke:#475569,color:#0f172a
    classDef proc fill:#e5e7eb,stroke:#475569,color:#0f172a
    classDef algo fill:#fef3c7,stroke:#475569,color:#0f172a
    classDef out fill:#fde2e4,stroke:#475569,color:#0f172a
    classDef note fill:#f8fafc,stroke:#94a3b8,color:#334155

    subgraph L1["① 入口与实例"]
        E["CLI · scripts · Python API"]
        C["InstanceConfig / 已存 data/*.json"]
        G["generators<br/>CUP_LAYOUTS · PART_LAYOUTS<br/>FORBIDDEN_RULES · motion · home"]
        I["Instance（不可变）<br/>validate()：容量 / 唯一占有 / 可行吸盘"]
        E --> C --> G --> I
    end

    subgraph L2["② 评估器准备"]
        B["cost_model.bind(motion)"]
        P["build_pose_tables<br/>X_ij = T_i · O_j^-1"]
        A["assigner.prepare<br/>DP 记忆化缓存"]
        B --> P --> A
    end

    subgraph L3["③ 搜索层（预算驱动，可选）"]
        BU["Budget<br/>评估次数 · 时间 · 尝试 · seed"]
        OB["Objective<br/>缓存 · 唯一评估计数 · 当前最优"]
        SE["SEARCHERS：15 个算法<br/>只产出「零件排列」"]
        BU --> OB --> SE
    end

    subgraph L4["④ 一次评估：三阶段 + 核算"]
        S1["① 聚类切段<br/>clusterer.partition"]
        S2["② 轮内排序<br/>orderer.order"]
        S3A["③a 轮内精确分配<br/>位掩码 DP：片段 × 组"]
        S3B["③b 片段到组<br/>匈牙利算法"]
        S4["④ 核算<br/>internal · entry · connection · exit · suction"]
        S1 --> S2 --> S3A --> S3B --> S4
    end

    subgraph L5["⑤ 产物与认证"]
        SOL["Solution<br/>total_cost · makespan · breakdown"]
        LB["下界 LB + gap"]
        VF["verify_solution<br/>独立复算"]
        EX["experiments.run<br/>结果 JSON"]
        SOL --> LB
        SOL --> VF
        SOL --> EX
    end

    subgraph FAM["15 个搜索算法"]
        F1["基线：random_restart / nearest_neighbour / insertion_local_search"]
        F2["经典：abc / ga / sa"]
        F3["文献：vrdabc / dutta / hga / aco / tong"]
        F4["结构先验：boundary_stitched"]
        F5["块序种群：block_islands / block_islands_v2"]
        F6["结构无关：aco_flat"]
    end

    I --> B
    A --> BU
    SE --> S1
    S4 --> SOL
    FAM -.-> SE

    class E,C entry
    class G,I data
    class B,P,A,BU,OB,S1,S2,S3A,S3B,S4 proc
    class SE algo
    class SOL,LB,VF,EX out
    class F1,F2,F3,F4,F5,F6 note
```
