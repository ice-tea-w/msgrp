"""画出当前框架的完整流程图。

输出：``docs/full_flow.png``
运行：``python scripts/draw_full_flow.py``

图分两栏：
* 左栏是主链路（入口 → 实例 → 评估器准备 → 预算/记账 → 搜索 → 三阶段评估 → 核算）；
* 右栏是策略注册表、14 个搜索算法、``block_islands_v2`` 与 ``aco_flat`` 的内部
  结构，以及 Solution 之后的认证/实验产物。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.font_manager import FontProperties, fontManager  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

DOCS = Path("docs")
FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
]

COLORS = {
    "entry": "#e0e7ff",
    "config": "#dbeafe",
    "process": "#e5e7eb",
    "artifact": "#dcfce7",
    "algo": "#fef3c7",
    "branch": "#fde2e4",
    "note": "#f1f5f9",
}
EDGE = "#334155"
PANEL_EDGE = "#94a3b8"


def _font() -> FontProperties | None:
    for candidate in FONT_CANDIDATES:
        if Path(candidate).exists():
            fontManager.addfont(candidate)
            return FontProperties(fname=candidate)
    return None


FONT = _font()


def box(ax, x, y, w, h, text, kind="process", fontsize=8.6, bold=False):
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.3,rounding_size=0.9",
        linewidth=1.0,
        edgecolor=EDGE,
        facecolor=COLORS.get(kind, COLORS["process"]),
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x,
        y,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontproperties=FONT,
        fontweight="bold" if bold else "normal",
        zorder=3,
        linespacing=1.45,
    )
    return (x, y, w, h)


def panel(ax, x, y, w, h, title, lines, fontsize=7.3):
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.35,rounding_size=1.0",
        linewidth=0.9,
        edgecolor=PANEL_EDGE,
        facecolor=COLORS["note"],
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(patch)
    ax.text(
        x,
        y + h / 2 - 1.3,
        title,
        ha="center",
        va="top",
        fontsize=fontsize + 0.8,
        fontproperties=FONT,
        fontweight="bold",
        zorder=3,
    )
    ax.text(
        x - w / 2 + 1.4,
        y + h / 2 - 2.9,
        "\n".join(lines),
        ha="left",
        va="top",
        fontsize=fontsize,
        fontproperties=FONT,
        zorder=3,
        linespacing=1.45,
    )


def arrow(ax, start, end, *, style="-|>", lw=1.2, color=EDGE, rad=0.0, ls="-"):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=12,
            linewidth=lw,
            color=color,
            linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
            zorder=1,
        )
    )


def down(ax, top, bottom, *, dashed=False, rad=0.0):
    _, ty, _, th = top
    _, by, _, bh = bottom
    arrow(
        ax,
        (top[0], ty - th / 2 - 0.15),
        (bottom[0], by + bh / 2 + 0.15),
        ls="--" if dashed else "-",
        rad=rad,
    )


def draw() -> Path:
    fig, ax = plt.subplots(figsize=(22, 34))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 170)
    ax.axis("off")

    ax.text(
        55,
        166.5,
        "MSGRP 完整流程：实例 → 精确评估器 → 预算/记账 → 搜索（15 个算法）→ 三阶段评估 → 认证与实验",
        ha="center",
        va="center",
        fontsize=14,
        fontproperties=FONT,
        fontweight="bold",
    )

    # ------------------------------------------------------------------ 入口
    entry_y = 155.0
    e1 = box(
        ax,
        17,
        entry_y,
        30,
        9,
        "① 库 CLI：python -m msgrp\nregistries / gen / describe\nplan / search / experiment",
        "entry",
    )
    e2 = box(
        ax,
        50,
        entry_y,
        30,
        9,
        "② 仓库脚本 scripts/*.py\ngenerate_datasets / run_experiment\nstudy_* / verify_framework",
        "entry",
    )
    e3 = box(
        ax,
        83,
        entry_y,
        30,
        9,
        "③ Python API 与测试\nEvaluator · run(RunConfig)\nunittest：220 个契约用例",
        "entry",
    )

    # --------------------------------------------------------------- 主链路
    x = 38.0
    w = 54.0
    config = box(
        ax,
        x,
        143.0,
        w,
        8.5,
        "实例来源\nInstanceConfig（JSON / CLI 参数）  或  data/*.json（load_instance，兼容 legacy 格式）",
        "config",
    )
    for node in (e1, e2, e3):
        arrow(
            ax,
            (node[0], node[1] - node[3] / 2 - 0.15),
            (config[0], config[1] + config[3] / 2 + 0.15),
            rad=0.0,
        )

    generators = box(
        ax,
        x,
        131.0,
        w,
        9.5,
        "生成器（注册表按名字装配）\n"
        "CUP_LAYOUTS → cups + cup_groups（每组 cup_rows×cup_cols 个吸盘）\n"
        "PART_LAYOUTS → parts（抓取位姿 T_i） · FORBIDDEN_RULES → forbidden 掩码\n"
        "motion(v, ω, a) · home(X0) · field_size",
        "process",
    )
    instance = box(
        ax,
        x,
        118.0,
        w,
        10,
        "Instance（不可变）\n"
        "parts · cups · cup_groups · home · motion · field_size · forbidden\n"
        "validate()：组内吸盘唯一占有 / id 唯一 / 容量够用 / 每件至少一个可行吸盘\n"
        "保存 / 读取 data/*.json（save_instance / load_instance）",
        "artifact",
    )
    evaluator = box(
        ax,
        x,
        104.0,
        w,
        10.5,
        "Evaluator.__init__\n"
        "cost_model.bind(instance.motion)\n"
        "build_pose_tables：X_ij = T_i · O_j^-1 → positions(P,M,3) · yaws(P,M) · allowed\n"
        "assigner.prepare()：DP 记忆化缓存（键 = 片段零件序 · 吸盘列 · 口径）",
        "algo",
    )
    budget = box(
        ax,
        x,
        91.0,
        w,
        7.5,
        "Budget\n"
        "max_evaluations · time_limit_s · max_attempts · seed（可复现）\n"
        "计数：唯一评估 / 缓存命中 / 尝试次数（防邻域穷尽空转）",
        "process",
    )
    objective = box(
        ax,
        x,
        80.0,
        w,
        8.5,
        "Objective（统一记账的唯一入口）\n"
        "tuple(perm) → 缓存查询 → Evaluator.evaluate → total_cost / makespan\n"
        "维护 best_cost / best_sequence；预算或尝试次数耗尽 → BudgetExhausted",
        "process",
    )
    searchers = box(
        ax,
        x,
        67.0,
        w,
        10,
        "SEARCHERS[name]._run(instance, objective, rng)\n"
        "15 个算法，全部只产出「零件排列」（不含吸盘；吸盘由阶段 ③ 精确求解）\n"
        "每个候选 → objective(perm) 打分：精确代价，无代理裁决\n"
        "（算法族与两个新算法见右栏）",
        "algo",
    )
    stage1 = box(
        ax,
        x,
        53.0,
        w,
        9,
        "阶段 ① 聚类：划分轮次\n"
        "clusterer.partition(instance, perm) → PartitionResult.segments\n"
        "（没有给排列时：先 partition(instance)，再对每段跑 orderer）",
        "process",
    )
    stage2 = box(
        ax,
        x,
        41.5,
        w,
        7.5,
        "阶段 ② 排序：轮内访问序\n"
        "orderer.order(instance, segment, cost_model=…) —— 仅在未给排列时执行",
        "process",
    )
    stage3a = box(
        ax,
        x,
        29.5,
        w,
        10,
        "阶段 ③a 轮内精确分配：位掩码 DP\n"
        "对每个 (片段, 吸盘组)：位姿切片 → entry/exit（per_round）\n"
        "状态 = (已用吸盘集合, 最后吸盘) → O(n·m·2^m)\n"
        "结果按 (片段零件序, 吸盘列, 口径) 记忆化（块级移动可大量命中）",
        "process",
    )
    stage3b = box(
        ax,
        x,
        17.0,
        w,
        9,
        "阶段 ③b 片段 → 吸盘组：精确映射\n"
        "LOCAL_SOLVERS / GROUP_SOLVERS（默认 dp + 匈牙利）\n"
        "no_home 要求片段数 = 组数（双射），否则判不可行",
        "process",
    )
    stage4 = box(
        ax,
        x,
        5.0,
        w,
        9.5,
        "④ 核算 _build_round\n"
        "TCP 位姿 → internal = Σ step(X_p, X_{p+1})\n"
        "entry / exit（per_round）· connection（continuous / no_home）\n"
        "suction = n·t_suction + t_release",
        "process",
    )

    for top, bottom in (
        (config, generators),
        (generators, instance),
        (instance, evaluator),
        (evaluator, budget),
        (budget, objective),
        (objective, searchers),
        (searchers, stage1),
        (stage1, stage2),
        (stage2, stage3a),
        (stage3a, stage3b),
        (stage3b, stage4),
    ):
        down(ax, top, bottom)

    # ------------------------------------------------------------------ 右栏
    panel(
        ax,
        84,
        136.5,
        30,
        16.5,
        "注册表（每族按名字装配，配置即实验）",
        [
            "COST_MODELS：euclidean / motion_time",
            "            weighted_time / trapezoidal_time",
            "CUP_LAYOUTS：legacy_spiral / grid_groups",
            "            random_groups / single_group",
            "PART_LAYOUTS：legacy_uniform / numpy_uniform",
            "            clustered_gauss / grid_jittered",
            "FORBIDDEN_RULES：none / random",
            "CLUSTERERS：sequential / single_round /",
            "   balanced_kmeans / plain_kmeans /",
            "   greedy_capacitated / cluster_blocks",
            "ORDERERS：as_given / nearest_neighbour / two_opt",
            "ASSIGNERS：local_dp_hungarian",
            "LOWER_BOUNDS：trivial / mst_relaxation / no_home_mst",
        ],
    )

    panel(
        ax,
        84,
        116.5,
        30,
        16.5,
        "SEARCHERS：15 个算法（全部只产出排列）",
        [
            "基线：random_restart · nearest_neighbour",
            "      insertion_local_search",
            "经典：abc（人工蜂群）· ga（遗传）· sa（退火）",
            "文献：vrdabc · dutta · hga · aco · tong",
            "",
            "结构先验：boundary_stitched",
            "   块序枚举 + 首尾窗口接缝精化",
            "块序种群：block_islands",
            "   岛 = 块序 + 层内变异 + 方向解析 DP",
            "全序变体：block_islands_v2",
            "   完整/采样块序 + UCB/SH + 岛内 OX",
            "结构无关：aco_flat",
            "   不分簇的纯排列蚁群（新）",
        ],
    )

    panel(
        ax,
        84,
        97.0,
        30,
        13.5,
        "block_islands_v2（块序种群，全序变体）",
        [
            "岛 = 块序 π；个体 = 层内顺序 Genome",
            "Genome 以块 id 为键，与 π 正交",
            "K ≤ 7：枚举 K!/2（no_home 破整体反向）",
            "K > 7：64 候选池 = 恒等 + 每起点簇心",
            "      最近邻链 + 固定种子随机排列",
            "→ 接缝代理排序，截断到 max_islands",
            "规模：equal / racing / ucb / sh（砍半）",
            "方向：exact DP（整块反转只改接缝）",
            "重组：岛内 OX（只换一个块）",
            "候选 → objective(flatten(π, genome))",
        ],
    )

    panel(
        ax,
        84,
        83.0,
        30,
        8.5,
        "aco_flat（结构无关对照基线，新）",
        [
            "全排列空间；信息素 τ(n×n) + 可见度 1/d",
            "蚂蚁按 τ^α·η^β 轮盘赌构造 → objective(seq)",
            "精英沉积（本轮最优 + 历史最优）· 挥发 · 裁剪",
            "不接触聚类器/片段/接缝 → 评估几乎全是冷 DP",
        ],
    )

    panel(
        ax,
        84,
        67.5,
        30,
        13.5,
        "成本口径（解的一部分，写进结果文件）",
        [
            "per_round：每轮 C(X0,X1)+internal+C(Xn,X0)",
            "continuous：首段 entry + 连接 + 末段 exit",
            "no_home：entry = exit = 0，只保留 connection",
            "真实目标 = Σ 内部 + Σ 衔接（no_home）",
            "分解间隙：per_round = 0；其余是衔接项",
            "下界：trivial / mst_relaxation / no_home_mst",
        ],
    )

    panel(
        ax,
        84,
        47.0,
        30,
        14.5,
        "Solution 之后的认证",
        [
            "Solution：total_cost = Σ · makespan = max",
            "  balance_ratio · cost_breakdown（5 项）",
            "LOWER_BOUNDS → LB 与 gap =(Z−LB)/LB",
            "  与口径绑定；no_home 用 no_home_mst",
            "verify_solution → 另一条路径复算 + 不变量",
            "metrics：PoD / 均衡比",
        ],
    )

    panel(
        ax,
        84,
        24.5,
        30,
        11,
        "结果文件（自带来源与预算）",
        [
            "<name>.json（runs + summary + config）",
            "<name>.config.json（可复现的配方）",
            "<name>.solution.json（全局最好解）",
            "plots/*.png（可选，matplotlib 层）",
        ],
    )

    # 主链 → 结果文件
    arrow(
        ax,
        (stage4[0] + stage4[2] / 2 + 0.2, stage4[1] + 1.5),
        (69.2, 24.0),
        rad=0.2,
        ls="--",
    )

    # 认证 → 结果文件
    arrow(ax, (84, 39.75), (84, 30.2))

    # ------------------------------------------------------------------ 图例
    legend_y = -6.0
    ax.set_ylim(-10, 170)
    items = [
        ("entry", "入口"),
        ("config", "配置"),
        ("process", "阶段/过程"),
        ("artifact", "数据/产物"),
        ("algo", "算法/算法相关"),
        ("note", "注解面板"),
    ]
    start_x = 12.0
    for index, (kind, label) in enumerate(items):
        cx = start_x + index * 12.0
        ax.add_patch(
            FancyBboxPatch(
                (cx - 2.2, legend_y - 1.2),
                4.4,
                2.4,
                boxstyle="round,pad=0.2,rounding_size=0.5",
                facecolor=COLORS[kind],
                edgecolor=EDGE,
                linewidth=0.8,
            )
        )
        ax.text(
            cx + 3.2,
            legend_y,
            label,
            ha="left",
            va="center",
            fontsize=8.5,
            fontproperties=FONT,
        )

    DOCS.mkdir(parents=True, exist_ok=True)
    target = DOCS / "full_flow.png"
    fig.savefig(target, dpi=115, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return target


if __name__ == "__main__":
    path = draw()
    print(f"written: {path}")
