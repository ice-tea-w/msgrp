"""画出当前流水线的流程图（主链路 + 接缝算法内部）。

输出：
    docs/pipeline_flow.png          实体生成 -> 实例 -> 评估器 -> 搜索 -> 一次评估 -> 成本
    docs/boundary_search_flow.png   boundary_stitched 的内部步骤

运行：python scripts/draw_pipeline_flow.py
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
    "config": "#dbeafe",
    "process": "#e5e7eb",
    "artifact": "#dcfce7",
    "algo": "#fef3c7",
    "branch": "#fde2e4",
    "note": "#f8fafc",
}
EDGE = "#334155"


def _font() -> FontProperties | None:
    for candidate in FONT_CANDIDATES:
        if Path(candidate).exists():
            fontManager.addfont(candidate)
            return FontProperties(fname=candidate)
    return None


FONT = _font()


#: box() 依次记录几何，供排版自检使用。
BOXES: list = []


def _check_layout(fig, ax, tag: str) -> None:
    """自检：文字是否重叠 / 是否溢出所在框（确认流程图没有排版事故）。"""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [t for t in ax.texts if t.get_text().strip()]
    boxes = []
    for t in texts:
        bb = t.get_window_extent(renderer=renderer)
        boxes.append((t.get_text().splitlines()[0][:18], bb))
    overlaps = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            inter = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0)) * max(
                0.0, min(a.y1, b.y1) - max(a.y0, b.y0)
            )
            if inter > 24.0:
                overlaps.append((boxes[i][0], boxes[j][0], round(inter, 1)))

    spill = []
    for label, bb in boxes:
        centre = ((bb.x0 + bb.x1) / 2.0, (bb.y0 + bb.y1) / 2.0)
        for (cx, cy, w, h) in BOXES:
            anchor = ax.transData.transform((cx, cy))
            if abs(centre[0] - anchor[0]) > 3 or abs(centre[1] - anchor[1]) > 3:
                continue
            right = ax.transData.transform((cx + w / 2, cy))[0] - anchor[0]
            top = ax.transData.transform((cx, cy + h / 2))[1] - anchor[1]
            if bb.width > 2 * right * 0.97 or bb.height > 2 * top * 0.97:
                spill.append(
                    (
                        label,
                        round(bb.width / max(2 * right, 1), 2),
                        round(bb.height / max(2 * top, 1), 2),
                    )
                )
            break

    print(
        f"[{tag}] 文本框 {len(boxes)} 个，显著重叠 {len(overlaps)} 对，"
        f"溢出所在框 {len(spill)} 个"
    )
    for item in overlaps[:8]:
        print("   重叠:", item)
    for item in spill[:8]:
        print("   溢出(宽比, 高比):", item)


def box(ax, x, y, w, h, text, kind="process", fontsize=10.5, bold=False):
    """画一个圆角框，返回其中心与半宽/半高。"""
    patch = FancyBboxPatch(
        (x - w / 2, y - h / 2),
        w,
        h,
        boxstyle="round,pad=0.35,rounding_size=0.9",
        linewidth=1.1,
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
    BOXES.append((x, y, w, h))
    return (x, y, w, h)


def arrow(ax, start, end, *, style="-|>", lw=1.2, color=EDGE, rad=0.0, ls="-"):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=13,
            linewidth=lw,
            color=color,
            linestyle=ls,
            connectionstyle=f"arc3,rad={rad}",
            zorder=1,
        )
    )


def down(ax, top_box, bottom_box, *, dashed=False):
    """从上一个框底边中点连到下一个框顶边中点。"""
    _, ty, _, th = top_box
    _, by, _, bh = bottom_box
    arrow(
        ax,
        (top_box[0], ty - th / 2 - 0.1),
        (bottom_box[0], by + bh / 2 + 0.1),
        ls="--" if dashed else "-",
    )


# --------------------------------------------------------------------------- #
# 图 1：主链路
# --------------------------------------------------------------------------- #
def draw_pipeline() -> Path:
    BOXES.clear()
    fig, ax = plt.subplots(figsize=(16.5, 23))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    spine = 26.0
    width = 45.0
    right = 74.0
    rwidth = 45.0

    rows = [
        (
            "config",
            "InstanceConfig（JSON / CLI 参数）\n"
            "n_groups · cup_cols×cup_rows · cup_spacing · part_layout · n_parts\n"
            "field_size · home · motion(v,ω,a) · forbidden_rule · seed",
            10.5,
        ),
        (
            "process",
            "生成器 generators（按名字从注册表取）\n"
            "CUP_LAYOUTS[name] → cups + cup_groups（每组 cup_rows×cup_cols 个吸盘）\n"
            "PART_LAYOUTS[name] → parts（抓取位姿 T_i）\n"
            "FORBIDDEN_RULES[name] → forbidden 掩码（不可行配对）",
            10.5,
        ),
        (
            "artifact",
            "Instance（不可变）\n"
            "parts · cups · cup_groups · home · motion · field_size · forbidden\n"
            "validate()：组内吸盘唯一占有、id 唯一、容量够用、每个零件至少一个可行吸盘",
            10.5,
        ),
        (
            "algo",
            "Evaluator.__init__\n"
            "cost_model.bind(instance.motion)\n"
            "build_pose_tables → X_ij = T_i · O_j^{-1}（式 2） → positions(P,M,3), yaws(P,M)\n"
            "assigner.prepare(instance, cost_model)",
            10.5,
        ),
        (
            "algo",
            "搜索（可选，预算驱动）\n"
            "Budget(max_evaluations, time_limit_s, attempts, seed)\n"
            "→ Objective：候选缓存 + 评估计数 + 尝试次数闸门\n"
            "→ SEARCHERS[name]._run(instance, objective, rng) → 候选排列（零件序列）",
            10.5,
        ),
        (
            "process",
            "Evaluator.evaluate(perm)：阶段 ① 聚类\n"
            "clusterer.partition(instance, perm) → PartitionResult(segments)\n"
            "（没给排列时：partition(instance) → 再对每段跑 orderer）",
            10.5,
        ),
        (
            "process",
            "阶段 ③a：build_cost_matrix（片段 × 吸盘组）\n"
            "对每个 (片段, 组)：位姿切片 → entry/exit（仅 per_round）\n"
            "→ 位掩码 DP（状态＝已用吸盘集合 × 最后吸盘）→ 该格最优成本\n"
            "（结果按 (片段, 组, 口径) 记忆化）",
            10.5,
        ),
        (
            "process",
            "阶段 ③b：片段 → 吸盘组\n"
            "LOCAL/ GROUP_SOLVERS：匈牙利算法在 K×K_g 矩阵上（精确）\n"
            "no_home 额外要求 K = 组数（双射），否则判不可行",
            10.5,
        ),
        (
            "process",
            "核算 _build_round（逐片段）\n"
            "TCP 位姿 → internal = Σ step(X_p, X_p+1)\n"
            "entry / exit（per_round）· connection（continuous & no_home）\n"
            "suction = n·t_suction + t_release",
            10.5,
        ),
        (
            "artifact",
            "Solution\n"
            "total_cost = Σ 片段成本（不可行时 = inf） · makespan = max 片段成本\n"
            "balance_ratio · cost_breakdown(entry/internal/connection/exit/suction)",
            10.5,
        ),
        (
            "branch",
            "认证与报告\n"
            "LOWER_BOUNDS[name] → LB 与 gap =(Z−LB)/LB（与口径绑定）\n"
            "verify_solution → 另一条代码路径复算 + 检查结构不变量\n"
            "metrics：PoD、均衡比；experiments：写入结果文件与 summary",
            10.5,
        ),
    ]

    y = 95.0
    boxes = []
    for kind, text, fs in rows:
        boxes.append(box(ax, spine, y, width, 5.4, text, kind, fontsize=fs))
        y -= 8.35

    for i in range(len(boxes) - 1):
        down(ax, boxes[i], boxes[i + 1])

    # 右侧说明
    notes = [
        (
            88.0,
            "note",
            "成本口径（CostRegime）决定每段怎么算\n"
            "per_round：entry + internal + exit（每轮回 home）\n"
            "continuous：connection + internal（首末段才碰 home）\n"
            "no_home：只有 connection + internal（两端自由）\n"
            "→ 三者由 _build_round 分支，Solution 里记录口径",
        ),
        (
            66.0,
            "note",
            "可行性是数据，不是代码\n"
            "forbidden 掩码被以下五处共同遵守：\n"
            "局部 DP · 匈牙利步骤 · 下界 · 校验器 · 数据生成\n"
            "新增物理约束（不可达/碰撞）无需改动任何算法",
        ),
        (
            44.0,
            "note",
            "两级精确性（阶段 ③）\n"
            "片段内：位掩码 DP，O(n·m·2^m)，可证明最优\n"
            "片段间：匈牙利算法，O(K³)，可证明最优\n"
            "per_round 下二者之和 = 真实目标 → 分解无残余间隙\n"
            "no_home 下差额 = 片段之间的衔接项（接缝）",
        ),
        (
            22.0,
            "note",
            "两个缓存层（决定搜索能否跑得动）\n"
            "① PoseTables：每个 (零件,吸盘) 的 TCP 位姿，每实例一次\n"
            "② (片段, 组, 口径) → DP 结果，记忆化\n"
            "   一次移动只改 1–2 个片段 → 其余子问题直接命中\n"
            "实测：冷启 ~86 ms/次 → 单块变动 ~15 ms/次",
        ),
        (
            6.0,
            "note",
            "注意：boundary_stitched 自己还会\n"
            "① 用 Evaluator 之外的几何构造候选（不花预算）\n"
            "② 每个候选仍然只经 Objective 打分（记账一致）\n"
            "内部步骤见 docs/boundary_search_flow.png",
        ),
    ]
    for y_note, kind, text in notes:
        box(ax, right, y_note, rwidth, 12.0, text, kind, fontsize=9.5)

    # 右列与主链的关联虚线
    arrow(ax, (spine + width / 2 + 0.6, boxes[6][1]), (right - rwidth / 2 - 0.6, 88.0), ls=":", style="-")
    arrow(ax, (spine + width / 2 + 0.6, boxes[2][1]), (right - rwidth / 2 - 0.6, 66.0), ls=":", style="-")
    arrow(ax, (spine + width / 2 + 0.6, boxes[7][1]), (right - rwidth / 2 - 0.6, 44.0), ls=":", style="-")
    arrow(ax, (spine + width / 2 + 0.6, boxes[8][1]), (right - rwidth / 2 - 0.6, 22.0), ls=":", style="-")
    arrow(ax, (spine + width / 2 + 0.6, boxes[4][1]), (right - rwidth / 2 - 0.6, 6.0), ls=":", style="-")

    ax.set_title(
        "MSGRP 当前流水线：实体生成 → 实例 → 评估器 → 搜索 → 一次评估 → 成本",
        fontsize=15,
        fontproperties=FONT,
        pad=14,
    )

    DOCS.mkdir(parents=True, exist_ok=True)
    target = DOCS / "pipeline_flow.png"
    _check_layout(fig, ax, "pipeline")
    _save(fig, target)
    plt.close(fig)
    return target


# --------------------------------------------------------------------------- #
# 图 2：boundary_stitched 内部
# --------------------------------------------------------------------------- #
def draw_boundary_search() -> Path:
    BOXES.clear()
    fig, ax = plt.subplots(figsize=(15.5, 20))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    spine = 30.0
    width = 52.0
    right = 76.0
    rwidth = 42.0

    steps = [
        (
            "config",
            "入口：instance, objective, rng\n"
            "聚类器必须 uses_permutation=True（否则报错）\n"
            "base = clusterer.partition(instance) → blocks（片段 = 簇）",
        ),
        (
            "process",
            "① build_block_structure\n"
            "零件对矩阵 pair[p,q]：p 用自己簇的组内吸盘、q 用自己簇的组内吸盘\n"
            "→ 取所有吸盘对的最小值（松弛）；同时算出 attach[p]、affinity[p,B]",
        ),
        (
            "process",
            "② 块内初始顺序（代理，不花预算）\n"
            "最近邻（按零件对矩阵）→ or-opt(1) → inner[block]",
        ),
        (
            "algo",
            "③ 块序 π（花预算）\n"
            "K ≤ 6：枚举（固定首块 + no_home 下打破整体反向）\n"
            "每个 π：select_endpoints → decode → Objective(精确总成本)",
        ),
        (
            "process",
            "④ 初始端点 + 解码（不花预算）\n"
            "select_endpoints：判据 = 到邻居片段簇心的距离 + γ·attach\n"
            "（匈牙利指派保证两端互斥）→ decode（幂等）→ 钉在段首/段尾",
        ),
        (
            "branch",
            "⑤ 接缝精化循环（max_sweeps 轮）\n"
            "5a 刷新：从当前最优解读出真实 (part,cup) → 重建 pair 矩阵（无松弛）\n"
            "      → 重选端点 → 重新 decode → 更优才接受，并替换矩阵\n"
            "5b 按 endpoint_policy 分支（见右）",
        ),
        (
            "artifact",
            "⑥ 返回\n"
            "objective.best_sequence / best_cost / best_solution\n"
            "（所有候选都经 Objective → 计数、缓存、预算与其他算法一致）",
        ),
    ]

    y = 93.0
    boxes = []
    for kind, text in steps:
        height = 7.0
        boxes.append(box(ax, spine, y, width, height, text, kind, fontsize=10))
        y -= 12.6

    for i in range(len(boxes) - 1):
        down(ax, boxes[i], boxes[i + 1])

    notes = [
        (
            84.0,
            "branch",
            "endpoint_policy = frozen（默认）\n"
            "端点由几何定死、锁住\n"
            "成本搜索只在片段内部做 or-opt\n"
            "（断言：段首/段尾 u/2 个零件逐位不变）\n"
            "→ 端点 = (块序, 几何, 吸盘位姿) 的纯函数",
        ),
        (
            64.0,
            "branch",
            "endpoint_policy = free\n"
            "端点可被成本搜索改写：\n"
            "端点穷举 + 接缝联合枚举 + 块内 or-opt\n"
            "实测 16 个端点位置里 12 个被改掉\n"
            "→ 总成本更低，但几何判据只剩「初始种子」作用",
        ),
        (
            44.0,
            "note",
            "判据与空间的三个开关\n"
            "endpoint_criterion = centroid | min_affinity\n"
            "centroid_space = tcp（默认）| part\n"
            "gamma：attach 项的权重（默认 0.1）\n"
            "注意：tcp 与 part 会选出不同的零件（工具平移可达 200）",
        ),
        (
            24.0,
            "note",
            "为什么接缝值得单独优化\n"
            "no_home 下 真实目标 = Σ块内 + Σ衔接\n"
            "阶段 ③ 只优化 Σ块内 → 衔接项是唯一的残余差额\n"
            "实测占比：约 6–10%（取决于吸盘分配）",
        ),
        (
            6.0,
            "note",
            "已知残余问题\n"
            "① 端点锁住后，块内 DP 仍会重分配吸盘\n"
            "   → 端点的 TCP 位姿漂移（16 个里约 1 个）\n"
            "② 吸盘分配仍是「块内最优」而非「接缝感知」\n"
            "   → 修法：把邻居端点位姿作为 entry/exit 传进 DP",
        ),
    ]
    for y_note, kind, text in notes:
        box(ax, right, y_note, rwidth, 11.0, text, kind, fontsize=9.5)

    for y_note, src_index in ((84.0, 5), (64.0, 5), (44.0, 3), (24.0, 1), (6.0, 6)):
        arrow(
            ax,
            (spine + width / 2 + 0.6, boxes[src_index][1]),
            (right - rwidth / 2 - 0.6, y_note),
            ls=":",
            style="-",
        )

    ax.set_title(
        "boundary_stitched 的内部步骤（接缝感知的块级搜索）",
        fontsize=15,
        fontproperties=FONT,
        pad=14,
    )

    DOCS.mkdir(parents=True, exist_ok=True)
    target = DOCS / "boundary_search_flow.png"
    _check_layout(fig, ax, "boundary_stitched")
    _save(fig, target)
    plt.close(fig)
    return target


def _save(fig, target: Path) -> None:
    """先写临时文件再原子替换：Windows 上直接覆盖被占用的 PNG 会抛 Errno 22。"""
    import os
    import time

    for attempt in range(4):
        temp = target.with_name(f".{target.stem}.{os.getpid()}.{attempt}{target.suffix}")
        try:
            fig.savefig(temp, dpi=150, bbox_inches="tight", facecolor="white")
            os.replace(temp, target)
            return
        except OSError:
            try:
                if temp.exists():
                    temp.unlink()
            except OSError:
                pass
            time.sleep(0.2 * (attempt + 1))
    raise RuntimeError(f"could not write {target}")


def main() -> int:
    p1 = draw_pipeline()
    p2 = draw_boundary_search()
    print(f"written: {p1}")
    print(f"written: {p2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
