"""认证框架：运行全部自检并报告 PASS/FAIL。

在仓库根目录下运行::

    python scripts/verify_framework.py [--legacy-root <旧项目路径>]

执行的检查（与 ``main()`` 中 ``checks`` 列表一一对应，共 5 项）
--------------------------------------------------------------
1. **几何** —— 向量化 TCP 核与通用的 ``X = T_part ∘ O_cup^{-1}`` 复合结果一致，
   并且能复现先前流程所使用的 legacy 闭式表达式。
2. **精确分配** —— 位掩码 DP 与独立的字典 DP 以及吸盘注入的全枚举结果一致
   （含 home 项与禁忌配对），且贪心策略从不优于它。
3. **端到端最优性 + 认证下界** —— 对极小实例，流程复现出在全部零件吸取顺序、
   轮次切分以及轮次到吸盘组映射上穷举枚举所得的最优解；同时各下界从不超过该最优解。
4. **legacy 复现** —— 若先前项目的文件可用，则逐位重新生成实例，
   并把已发布的各轮次代价重算至 1e-6 精度。
5. **全尺度解校验** —— 在 30 零件数据集上独立重算规划方案，并给出其认证 gap。

退出码为失败检查的个数（0 表示全部通过）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from msgrp.core.cost_models import EuclideanCost  # noqa: E402
from msgrp.core.geometry import (  # noqa: E402
    Pose,
    build_tcp_poses,
    tcp_pose,
    wrap_angle,
)
from msgrp.core.instance import Instance  # noqa: E402
from msgrp.core.paths import cycle_cost  # noqa: E402
from msgrp.core.types import Cup, CupGroup, MotionConfig, Part  # noqa: E402
from msgrp.data import (  # noqa: E402
    LEGACY_PRODUCTION_HOME,
    InstanceConfig,
    generate_instance,
    load_instance,
    load_solution,
)
from msgrp.decomposition.assignment import (  # noqa: E402
    build_pose_tables,
    greedy_segment_assignment,
    solve_segment_assignment,
)
from msgrp.decomposition.clustering import SequentialClusterer  # noqa: E402
from msgrp.decomposition.interfaces import PartitionResult  # noqa: E402
from msgrp.evaluation import (  # noqa: E402
    Evaluator,
    MstRelaxationBound,
    TrivialBound,
    brute_force_plan,
    brute_force_segment_assignment,
    partition_from_solution,
    reference_local_dp,
    verify_solution,
)

DEFAULT_LEGACY_ROOT = (
    Path(__file__).resolve().parents[2] / "机器人多吸盘抓取" / "机器人多吸盘抓取-暑假"
)


# --------------------------------------------------------------------------- #
# 辅助函数
# --------------------------------------------------------------------------- #
def random_instance(
    rng: np.random.Generator, n_parts: int, n_cups: int, n_groups: int
) -> Instance:
    """小规模随机实例，位姿为平面位姿（仅用于测试与认证）。"""
    cups_per_group = n_cups // n_groups
    cups = []
    groups = []
    cup_id = 0
    for group in range(n_groups):
        ids = []
        for _ in range(cups_per_group):
            cups.append(
                Cup(
                    id=cup_id,
                    offset=Pose.translation(
                        float(rng.uniform(-80, 80)), float(rng.uniform(-80, 80)), 0.0
                    ),
                    group_id=group,
                )
            )
            ids.append(cup_id)
            cup_id += 1
        groups.append(CupGroup(id=group, cup_ids=tuple(ids)))
    parts = [
        Part(
            id=index,
            pose=Pose.from_xyz_yaw_deg(
                float(rng.uniform(-200, 200)),
                float(rng.uniform(-200, 200)),
                0.0,
                float(rng.uniform(-180, 180)),
            ),
        )
        for index in range(n_parts)
    ]
    return Instance(
        name=f"random_{n_parts}p_{n_cups}c",
        parts=parts,
        cups=cups,
        cup_groups=groups,
        home=Pose.translation(-250.0, 0.0, 200.0),
        motion=MotionConfig(),
    )


# --------------------------------------------------------------------------- #
# 检查项
# --------------------------------------------------------------------------- #
def check_geometry() -> str:
    """向量化核与通用复合、legacy 闭式表达式三者对比。"""
    rng = np.random.default_rng(0)
    part_poses = [
        Pose.from_xyz_yaw_deg(
            float(rng.uniform(-100, 100)),
            float(rng.uniform(-100, 100)),
            float(rng.uniform(0, 10)),
            float(rng.uniform(-180, 180)),
        )
        for _ in range(8)
    ]
    cup_offsets = [
        Pose.from_xyz_yaw_deg(
            float(rng.uniform(-60, 60)),
            float(rng.uniform(-60, 60)),
            float(rng.uniform(-5, 5)),
            float(rng.uniform(-180, 180)),
        )
        for _ in range(5)
    ]
    positions, yaws = build_tcp_poses(part_poses, cup_offsets)

    worst = 0.0
    for i, part in enumerate(part_poses):
        for j, cup in enumerate(cup_offsets):
            general = tcp_pose(part, cup)
            worst = max(
                worst,
                float(np.max(np.abs(general.position - positions[i, j]))),
                float(np.abs(wrap_angle(general.yaw - yaws[i, j]))),
            )
    if worst > 1e-9:
        raise AssertionError(f"vectorised kernel deviates by {worst:.3e}")

    # legacy 闭式表达式：x = x_i - rx cos t + ry sin t, y = y_i - rx sin t - ry cos t
    part = Pose.from_xyz_yaw_deg(12.0, -34.0, 5.0, 47.0)
    cup = Pose.translation(20.0, -10.0, 3.0)
    theta = np.radians(47.0)
    expected = np.array(
        [
            12.0 + (-20.0 * np.cos(theta) + -10.0 * np.sin(theta)),
            -34.0 + (-20.0 * np.sin(theta) - -10.0 * np.cos(theta)),
            5.0 - 3.0,
        ]
    )
    if not np.allclose(tcp_pose(part, cup).position, expected, atol=1e-9):
        raise AssertionError("legacy closed form mismatch")
    return f"max deviation {worst:.2e} over 8x5 poses; legacy form reproduced"


def check_assignment_exactness() -> str:
    """DP 与参考 DP、暴力枚举、贪心策略三者对比。"""
    rng = np.random.default_rng(1)
    cost_model = EuclideanCost()
    compared = 0
    for _ in range(40):
        n = int(rng.integers(1, 5))
        m = int(rng.integers(n, 6))
        positions = rng.uniform(-100, 100, size=(n, m, 3))
        yaws = rng.uniform(-np.pi, np.pi, size=(n, m))
        allowed = rng.random((n, m)) > 0.15
        for row in range(n):
            if not allowed[row].any():
                allowed[row, int(rng.integers(m))] = True
        entry = rng.uniform(0, 50, size=m)
        exit_costs = rng.uniform(0, 50, size=m)

        fast = solve_segment_assignment(
            cost_model, positions, yaws, allowed, entry=entry, exit_costs=exit_costs
        )
        reference = reference_local_dp(
            cost_model, positions, yaws, allowed, entry=entry, exit_costs=exit_costs
        )
        brute = brute_force_segment_assignment(
            cost_model, positions, yaws, allowed, entry=entry, exit_costs=exit_costs
        )
        if not (
            abs(fast.cost - reference.cost) < 1e-9
            and abs(fast.cost - brute.cost) < 1e-9
            and fast.cup_indices == reference.cup_indices
        ):
            raise AssertionError(
                f"mismatch n={n} m={m}: dp={fast.cost} ref={reference.cost} brute={brute.cost}"
            )
        greedy = greedy_segment_assignment(
            cost_model, positions, yaws, allowed, entry=entry, exit_costs=exit_costs
        )
        if greedy.cost < fast.cost - 1e-9:
            raise AssertionError("greedy beat the exact DP")
        compared += 1
    return f"{compared} random sub-problems: DP == reference == brute force, greedy <= DP"


def check_pipeline_optimality_and_bounds() -> str:
    """流程代价等于穷举最优解；认证下界不超过最优解。"""
    rng = np.random.default_rng(2)
    cost_model = EuclideanCost()
    worst_gap = 0.0
    cases = 0
    for _ in range(6):
        instance = random_instance(rng, n_parts=4, n_cups=4, n_groups=2)
        optimum, reference_solution = brute_force_plan(
            instance, cost_model, round_sizes=(2, 2), max_parts=4
        )
        if reference_solution is None:
            raise AssertionError("brute force found no feasible plan")
        sequence = [
            pid
            for round_solution in reference_solution.rounds
            for pid in round_solution.part_ids
        ]

        evaluator = Evaluator(
            instance, cost_model, clusterer=SequentialClusterer(capacity=2)
        )
        pipeline = evaluator.evaluate(sequence)
        if abs(pipeline.total_cost - optimum) > 1e-6:
            raise AssertionError(
                f"pipeline cost {pipeline.total_cost} != brute-force optimum {optimum}"
            )
        report = verify_solution(instance, cost_model, pipeline)
        if not report.ok:
            raise AssertionError(f"verification failed: {report.messages}")

        partition = PartitionResult(
            segments=tuple(r.part_ids for r in pipeline.rounds),
            group_ids=tuple(r.group_id for r in pipeline.rounds),
        )
        tables = build_pose_tables(instance)
        for bound in (TrivialBound(), MstRelaxationBound()):
            value = bound.compute(instance, cost_model, partition, tables=tables).value
            if value > optimum + 1e-6:
                raise AssertionError(
                    f"bound {bound.name} = {value} exceeds the optimum {optimum}"
                )
        mst_value = MstRelaxationBound().compute(
            instance, cost_model, partition, tables=tables
        ).value
        worst_gap = max(worst_gap, (optimum - mst_value) / max(optimum, 1e-9))
        cases += 1
    return (
        f"{cases} instances: pipeline == exhaustive optimum, both bounds valid "
        f"(worst MST gap {worst_gap:.1%})"
    )


def check_legacy_reproduction(legacy_root: Path) -> str:
    """重新生成 legacy 数据集并重算其已发布的代价。"""
    instance_path = legacy_root / "generated_tool_and_parts.json"
    if not instance_path.exists():
        raise FileNotFoundError(f"legacy dataset not found at {instance_path}")

    legacy = load_instance(instance_path, home=LEGACY_PRODUCTION_HOME)
    regenerated = generate_instance(
        InstanceConfig(
            name="legacy_30",
            seed=42,
            n_groups=5,
            cup_cols=2,
            cup_rows=3,
            part_layout="legacy_uniform",
            field_size=(600.0, 500.0),
            home=LEGACY_PRODUCTION_HOME,
        )
    )
    if (legacy.n_parts, legacy.n_cups) != (regenerated.n_parts, regenerated.n_cups):
        raise AssertionError("regenerated instance differs in size")
    part_delta = float(np.max(np.abs(legacy.part_positions - regenerated.part_positions)))
    cup_delta = float(
        np.max(
            np.abs(
                np.array([c.offset.position for c in legacy.cups])
                - np.array([c.offset.position for c in regenerated.cups])
            )
        )
    )
    if part_delta > 1e-9 or cup_delta > 1e-9:
        raise AssertionError(
            f"regenerated instance differs: parts {part_delta:.2e}, cups {cup_delta:.2e}"
        )

    detail = ""
    result_path = legacy_root / "part_path_result.json"
    if result_path.exists():
        solution = load_solution(result_path)
        evaluator = Evaluator(legacy, EuclideanCost())
        total = 0.0
        for round_solution in solution.rounds:
            positions, yaws = evaluator.round_positions(
                round_solution.part_ids, round_solution.cup_ids
            )
            stored = float(round_solution.meta.get("legacy_cost", 0.0))
            recomputed = cycle_cost(
                evaluator.cost_model,
                positions,
                yaws,
                home_position=legacy.home.position,
                home_yaw=legacy.home.yaw,
            )
            if abs(recomputed - stored) > 1e-6:
                raise AssertionError(
                    f"legacy round {round_solution.index}: {recomputed} != {stored}"
                )
            total += stored
        detail = (
            f"; {len(solution.rounds)} published rounds reproduced "
            f"(total {total:.6f})"
        )
    return f"bit-exact regeneration (parts {part_delta:.1e}, cups {cup_delta:.1e}){detail}"


def check_full_scale_verification() -> str:
    """在 30 零件数据集上规划：对其做校验并求下界。"""
    instance = generate_instance(
        InstanceConfig(
            name="verify_30",
            seed=42,
            n_groups=5,
            cup_cols=2,
            cup_rows=3,
            part_layout="legacy_uniform",
            field_size=(600.0, 500.0),
            home=LEGACY_PRODUCTION_HOME,
        )
    )
    evaluator = Evaluator(instance, EuclideanCost())
    solution = evaluator.evaluate()
    report = verify_solution(instance, evaluator.cost_model, solution)
    if not report.ok:
        raise AssertionError(f"verification failed: {report.messages}")
    bound = MstRelaxationBound().compute(
        instance,
        evaluator.cost_model,
        partition_from_solution(solution),
        tables=evaluator.tables,
    )
    if bound.value > solution.total_cost + 1e-6:
        raise AssertionError("bound above the achieved cost")
    gap = (solution.total_cost - bound.value) / bound.value
    return (
        f"30-part plan: Z = {solution.total_cost:.3f}, LB = {bound.value:.3f}, "
        f"gap = {gap:.1%}, independent verification OK"
    )


# --------------------------------------------------------------------------- #
# 入口点
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    """运行全部检查并打印报告。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-root", default=str(DEFAULT_LEGACY_ROOT))
    args = parser.parse_args(argv)
    legacy_root = Path(args.legacy_root)

    checks: List[Tuple[str, Callable[..., str], tuple]] = [
        ("geometry kernel vs. general composition", check_geometry, ()),
        (
            "exact cup assignment (DP / reference / brute force)",
            check_assignment_exactness,
            (),
        ),
        (
            "end-to-end optimality + certified bounds",
            check_pipeline_optimality_and_bounds,
            (),
        ),
        (
            "legacy dataset + published cost reproduction",
            check_legacy_reproduction,
            (legacy_root,),
        ),
        ("full-scale solution verification", check_full_scale_verification, ()),
    ]

    print("MSGRP framework certification")
    print("=" * 76)
    failures = 0
    for name, func, extra in checks:
        try:
            message = func(*extra)
        except Exception as exc:  # noqa: BLE001 - 报告必须在任何失败下都能存活
            failures += 1
            print(f"FAIL  {name}\n      {type(exc).__name__}: {exc}")
        else:
            print(f"PASS  {name}\n      {message}")
    print("=" * 76)
    print(f"{len(checks) - failures}/{len(checks)} checks passed")
    return failures


if __name__ == "__main__":
    raise SystemExit(main())
