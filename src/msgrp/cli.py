"""MSGRP 框架的命令行接口。

示例
----
.. code-block:: console

    python -m msgrp registries
    python -m msgrp gen --name legacy30 --config configs/instance_legacy30.json --out data/legacy30.json
    python -m msgrp describe --instance data/legacy30.json
    python -m msgrp plan --instance data/legacy30.json --clusterer balanced_kmeans --out results/plan.json
    python -m msgrp search --instance data/legacy30.json --algorithm insertion_local_search --evals 200 --seeds 0 1 2
    python -m msgrp experiment --config configs/experiment_smoke.json
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .core.cost_models import COST_MODELS
from .core.instance import Instance
from .core.solution import Solution
from .core.types import CostRegime
from .data.generators import (
    CUP_LAYOUTS,
    FORBIDDEN_RULES,
    PART_LAYOUTS,
    InstanceConfig,
    generate_instance,
)
from .data.io import (
    dump_json,
    load_config,
    load_instance,
    save_instance,
    save_solution,
)
from .decomposition.interfaces import ASSIGNERS, CLUSTERERS, ORDERERS
from .evaluation.bounds import LOWER_BOUNDS
from .evaluation.common import partition_from_solution
from .evaluation.metrics import optimality_gap
from .evaluation.pipeline import Evaluator
from .evaluation.verification import verify_solution
from .experiments.config import RunConfig
from .experiments.runner import report_table, run as run_experiment
from .search.base import SEARCHERS, Budget

__all__ = ["main", "build_parser"]


# --------------------------------------------------------------------------- #
# 辅助函数
# --------------------------------------------------------------------------- #
def _print_registries() -> None:
    families = (
        ("cost models", COST_MODELS),
        ("cup layouts", CUP_LAYOUTS),
        ("part layouts", PART_LAYOUTS),
        ("feasibility rules", FORBIDDEN_RULES),
        ("clusterers", CLUSTERERS),
        ("orderers", ORDERERS),
        ("cup assigners", ASSIGNERS),
        ("lower bounds", LOWER_BOUNDS),
        ("search algorithms", SEARCHERS),
    )
    for title, registry in families:
        print(f"\n{title} [{registry.kind}]")
        for name, doc in registry.summary().items():
            print(f"  {name:<22} {doc}")


def _parse_params(text: Optional[str]) -> Dict[str, Any]:
    """把 ``--params`` 的文本解析成字典，尽量容忍命令行引号被吞掉的情况。

    依次尝试四种写法（第 4 种专门为 Windows PowerShell 准备——PowerShell 调用原生
    程序时会剥掉参数里的双引号，``--params '{"popsize": 12}'`` 到达程序时已变成
    ``{popsize: 12}``）：

    1. 严格 JSON：``{"psize": 10}``
    2. Python 字面量：``{'psize': 10}``
    3. **裸键 JSON**（把键名补上引号）：``{psize: 10, selfevo: 20}``
    4. ``key=value[,key=value]``（可带外层花括号）：``{psize=10, save_age=30}``；
       值先按 JSON 解析，失败则按字符串处理，因此 ``flag=true`` 也能用。

    在 PowerShell 里建议这样写（单引号防止被当成脚本块）：``--params '{psize=10}'``。
    """
    raw = (text or "").strip()
    if not raw or raw in ("{}", "None"):
        return {}

    for parser in (json.loads, ast.literal_eval, _parse_relaxed_json):
        try:
            parsed = parser(raw)
        except (ValueError, SyntaxError, TypeError):
            continue
        if isinstance(parsed, dict):
            return dict(parsed)

    body = raw.strip().strip("{}")
    params: Dict[str, Any] = {}
    for chunk in body.split(","):
        if not chunk.strip():
            continue
        if "=" not in chunk:
            raise SystemExit(
                f"--params 无法解析：{text!r}；"
                "支持 JSON、Python 字面量、裸键 JSON 或 key=value 四种写法"
            )
        key, _, value = chunk.partition("=")
        value = value.strip()
        try:
            params[key.strip()] = json.loads(value)
        except ValueError:
            params[key.strip()] = value
    return params


#: 匹配"裸键"：`{psize: 10}` 或 `{psize,` 里的键名（JSON 要求键必须加引号）
_BARE_KEY = re.compile(r"([{,]\s*)([A-Za-z_][A-Za-z0-9_\-]*)(\s*:)")


def _parse_relaxed_json(text: str) -> Dict[str, Any]:
    """给裸键补上引号后再按 JSON 解析（容忍命令行吞掉双引号）。"""
    return json.loads(_BARE_KEY.sub(r'\1"\2"\3', text))


def _build_instance(args: argparse.Namespace) -> Instance:
    if getattr(args, "instance", None):
        return load_instance(args.instance, home=getattr(args, "home", None))
    if getattr(args, "config", None):
        data = load_config(args.config)
        if "instance" in data and "name" in data and "parts" not in data:
            data = data["instance"]
        return generate_instance(InstanceConfig.from_dict(data))
    raise SystemExit("provide --instance <path> or --config <instance config>")


def _make_evaluator(instance: Instance, args: argparse.Namespace) -> Evaluator:
    return Evaluator(
        instance,
        COST_MODELS.build(args.cost_model),
        regime=CostRegime.from_value(args.regime),
        clusterer=CLUSTERERS.build(args.clusterer) if args.clusterer else None,
        orderer=ORDERERS.build(args.orderer) if args.orderer else None,
        assigner=ASSIGNERS.build(args.assigner) if args.assigner else None,
    )


def _print_solution(instance: Instance, evaluator: Evaluator, solution: Solution) -> None:
    print(f"instance      : {instance.name} ({instance.n_parts} parts, {instance.n_cups} cups)")
    print(f"pipeline      : {json.dumps(evaluator.describe(), ensure_ascii=False)}")
    if not solution.feasible:
        print("result        : INFEASIBLE (no capacity-feasible cup assignment)")
        return
    detail = solution.cost_breakdown
    print(f"rounds        : {solution.n_rounds}")
    print(
        "cost          : "
        + ", ".join(f"{key}={value:.3f}" for key, value in detail.items())
    )
    print(f"makespan      : {solution.makespan:.3f}")
    for round_solution in solution.rounds:
        print(
            f"  round {round_solution.index}: group={round_solution.group_id} "
            f"cost={round_solution.cost:.3f} "
            f"parts={list(round_solution.part_ids)}"
        )


def _optional_plot(instance: Instance, solution: Optional[Solution], target: str) -> None:
    import matplotlib.pyplot as plt

    from .viz.plots import plot_instance, plot_solution, save_figure

    figure, axes = plt.subplots(figsize=(7, 6))
    if solution is None or not solution.feasible:
        plot_instance(instance, ax=axes)
    else:
        plot_solution(instance, solution, ax=axes)
    print(f"figure        : {save_figure(figure, target)}")


def _optional_seam_plot(
    instance: Instance, solution: Optional[Solution], target: str, *, u2: int
) -> None:
    """按簇着色 + 同色深色标记接缝调优零件（见 ``viz.plot_cluster_seams``）。"""
    if solution is None or not solution.feasible:
        print("figure        : skipped (no feasible solution to plot)")
        return
    try:
        from .viz.plots import plot_cluster_seams, save_figure
    except ImportError as exc:  # pragma: no cover - 取决于运行环境
        print(f"figure        : skipped ({exc})")
        return
    axes = plot_cluster_seams(instance, solution, u2=u2)
    print(f"figure        : {save_figure(axes[0].figure, target)}")
    print(f"                clusters = {solution.n_rounds}, u/2 = {u2}")


# --------------------------------------------------------------------------- #
# 子命令
# --------------------------------------------------------------------------- #
def _cmd_registries(args: argparse.Namespace) -> int:
    _print_registries()
    return 0


def _cmd_gen(args: argparse.Namespace) -> int:
    if args.config:
        config = InstanceConfig.from_dict(load_config(args.config))
    else:
        config = InstanceConfig(
            name=args.name,
            seed=args.seed,
            cup_layout=args.cup_layout,
            n_groups=args.n_groups,
            cup_cols=args.cup_cols,
            cup_rows=args.cup_rows,
            part_layout=args.part_layout,
            n_parts=args.n_parts,
            field_size=(args.field_len, args.field_wide),
            home=tuple(args.home) if args.home else None,
        )
    instance = generate_instance(config)
    print(json.dumps(instance.describe(), ensure_ascii=False, indent=2))
    if args.out:
        print(f"written       : {save_instance(instance, args.out)}")
    return 0


def _cmd_describe(args: argparse.Namespace) -> int:
    instance = _build_instance(args)
    print(json.dumps(instance.describe(), ensure_ascii=False, indent=2))
    issues = instance.problems()
    print(f"validation    : {'OK' if not issues else issues}")
    return 0


def _cmd_plan(args: argparse.Namespace) -> int:
    instance = _build_instance(args)
    evaluator = _make_evaluator(instance, args)
    solution = evaluator.evaluate()
    _print_solution(instance, evaluator, solution)

    if solution.feasible:
        if args.bound:
            # 用**方案本身**的轮次+吸盘组映射构造划分：界对组映射条件化时更紧，
            # 直接用聚类器的输出会退化成"对全部吸盘取最小"。
            bound = LOWER_BOUNDS.build(args.bound).compute(
                instance,
                evaluator.cost_model,
                partition_from_solution(solution),
                tables=evaluator.tables,
                regime=solution.regime or evaluator.regime,
            )
            gap = optimality_gap(bound.value, solution.total_cost)
            condition = bound.notes.get(
                "conditional_on",
                "conditional on this plan's partition and cup-group map",
            )
            print(
                f"bound         : {bound.method} = {bound.value:.3f} "
                f"(valid={bound.valid}), gap = {gap:.2%} [{condition}]"
            )
            if not bound.valid:
                reason = bound.notes.get("reason", "not applicable to this regime")
                print(f"                inactive: {reason}")
        if args.verify:
            report = verify_solution(
                instance, evaluator.cost_model, solution, tables=evaluator.tables
            )
            print(f"verification  : {'OK' if report.ok else report.messages}")
        if args.out:
            print(f"written       : {save_solution(solution, args.out)}")
    if args.plot:
        _optional_plot(instance, solution, args.plot)
    if args.plot_seams:
        _optional_seam_plot(instance, solution, args.plot_seams, u2=args.seam_u2)
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    instance = _build_instance(args)
    summary_rows: List[Dict[str, Any]] = []
    best_solution: Optional[Solution] = None
    best_cost = float("inf")
    algorithm_params = _parse_params(args.params)
    for algorithm_name in args.algorithm:
        for seed in args.seeds:
            evaluator = _make_evaluator(instance, args)
            algorithm = SEARCHERS.build(
                {"name": algorithm_name, "params": algorithm_params}
            )
            budget = Budget(
                max_evaluations=args.evals, time_limit_s=args.time_limit, seed=seed
            )
            result = algorithm.solve(evaluator, budget)
            cost = "inf" if not result.feasible else f"{result.best_cost:.3f}"
            print(
                f"{algorithm_name:<24} seed={seed:<3} cost={cost:>12} "
                f"evals={result.evaluations:<6} cache={result.cache_hits:<6} "
                f"t={result.elapsed:.2f}s"
            )
            summary_rows.append(result.as_dict(include_solution=False))
            if result.feasible and result.best_cost < best_cost:
                best_cost = float(result.best_cost)
                best_solution = result.solution
    if args.out:
        dump_json({"runs": summary_rows}, args.out)
        print(f"written       : {args.out}")
        if best_solution is not None:
            solution_path = Path(args.out).with_name(Path(args.out).stem + ".solution.json")
            print(f"written       : {save_solution(best_solution, solution_path)}")
    return 0


def _cmd_experiment(args: argparse.Namespace) -> int:
    config = RunConfig.from_dict(load_config(args.config))
    if args.out_dir:
        config.output_dir = args.out_dir
    if args.evals is not None:
        config.max_evaluations = args.evals
    payload = run_experiment(config, verbose=not args.quiet)
    if args.quiet:
        print(report_table(payload["summary"]))
    return 0


# --------------------------------------------------------------------------- #
# 解析器
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    """构建参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="msgrp",
        description="Multi-Suction Gripper Routing Problem research framework",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("registries", help="list every registered strategy").set_defaults(
        func=_cmd_registries
    )

    gen = sub.add_parser("gen", help="generate an instance")
    gen.add_argument("--config", help="instance JSON configuration")
    gen.add_argument("--name", default="instance")
    gen.add_argument("--seed", type=int, default=42)
    gen.add_argument("--cup-layout", dest="cup_layout", default="legacy_spiral")
    gen.add_argument("--n-groups", dest="n_groups", type=int, default=5)
    gen.add_argument("--cup-cols", dest="cup_cols", type=int, default=2)
    gen.add_argument("--cup-rows", dest="cup_rows", type=int, default=3)
    gen.add_argument("--part-layout", dest="part_layout", default="legacy_uniform")
    gen.add_argument("--n-parts", dest="n_parts", type=int, default=None)
    gen.add_argument("--field-len", dest="field_len", type=float, default=600.0)
    gen.add_argument("--field-wide", dest="field_wide", type=float, default=500.0)
    gen.add_argument("--home", type=float, nargs=3, default=None)
    gen.add_argument("--out", help="where to write the instance JSON")
    gen.set_defaults(func=_cmd_gen)

    describe = sub.add_parser("describe", help="summarise an instance")
    describe.add_argument("--instance")
    describe.add_argument("--config")
    describe.add_argument("--home", type=float, nargs=3, default=None)
    describe.set_defaults(func=_cmd_describe)

    for name, handler, help_text in (
        ("plan", _cmd_plan, "build and score one plan (all three stages)"),
        ("search", _cmd_search, "run search algorithms under a budget"),
    ):
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("--instance")
        cmd.add_argument("--config")
        cmd.add_argument("--home", type=float, nargs=3, default=None)
        cmd.add_argument("--cost-model", dest="cost_model", default="euclidean")
        cmd.add_argument("--regime", default="per_round")
        cmd.add_argument("--clusterer", default=None)
        cmd.add_argument("--orderer", default=None)
        cmd.add_argument("--assigner", default=None)
        cmd.add_argument("--out", default=None)
        cmd.set_defaults(func=handler)
        if name == "plan":
            cmd.add_argument("--bound", default="mst_relaxation")
            cmd.add_argument("--no-verify", dest="verify", action="store_false")
            cmd.add_argument("--plot", default=None)
            cmd.add_argument("--plot-seams", dest="plot_seams", default=None,
                             help="按簇着色并标出接缝调优零件的图（需要 matplotlib）")
            cmd.add_argument("--seam-u2", dest="seam_u2", type=int, default=2,
                             help="每侧接缝调优零件数 u/2（默认 2，即 u=4）")
        else:
            cmd.add_argument("--algorithm", nargs="+", default=["nearest_neighbour"])
            cmd.add_argument("--params", default="{}")
            cmd.add_argument("--evals", type=int, default=200)
            cmd.add_argument("--time-limit", dest="time_limit", type=float, default=None)
            cmd.add_argument("--seeds", type=int, nargs="+", default=[0])

    experiment = sub.add_parser("experiment", help="run a configured experiment")
    experiment.add_argument("--config", required=True)
    experiment.add_argument("--out-dir", dest="out_dir", default=None)
    experiment.add_argument("--evals", type=int, default=None)
    experiment.add_argument("--quiet", action="store_true")
    experiment.set_defaults(func=_cmd_experiment)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``msgrp`` 控制台脚本的入口函数。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
