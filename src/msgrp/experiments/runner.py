"""实验运行器：种子循环、预算口径、下界、校验与报告。

运行器落实了使结果具备可比性的方法学纪律：

1. 每个算法都看到**全新的评估器**（独立的缓存与计数器），
   因此评估次数是按单次运行统计的；
2. **预算**随每一个数值一同记录（等评估次数研究与等时间研究是两类不同的
   实验）；
3. 每个产生的解都可以被**独立校验**
   (:func:`msgrp.evaluation.verification.verify_solution`)；
4. 附带**认证下界**及相应的 gap，并显式说明该下界以所报方案的划分为条件。
"""

from __future__ import annotations

import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from ..core.cost_models import COST_MODELS, CostModel
from ..core.instance import Instance
from ..core.solution import Solution
from ..core.types import CostRegime
from ..data.generators import InstanceConfig, generate_instance
from ..data.io import dump_json, load_instance
from ..decomposition.interfaces import (
    ASSIGNERS,
    CLUSTERERS,
    ORDERERS,
    PartitionResult,
)
from ..evaluation.bounds import LOWER_BOUNDS
from ..evaluation.common import partition_from_solution
from ..evaluation.metrics import optimality_gap
from ..evaluation.pipeline import Evaluator
from ..evaluation.verification import verify_solution
from ..search.base import SEARCHERS, Budget
from .config import RunConfig

__all__ = ["run", "build_instance", "make_evaluator", "summarise", "report_table"]


# --------------------------------------------------------------------------- #
# 构造辅助函数
# --------------------------------------------------------------------------- #
def build_instance(config: RunConfig) -> Instance:
    """实例化或加载配置所描述的实例。"""
    if config.instance_path:
        return load_instance(config.instance_path, home=config.home)
    spec = dict(config.instance)
    if config.home is not None:
        spec["home"] = list(config.home)
    if not spec:
        raise ValueError("RunConfig needs either 'instance' or 'instance_path'")
    return generate_instance(InstanceConfig.from_dict(spec))


def make_evaluator(
    instance: Instance, config: RunConfig, variant: Optional[Mapping[str, Any]] = None
) -> Evaluator:
    """为一次运行构建评估器（阶段 1-3 + 记账）。

    ``variant`` 可以覆盖 ``cost_model``、``regime``、``clusterer``、
    ``orderer`` 与 ``assigner``；吸盘分配的精确对贪心研究（V0..V3）
    正是以单个配置表达这种覆盖的方式。
    """
    overrides = dict(variant or {})
    cost_model: CostModel = COST_MODELS.build(
        overrides.get("cost_model", config.cost_model)
    )
    return Evaluator(
        instance,
        cost_model,
        regime=overrides.get("regime", config.regime) or CostRegime.PER_ROUND,
        clusterer=CLUSTERERS.build(overrides.get("clusterer", config.clusterer))
        if overrides.get("clusterer", config.clusterer)
        else None,
        orderer=ORDERERS.build(overrides.get("orderer", config.orderer))
        if overrides.get("orderer", config.orderer)
        else None,
        assigner=ASSIGNERS.build(overrides.get("assigner", config.assigner))
        if overrides.get("assigner", config.assigner)
        else None,
    )


def make_exact_evaluator(instance: Instance, config: RunConfig) -> Evaluator:
    """精确参考流水线：划分/排序语义相同，但使用精确分配器。

    用于对（可能是贪心的）变体所返回的序列重新打分，
    使各变体在同一函数上比较：即它们所产生的方案的真实成本。
    """
    return Evaluator(
        instance,
        COST_MODELS.build(config.cost_model),
        regime=config.regime or CostRegime.PER_ROUND,
        clusterer=CLUSTERERS.build(config.clusterer) if config.clusterer else None,
        orderer=ORDERERS.build(config.orderer) if config.orderer else None,
        assigner=None,  # 默认分配器即为精确分配器
    )


def _algorithm_spec(config: RunConfig, spec: Any) -> Any:
    """把逐算法的参数覆盖合并进算法规格。"""
    name = spec if isinstance(spec, str) else (spec or {}).get("name")
    overrides = dict(config.algorithm_params.get(name, {}))
    if not overrides:
        return spec
    if isinstance(spec, str):
        return {"name": spec, "params": overrides}
    merged = dict(spec)
    params = dict(merged.get("params", {}))
    params.update(overrides)
    merged["params"] = params
    return merged


# --------------------------------------------------------------------------- #
# 下界
# --------------------------------------------------------------------------- #
def _bound_for_solution(
    instance: Instance,
    evaluator: Evaluator,
    solution: Solution,
    bound_spec: Any,
) -> Dict[str, Any]:
    """所报方案的认证下界（以该方案的划分为条件）。"""
    partition = partition_from_solution(solution)
    bound = LOWER_BOUNDS.build(bound_spec)
    result = bound.compute(
        instance,
        evaluator.cost_model,
        partition,
        tables=evaluator.tables,
        regime=solution.regime or evaluator.regime,
    )
    payload = {
        "method": result.method,
        "value": result.value,
        "valid": result.valid,
        "per_round": list(result.per_round),
        "conditional_on": (
            "the partition of the reported solution (and its cup-group map); the "
            "no_home global term needs nothing beyond the instance"
            if result.valid
            else "n/a: the bound is not applicable to this cost regime"
        ),
        "gap": optimality_gap(result.value, solution.total_cost),
        "notes": result.notes,
    }
    return payload


# --------------------------------------------------------------------------- #
# 运行器
# --------------------------------------------------------------------------- #
def run(
    config: "RunConfig | Mapping[str, Any]",
    *,
    output_dir: Optional[str] = None,
    write: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """执行一次实验并返回完整的结果负载。

    参数
    ----------
    config:
        :class:`RunConfig` 或其映射形式。
    output_dir:
        覆盖 ``config.output_dir``。
    write:
        写出 ``<output_dir>/<name>.json``（内嵌配置）与
        ``<output_dir>/<name>.config.json``。
    verbose:
        打印汇总表格。
    """
    cfg = config if isinstance(config, RunConfig) else RunConfig.from_dict(config)
    instance = build_instance(cfg)
    started = time.perf_counter()
    exact_evaluator = make_exact_evaluator(instance, cfg) if cfg.reevaluate_exact else None

    variants: List[Mapping[str, Any]] = list(cfg.variants) or [{"name": "default"}]
    runs: List[Dict[str, Any]] = []
    for variant in variants:
        variant_name = str(variant.get("name", "default"))
        for spec in cfg.algorithms:
            full_spec = _algorithm_spec(cfg, spec)
            name = full_spec if isinstance(full_spec, str) else full_spec.get("name", "?")
            for seed in cfg.seeds:
                algorithm = SEARCHERS.build(full_spec)
                evaluator = make_evaluator(instance, cfg, variant)
                budget = Budget(
                    max_evaluations=cfg.max_evaluations,
                    time_limit_s=cfg.time_limit_s,
                    seed=seed,
                    label=f"{variant_name}/{name}@{seed}",
                )
                result = algorithm.solve(evaluator, budget)

                record: Dict[str, Any] = {
                    "variant": variant_name,
                    "algorithm": name,
                    "algorithm_spec": full_spec if not isinstance(full_spec, str) else {"name": full_spec},
                    "seed": seed,
                    "feasible": result.feasible,
                    "best_cost": None if not result.feasible else result.best_cost,
                    "makespan": None if not result.feasible else result.solution.makespan,
                    "evaluations": result.evaluations,
                    "cache_hits": result.cache_hits,
                    "elapsed_sec": result.elapsed,
                    "best_sequence": list(result.best_sequence),
                    "budget": result.budget,
                }
                if result.feasible and result.solution is not None:
                    record["rounds"] = [
                        {
                            "round": round_solution.index,
                            "group_id": round_solution.group_id,
                            "part_ids": list(round_solution.part_ids),
                            "cup_ids": list(round_solution.cup_ids),
                            "cost": round_solution.cost,
                        }
                        for round_solution in result.solution.rounds
                    ]
                    record["cost_detail"] = result.solution.cost_breakdown
                    record["balance"] = {
                        "makespan": result.solution.makespan,
                        "balance_ratio": result.solution.balance_ratio,
                        "round_costs": [r.cost for r in result.solution.rounds],
                    }

                    # --- 用精确分配器重新打分（跨变体的公平比较基准）
                    scoring_solution = result.solution
                    if exact_evaluator is not None:
                        scoring_solution = exact_evaluator.evaluate(result.best_sequence)
                        record["exact_cost"] = (
                            scoring_solution.total_cost if scoring_solution.feasible else None
                        )
                        record["reported_minus_exact"] = (
                            None
                            if not scoring_solution.feasible
                            else float(result.best_cost) - float(scoring_solution.total_cost)
                        )

                    if cfg.verify:
                        report = verify_solution(
                            instance,
                            evaluator.cost_model,
                            scoring_solution,
                            tables=evaluator.tables,
                        )
                        record["verification"] = report.as_dict()
                    if cfg.compute_bound:
                        record["bound"] = _bound_for_solution(
                            instance, evaluator, scoring_solution, cfg.bound
                        )
                runs.append(record)
                if verbose:
                    cost = record["best_cost"]
                    print(
                        f"  {variant_name:<10} {name:<22} seed={seed:<3} cost="
                        f"{'inf' if cost is None else f'{cost:.3f}':>12} "
                        f"evals={record['evaluations']:<6} "
                        f"t={record['elapsed_sec']:.2f}s"
                        + (
                            f" gap={record.get('bound', {}).get('gap', float('nan')):.2%}"
                            if record.get("bound")
                            else ""
                        )
                    )

    summary = summarise(runs)
    payload = {
        "name": cfg.name,
        "tag": cfg.tag,
        "executed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": time.perf_counter() - started,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "config": cfg.to_dict(),
        "instance": instance.describe(),
        "runs": runs,
        "summary": summary,
    }

    if write:
        directory = Path(output_dir or cfg.output_dir)
        dump_json(payload, directory / f"{cfg.name}.json")
        dump_json(cfg.to_dict(), directory / f"{cfg.name}.config.json")

    if verbose:
        print(report_table(summary))
    return payload


def summarise(runs: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """按 (variant, algorithm) 在种子上汇总的统计量。

    当只运行了名为 ``default`` 的单一变体时，键为算法名称，
    否则为 ``"<variant>/<algorithm>"``。
    """
    composite = any(str(record.get("variant", "default")) != "default" for record in runs)
    grouped: Dict[str, List[Mapping[str, Any]]] = {}
    for record in runs:
        algorithm = str(record.get("algorithm", "?"))
        key = f"{record.get('variant', 'default')}/{algorithm}" if composite else algorithm
        grouped.setdefault(key, []).append(record)

    summary: Dict[str, Dict[str, Any]] = {}
    for name, records in grouped.items():
        costs = [
            float(record["best_cost"])
            for record in records
            if record.get("best_cost") is not None
        ]
        exact_costs = [
            float(record["exact_cost"])
            for record in records
            if record.get("exact_cost") is not None
        ]
        deltas = [
            float(record["reported_minus_exact"])
            for record in records
            if record.get("reported_minus_exact") is not None
        ]
        gaps = [
            float(record["bound"]["gap"])
            for record in records
            if record.get("bound") and record["bound"].get("gap") is not None
        ]
        summary[name] = {
            "n_runs": len(records),
            "n_feasible": len(costs),
            "best": min(costs) if costs else None,
            "mean": statistics.fmean(costs) if costs else None,
            "std": statistics.pstdev(costs) if len(costs) > 1 else 0.0 if costs else None,
            "worst": max(costs) if costs else None,
            # 比较基准：所产生序列的精确成本
            "best_exact": min(exact_costs) if exact_costs else None,
            "mean_exact": statistics.fmean(exact_costs) if exact_costs else None,
            "std_exact": statistics.pstdev(exact_costs) if len(exact_costs) > 1 else 0.0 if exact_costs else None,
            "mean_reported_minus_exact": statistics.fmean(deltas) if deltas else None,
            "mean_evaluations": statistics.fmean(
                [float(record["evaluations"]) for record in records]
            )
            if records
            else None,
            "mean_elapsed_sec": statistics.fmean(
                [float(record["elapsed_sec"]) for record in records]
            )
            if records
            else None,
            "mean_gap": statistics.fmean(gaps) if gaps else None,
            "verification_failures": sum(
                1
                for record in records
                if record.get("verification") and not record["verification"]["ok"]
            ),
        }
    return summary


def report_table(summary: Mapping[str, Mapping[str, Any]]) -> str:
    """把汇总渲染为纯文本表格。

    ``exact`` 各列是公平的比较基准：它们是每个变体所产生序列的真实成本，
    由精确分配器重新打分得到。
    """
    header = (
        f"{'key':<32}{'runs':>5}{'best':>11}{'best_exact':>12}{'mean_exact':>12}"
        f"{'std':>10}{'evals':>8}{'time(s)':>9}{'gap':>9}"
    )
    lines = [header, "-" * len(header)]
    for name, stats in summary.items():
        def fmt(value: Any, pattern: str = "{:.1f}") -> str:
            return "-" if value is None else pattern.format(value)

        lines.append(
            f"{name:<32}{stats['n_runs']:>5}{fmt(stats['best']):>11}"
            f"{fmt(stats['best_exact']):>12}{fmt(stats['mean_exact']):>12}"
            f"{fmt(stats['std_exact']):>10}"
            f"{fmt(stats['mean_evaluations'], '{:.0f}'):>8}"
            f"{fmt(stats['mean_elapsed_sec'], '{:.2f}'):>9}"
            f"{fmt(stats['mean_gap'], '{:.1%}'):>9}"
        )
    return "\n".join(lines)
