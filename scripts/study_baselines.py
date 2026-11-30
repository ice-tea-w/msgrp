"""四类基础启发式 vs 块序种群：统一口径的对比脚本。

臂
--
* ``GA``  —— ``ga``：3 元锦标赛 + OX + swap 变异 + 精英；
* ``ACO`` —— ``aco_flat``：不分簇的纯排列蚁群（每只蚂蚁直接进精确代价）；
* ``ABC`` —— ``abc``：雇佣 / 观察 / 侦察蜂；
* ``SA``  —— ``sa``：排列邻域 + Metropolis 接受 + 按预算降温 + 回火；
* ``V2``  —— ``block_islands_v2``（参照，块序种群，建议参数见下）。

所有臂都只搜索**零件排列**；轮次由聚类器切分，吸盘由阶段 ③ 精确分配
（位掩码 DP + 匈牙利），候选成本统一来自 ``objective(perm)``。

用法::

    python scripts/study_baselines.py
    python scripts/study_baselines.py --evals 2000 5000 --seeds 0 1 2
    python scripts/study_baselines.py --only GA SA --evals 500 --seeds 0
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from msgrp.core.cost_models import COST_MODELS  # noqa: E402
from msgrp.data.io import load_instance  # noqa: E402
from msgrp.decomposition.interfaces import CLUSTERERS  # noqa: E402
from msgrp.evaluation.bounds import LOWER_BOUNDS  # noqa: E402
from msgrp.evaluation.common import partition_from_solution  # noqa: E402
from msgrp.evaluation.metrics import optimality_gap  # noqa: E402
from msgrp.evaluation.pipeline import Evaluator  # noqa: E402
from msgrp.evaluation.verification import verify_solution  # noqa: E402
from msgrp.search import SEARCHERS, Budget  # noqa: E402

ARMS: "List[tuple[str, str, Dict[str, Any]]]" = [
    ("GA", "ga", {"popsize": 20, "pc": 0.9, "pm": 0.2, "elite": 2}),
    ("ACO", "aco_flat", {"ant_count": 32, "beta": 3.0, "evaporation": 0.3}),
    ("ABC", "abc", {"psize": 10, "limit": 20}),
    ("SA", "sa", {"t0_ratio": 0.05, "t_end_ratio": 5e-4, "reheat_after": 200}),
    (
        "V2",
        "block_islands_v2",
        {
            "max_islands": 12,
            "evals_per_island": 50,
            "sizing": "racing",
            "crossover_rate": 0.0,
            "max_generations": 100000,
        },
    ),
    # 文献迁移算法的对照臂（参数用各自实现的默认值；详见 docs/literature_baselines.md）。
    ("DUTTA", "dutta", {}),
    ("TONG", "tong", {}),
    ("HGA", "hga", {}),
    ("VRDABC", "vrdabc", {}),
    ("AEDGA", "aedga", {}),
]

#: 每个实例上已经调好的 V2 配置（来自 islands_v2 / islands_population 的研究）。
#: 不能把 K=3 的 P=10 或 K=10 的 1 个/岛直接套到所有实例。
V2_PRESETS: "Dict[str, Dict[str, Any]]" = {
    "one_pass_30_k3": {
        "max_islands": 3,
        "max_size": 20,
        "sizing": "racing",
        "crossover_rate": 0.0,
        "max_generations": 100000,
    },
    "one_pass_60": {
        "max_islands": 12,
        "evals_per_island": 50,
        "sizing": "racing",
        "crossover_rate": 0.0,
        "max_generations": 100000,
    },
    "one_pass_100_k10": {
        "max_islands": 12,
        "max_size": 2,
        "sizing": "racing",
        "crossover_rate": 0.0,
        "max_generations": 100000,
    },
    "large_168": {
        "max_islands": 12,
        "max_size": 2,
        "sizing": "racing",
        "crossover_rate": 0.0,
        "max_generations": 100000,
    },
}


def _evaluator(instance, regime: str, clusterer: Dict[str, Any]):
    return Evaluator(
        instance,
        COST_MODELS.build("euclidean"),
        regime=regime,
        clusterer=CLUSTERERS.build(clusterer),
    )


def _run_one(
    instance,
    regime: str,
    clusterer: Dict[str, Any],
    name: str,
    params: Dict[str, Any],
    budget: int,
    seed: int,
    bound_name: str,
    time_limit_s: Optional[float] = None,
) -> Dict[str, Any]:
    evaluator = _evaluator(instance, regime, clusterer)
    algorithm = SEARCHERS.build({"name": name, "params": dict(params)})
    started = time.perf_counter()
    result = algorithm.solve(
        evaluator,
        Budget(max_evaluations=budget, time_limit_s=time_limit_s, seed=seed),
    )
    elapsed = time.perf_counter() - started

    record: Dict[str, Any] = {
        "algorithm": name,
        "params": params,
        "seed": seed,
        "elapsed_sec": elapsed,
        "evaluations": result.evaluations,
        "evals_per_sec": (result.evaluations / elapsed) if elapsed > 0 else None,
        "cache_hits": result.cache_hits,
        "feasible": result.feasible,
        "cost": None,
        "exact_cost": None,
        "gap": None,
        "verified": None,
    }
    if not result.feasible or result.solution is None:
        return record

    solution = result.solution
    record["cost"] = float(result.best_cost)
    record["exact_cost"] = float(solution.total_cost)
    record["makespan"] = float(solution.makespan)
    record["verified"] = bool(
        verify_solution(instance, evaluator.cost_model, solution, tables=evaluator.tables).ok
    )
    if bound_name:
        bound = LOWER_BOUNDS.build(bound_name).compute(
            instance,
            evaluator.cost_model,
            partition_from_solution(solution),
            tables=evaluator.tables,
            regime=solution.regime,
        )
        if bound.valid:
            record["gap"] = optimality_gap(bound.value, solution.total_cost)
    return record


def _wilcoxon(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    """配对 Wilcoxon 符号秩检验的 p 值（需要 scipy）。"""
    if len(a) != len(b) or len(a) < 6 or len(set(a) - set(b)) == 0:
        return None
    try:
        from scipy.stats import wilcoxon

        _, pvalue = wilcoxon(a, b)
        return float(pvalue)
    except Exception:  # noqa: BLE001 - 统计是可选项
        return None


def _table(rows: Sequence[Dict[str, Any]], budget: int, reference: Optional[str]) -> str:
    header = (
        f"{'arm':6s}{'mean':>10s}{'best':>10s}{'median':>10s}{'std':>8s}"
        f"{'evals':>7s}{'t(s)':>7s}{'gap':>8s}{'vs_ref':>8s}{'ok':>4s}"
    )
    lines = [f"budget = {budget}", header, "-" * len(header)]
    ref_mean = None
    if reference:
        for row in rows:
            if row["arm"] == reference and row["mean"] is not None:
                ref_mean = row["mean"]
    for row in rows:
        if row["mean"] is None:
            lines.append(f"{row['arm']:6s}{'INFEASIBLE':>10s}")
            continue
        vs_ref = "-"
        if ref_mean and row["mean"] is not None and row["arm"] != reference:
            vs_ref = f"{(row['mean'] - ref_mean) / ref_mean:+.1%}"
        gap_text = "-" if row["gap"] is None else f"{row['gap']:.1%}"
        lines.append(
            f"{row['arm']:6s}{row['mean']:>10.1f}{row['best']:>10.1f}"
            f"{row['median']:>10.1f}{row['std']:>8.1f}{row['evals']:>7.0f}"
            f"{row['seconds']:>7.2f}{gap_text:>8s}{vs_ref:>8s}{row['verified']:>4}"
        )
    return "\n".join(lines)


def study(
    instance_path: str,
    regime: str,
    clusterer: Dict[str, Any],
    budgets: Sequence[int],
    seeds: Sequence[int],
    bound_name: str,
    only: Optional[Sequence[str]] = None,
    time_limit_s: Optional[float] = None,
    v2_params: Optional[Dict[str, Any]] = None,
    sa_schedule_evals: Optional[int] = None,
) -> Dict[str, Any]:
    instance = load_instance(instance_path)
    selected_v2 = dict(
        v2_params
        or V2_PRESETS.get(Path(instance_path).stem)
        or {
            "max_islands": 12,
            "evals_per_island": 50,
            "sizing": "racing",
            "crossover_rate": 0.0,
            "max_generations": 100000,
        }
    )
    arms = []
    for arm_name, algorithm_name, params in ARMS:
        if only is not None and arm_name not in set(only):
            continue
        selected = dict(selected_v2) if arm_name == "V2" else dict(params)
        if arm_name == "SA" and sa_schedule_evals is not None:
            selected["schedule_evals"] = int(sa_schedule_evals)
        arms.append((arm_name, algorithm_name, selected))
    if not arms:
        raise SystemExit(f"没有匹配的臂：{only}；可选：{', '.join(a[0] for a in ARMS)}")

    payload: Dict[str, Any] = {
        "instance": instance_path,
        "instance_name": instance.name,
        "regime": regime,
        "clusterer": clusterer,
        "time_limit_s": time_limit_s,
        "arms": [{"arm": arm, "algorithm": name, "params": params} for arm, name, params in arms],
        "budgets": {},
    }

    for budget in budgets:
        print(f"\n=== budget {budget} ===", flush=True)
        per_arm: List[Dict[str, Any]] = []
        costs_by_arm: Dict[str, List[float]] = {}
        for arm, name, params in arms:
            runs: List[Dict[str, Any]] = []
            for seed in seeds:
                record = _run_one(
                    instance,
                    regime,
                    clusterer,
                    name,
                    params,
                    budget,
                    seed,
                    bound_name,
                    time_limit_s=time_limit_s,
                )
                record["arm"] = arm
                runs.append(record)
                cost = "inf" if record["cost"] is None else f"{record['cost']:.1f}"
                print(
                    f"  {arm:<4} seed={seed} cost={cost:>10} evals={record['evaluations']:<5} "
                    f"t={record['elapsed_sec']:.2f}s",
                    flush=True,
                )
            finite = [r["cost"] for r in runs if r["cost"] is not None]
            costs_by_arm[arm] = finite
            per_arm.append(
                {
                    "arm": arm,
                    "algorithm": name,
                    "params": params,
                    "runs": runs,
                    "mean": statistics.fmean(finite) if finite else None,
                    "best": min(finite) if finite else None,
                    "median": statistics.median(finite) if finite else None,
                    "std": statistics.pstdev(finite) if len(finite) > 1 else 0.0,
                    "evals": statistics.fmean([r["evaluations"] for r in runs]),
                    "seconds": statistics.fmean([r["elapsed_sec"] for r in runs]),
                    "gap": statistics.fmean([r["gap"] for r in runs if r["gap"] is not None])
                    if any(r["gap"] is not None for r in runs)
                    else None,
                    "verified": int(sum(1 for r in runs if r["verified"])),
                }
            )

        # 与参照臂 V2 的逐种子比较（若两者都跑齐了同一种子）
        if "V2" in costs_by_arm and len(costs_by_arm["V2"]) == len(seeds):
            reference = costs_by_arm["V2"]
            for row in per_arm:
                if row["arm"] == "V2":
                    continue
                arm_costs = costs_by_arm.get(row["arm"]) or []
                if len(arm_costs) != len(reference):
                    continue
                deltas = [ref - value for ref, value in zip(reference, arm_costs)]
                row["vs_V2"] = {
                    "mean_delta": statistics.fmean(deltas),
                    "wins": sum(1 for delta in deltas if delta > 0),
                    "ties": sum(1 for delta in deltas if abs(delta) <= 1e-9),
                    "losses": sum(1 for delta in deltas if delta < 0),
                    "wilcoxon_p": _wilcoxon(reference, arm_costs),
                }

        payload["budgets"][str(budget)] = per_arm
        print(_table(per_arm, budget, "V2" if "V2" in costs_by_arm else None), flush=True)
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="基础启发式 vs 块序种群")
    parser.add_argument("--instance", default="data/one_pass_100_k10.json")
    parser.add_argument("--regime", default="no_home")
    parser.add_argument("--clusterer", default="cluster_blocks")
    parser.add_argument("--clusterer-seed", type=int, default=0)
    parser.add_argument("--evals", type=int, nargs="+", default=[2000, 5000])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--bound", default="no_home_mst")
    parser.add_argument(
        "--time-limit",
        type=float,
        default=None,
        help="可选墙钟上限（秒）；与 --evals 同时给时先到者停",
    )
    parser.add_argument(
        "--v2-params-file",
        default=None,
        help="V2 参数的 JSON 文件；比命令行里直接传 JSON 更稳（Windows 引号问题）",
    )
    parser.add_argument(
        "--v2-params",
        default=None,
        help="V2 参数的 JSON 覆盖；默认按实例名取 V2_PRESETS",
    )
    parser.add_argument(
        "--sa-schedule-evals",
        type=int,
        default=None,
        help="等墙钟运行时 SA 的降温步数（按预期评估数设置，避免用 1e6 预算导致不降温）",
    )
    parser.add_argument("--only", nargs="+", default=None, help="只跑这些臂：GA ACO ABC SA V2")
    parser.add_argument("--out", default="results/baselines")
    args = parser.parse_args(argv)

    if args.v2_params_file:
        v2_params = json.loads(
            Path(args.v2_params_file).read_text(encoding="utf-8")
        )
    elif args.v2_params:
        v2_params = json.loads(args.v2_params)
    else:
        v2_params = None

    payload = study(
        args.instance,
        args.regime,
        {"name": args.clusterer, "params": {"seed": args.clusterer_seed}},
        list(args.evals),
        list(args.seeds),
        args.bound,
        args.only,
        time_limit_s=args.time_limit,
        v2_params=v2_params,
        sa_schedule_evals=args.sa_schedule_evals,
    )

    directory = Path(args.out)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "study.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# 基础启发式 vs 块序种群",
        "",
        f"- instance: `{payload['instance']}`",
        f"- regime: `{payload['regime']}`",
        f"- clusterer: `{payload['clusterer']}`",
        "",
        "所有臂都只搜索零件排列；轮次由聚类器切分，吸盘由阶段 ③ 精确分配。",
        "",
    ]
    for budget, rows in payload["budgets"].items():
        lines += [f"## budget = {budget}", "", "```", _table(rows, int(budget), "V2"), "```", ""]
        for row in rows:
            if row.get("vs_V2"):
                stats = row["vs_V2"]
                pvalue = stats["wilcoxon_p"]
                ptext = "n/a" if pvalue is None else f"{pvalue:.3g}"
                lines.append(
                    f"- **{row['arm']} vs V2**：均值差 {stats['mean_delta']:+.1f}，"
                    f"{stats['wins']}胜/{stats['ties']}平/{stats['losses']}负，"
                    f"Wilcoxon p = {ptext}"
                )
        lines.append("")
    (directory / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nwritten: {directory / 'study.json'}")
    print(f"written: {directory / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
