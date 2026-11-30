"""“每个块序保留多组个体”的种群设计对照（K=3 基例）。

问题：把每一种块序都配成一个小种群（例如 123 保留 10 个个体、132 保留 10 个、
213 保留 10 个），整体作为一个结构化种群，是否比“每种块序只放 1 个个体”或
“只有一个块序”更好？

七个臂：

* ``A0_boundary``    —— ``boundary_stitched`` 参照；
* ``A1_default``     —— ``block_islands``（K=3 时候选只有 1 个块序）；
* ``P1_equal``       —— v2 全序 + 每块序 1 个个体（预算全给层内链）；
* ``P5_equal``       —— v2 全序 + 每块序 5 个个体；
* ``P10_equal``      —— v2 全序 + 每块序 10 个个体（用户设想的形态）；
* ``P20_equal``      —— v2 全序 + 每块序 20 个个体（广度 vs 深度）；
* ``P10_racing``     —— 同上，开发期按表现重分个体数；
* ``P10_sh``         —— 同上，逐轮砍掉表现差的块序（幸存者保留多组个体）。

所有臂都使用框架默认的停滞规则（``stop_after_stall=8``、``max_kicks=4``、
``max_generations=500``），因此“没用满预算”本身就是算法判定收敛的结果。

用法::

    python scripts/study_islands_population.py
    python scripts/study_islands_population.py --evals 400 2000 5000 --seeds 0 1 2 3 4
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

ARMS: "List[tuple[str, str, Dict[str, Any], bool]]" = [
    ("A0_boundary", "boundary_stitched", {}, True),
    ("A1_default", "block_islands", {}, False),
    (
        "P1_equal",
        "block_islands_v2",
        {"max_islands": 3, "evals_per_island": 5, "sizing": "equal", "max_size": 2, "crossover_rate": 0.0},
        False,
    ),
    (
        "P3_equal",
        "block_islands_v2",
        {"max_islands": 3, "evals_per_island": 5, "sizing": "equal", "max_size": 6, "crossover_rate": 0.0},
        False,
    ),
    (
        "P5_equal",
        "block_islands_v2",
        {"max_islands": 3, "evals_per_island": 5, "sizing": "equal", "max_size": 10, "crossover_rate": 0.0},
        False,
    ),
    (
        "P10_equal",
        "block_islands_v2",
        {"max_islands": 3, "evals_per_island": 5, "sizing": "equal", "max_size": 20, "crossover_rate": 0.0},
        False,
    ),
    (
        "P10_equal_x",
        "block_islands_v2",
        {
            "max_islands": 3,
            "evals_per_island": 5,
            "sizing": "equal",
            "max_size": 20,
            "crossover_rate": 0.3,
        },
        False,
    ),
    (
        "P20_equal",
        "block_islands_v2",
        {"max_islands": 3, "evals_per_island": 5, "sizing": "equal", "max_size": 40, "crossover_rate": 0.0},
        False,
    ),
    (
        "P10_racing",
        "block_islands_v2",
        {"max_islands": 3, "evals_per_island": 5, "sizing": "racing", "max_size": 20, "crossover_rate": 0.0},
        False,
    ),
    (
        "P10_sh",
        "block_islands_v2",
        {
            "max_islands": 3,
            "evals_per_island": 5,
            "sizing": "sh",
            "max_size": 20,
            "warmup_evals": 2,
            "birth": False,
            "revive": False,
            "crossover_rate": 0.0,
        },
        False,
    ),
]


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
) -> Dict[str, Any]:
    evaluator = _evaluator(instance, regime, clusterer)
    algorithm = SEARCHERS.build({"name": name, "params": dict(params)})
    started = time.perf_counter()
    result = algorithm.solve(evaluator, Budget(max_evaluations=budget, seed=seed))
    elapsed = time.perf_counter() - started

    record: Dict[str, Any] = {
        "algorithm": name,
        "params": params,
        "seed": seed,
        "elapsed_sec": elapsed,
        "evaluations": result.evaluations,
        "feasible": result.feasible,
        "cost": None,
        "internal": None,
        "seam": None,
        "gap": None,
        "verified": None,
        "islands": None,
        "initial_size": None,
        "generations": None,
    }
    if not result.feasible or result.solution is None:
        return record

    solution = result.solution
    breakdown = solution.cost_breakdown
    record.update(
        {
            "cost": float(result.best_cost),
            "internal": float(breakdown["internal"]),
            "seam": float(breakdown["connection"]),
            "verified": bool(
                verify_solution(
                    instance, evaluator.cost_model, solution, tables=evaluator.tables
                ).ok
            ),
        }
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

    if name.startswith("block_islands"):
        runtime = result.meta.get("params", {}).get("runtime", {})
        record.update(
            {
                "islands": runtime.get("n_pi_candidates"),
                "initial_size": runtime.get("initial_size"),
                "generations": runtime.get("generations"),
            }
        )
    return record


def _num(value: Any, pattern: str = "{:.1f}") -> str:
    return "-" if value is None else pattern.format(value)


def _table(rows: Sequence[Dict[str, Any]], budget: int) -> str:
    header = (
        f"{'arm':14s}{'mean':>10s}{'best':>10s}{'std':>8s}{'seam':>9s}"
        f"{'evals':>7s}{'t(s)':>7s}{'gap':>8s}{'isl':>5s}{'p0':>4s}{'gen':>5s}{'ok':>4s}"
    )
    lines = [f"budget = {budget}", header, "-" * len(header)]
    for row in rows:
        if row["mean"] is None:
            lines.append(f"{row['arm']:14s}{'INFEASIBLE':>10s}")
            continue
        lines.append(
            f"{row['arm']:14s}{_num(row['mean']):>10s}{_num(row['best']):>10s}"
            f"{_num(row['std']):>8s}{_num(row['seam']):>9s}"
            f"{_num(row['evals'], '{:.0f}'):>7s}{_num(row['seconds'], '{:.2f}'):>7s}"
            f"{_num(row['gap'], '{:.1%}'):>8s}{_num(row['islands'], '{:.0f}'):>5s}"
            f"{_num(row['initial_size'], '{:.0f}'):>4s}"
            f"{_num(row['generations'], '{:.0f}'):>5s}"
            f"{row['verified']:>4}"
        )
    return "\n".join(lines)


def study(
    instance_path: str,
    regime: str,
    clusterer: Dict[str, Any],
    budgets: Sequence[int],
    seeds: Sequence[int],
    bound_name: str,
) -> Dict[str, Any]:
    instance = load_instance(instance_path)
    payload: Dict[str, Any] = {
        "instance": instance_path,
        "regime": regime,
        "clusterer": clusterer,
        "budgets": {},
    }
    for budget in budgets:
        print(f"\n=== budget {budget} ===", flush=True)
        per_arm: List[Dict[str, Any]] = []
        for arm, name, params, deterministic in ARMS:
            runs: List[Dict[str, Any]] = []
            for seed in (seeds[:1] if deterministic else seeds):
                record = _run_one(
                    instance, regime, clusterer, name, params, budget, seed, bound_name
                )
                record["arm"] = arm
                runs.append(record)
                cost = "inf" if record["cost"] is None else f"{record['cost']:.1f}"
                print(
                    f"  {arm:<14} seed={seed} cost={cost:>10} evals={record['evaluations']:<5} "
                    f"t={record['elapsed_sec']:.2f}s isl={record['islands']} p0={record['initial_size']}",
                    flush=True,
                )
            finite = [r["cost"] for r in runs if r["cost"] is not None]
            if deterministic and finite:
                finite = finite * len(seeds)
            per_arm.append(
                {
                    "arm": arm,
                    "algorithm": name,
                    "params": params,
                    "runs": runs,
                    "mean": statistics.fmean(finite) if finite else None,
                    "best": min(finite) if finite else None,
                    "std": statistics.pstdev(finite) if len(finite) > 1 else 0.0,
                    "seam": statistics.fmean(
                        [r["seam"] for r in runs if r["seam"] is not None]
                    )
                    if finite
                    else None,
                    "evals": statistics.fmean([r["evaluations"] for r in runs]),
                    "seconds": statistics.fmean([r["elapsed_sec"] for r in runs]),
                    "gap": statistics.fmean([r["gap"] for r in runs if r["gap"] is not None])
                    if any(r["gap"] is not None for r in runs)
                    else None,
                    "islands": runs[0]["islands"],
                    "initial_size": runs[0]["initial_size"],
                    "generations": runs[0]["generations"],
                    "verified": int(sum(1 for r in runs if r["verified"])),
                }
            )
        payload["budgets"][str(budget)] = per_arm
        print(_table(per_arm, budget), flush=True)
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="每个块序保留多组个体的对照")
    parser.add_argument("--instance", default="data/one_pass_30_k3.json")
    parser.add_argument("--regime", default="no_home")
    parser.add_argument("--clusterer", default="cluster_blocks")
    parser.add_argument("--clusterer-seed", type=int, default=0)
    parser.add_argument("--evals", type=int, nargs="+", default=[400, 2000, 5000])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--bound", default="no_home_mst")
    parser.add_argument("--out", default="results/islands_population")
    args = parser.parse_args(argv)

    payload = study(
        args.instance,
        args.regime,
        {"name": args.clusterer, "params": {"seed": args.clusterer_seed}},
        list(args.evals),
        list(args.seeds),
        args.bound,
    )

    directory = Path(args.out)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "study.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# 每个块序保留多组个体（K=3 基例）",
        "",
        f"- instance: `{payload['instance']}`",
        f"- regime: `{payload['regime']}`",
        f"- clusterer: `{payload['clusterer']}`",
        "",
    ]
    for budget, rows in payload["budgets"].items():
        lines += [f"## budget = {budget}", "", "```", _table(rows, int(budget)), "```", ""]
    (directory / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nwritten: {directory / 'study.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
