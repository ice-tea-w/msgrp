"""块序种群算法的四臂消融：π 多样性 / 规模自适应 / 方向通道各值多少。

六条臂，同一实例、同一聚类器、同一评估预算、同一批随机种子：

* ``A0_nearest_neighbour``  —— 基线构造；
* ``A1_boundary_stitched``  —— 现有的"块序枚举 + 接缝精化"（对照组）；
* ``A2_single_pi``          —— ``block_islands`` 但只留一个块序（π 多样性 = 0）；
* ``A3_equal_sizing``       —— 有 π 多样性，但所有岛规模恒定（规模自适应 = 0）；
* ``A4_no_orientation``     —— 有 π 多样性与规模自适应，但关闭方向通道；
* ``A5_full``               —— 完整算法（默认参数）。

于是 ``A2→A3→A4→A5`` 逐项打开一个机制，差额就是该机制的贡献。

用法::

    python scripts/study_islands.py                      # 默认 400 次评估、seed 0
    python scripts/study_islands.py --evals 1000 --seeds 0 1 2
    python scripts/study_islands.py --instance data/legacy_30.json --regime per_round
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from msgrp.core.cost_models import COST_MODELS  # noqa: E402
from msgrp.data.io import load_instance  # noqa: E402
from msgrp.decomposition.clustering import CLUSTERERS  # noqa: E402
from msgrp.evaluation.bounds import LOWER_BOUNDS  # noqa: E402
from msgrp.evaluation.common import partition_from_solution  # noqa: E402
from msgrp.evaluation.metrics import optimality_gap  # noqa: E402
from msgrp.evaluation.pipeline import Evaluator  # noqa: E402
from msgrp.evaluation.verification import verify_solution  # noqa: E402
from msgrp.search import SEARCHERS, Budget  # noqa: E402

#: 臂名 -> (算法名, 参数)
ARMS: "List[tuple[str, str, Dict[str, Any]]]" = [
    ("A0_nearest_neighbour", "nearest_neighbour", {}),
    ("A1_boundary_stitched", "boundary_stitched", {}),
    ("A2_single_pi", "block_islands", {"pi_mode": "single"}),
    ("A3_equal_sizing", "block_islands", {"sizing": "equal"}),
    ("A4_no_orientation", "block_islands", {"orientation": "identity"}),
    ("A5_full", "block_islands", {}),
]


def study(
    instance_path: str,
    regime: str,
    clusterer_spec: str,
    cost_model_name: str,
    evals: int,
    seeds: Sequence[int],
    bound_name: Optional[str],
) -> Dict[str, Dict[str, Any]]:
    """执行全部臂并返回 ``{臂名: 汇总}``。"""
    instance = load_instance(instance_path)
    results: Dict[str, Dict[str, Any]] = {}

    for arm_name, algorithm_name, params in ARMS:
        costs: List[float] = []
        internals: List[float] = []
        seams: List[float] = []
        evaluations: List[int] = []
        elapsed: List[float] = []
        gaps: List[float] = []
        verification_failures = 0
        runtime: Dict[str, Any] = {}

        for seed in seeds:
            cost_model = COST_MODELS.build(cost_model_name)
            evaluator = Evaluator(
                instance,
                cost_model,
                regime=regime,
                clusterer=CLUSTERERS.build(clusterer_spec),
            )
            algorithm = SEARCHERS.build({"name": algorithm_name, "params": dict(params)})
            started = time.perf_counter()
            result = algorithm.solve(evaluator, Budget(max_evaluations=evals, seed=seed))
            elapsed.append(time.perf_counter() - started)

            if not result.feasible or result.solution is None:
                costs.append(float("inf"))
                continue

            costs.append(float(result.best_cost))
            breakdown = result.solution.cost_breakdown
            internals.append(float(breakdown["internal"]))
            seams.append(float(breakdown["connection"]))
            evaluations.append(int(result.evaluations))

            report = verify_solution(
                instance, evaluator.cost_model, result.solution, tables=evaluator.tables
            )
            if not report.ok:
                verification_failures += 1

            if bound_name:
                bound = LOWER_BOUNDS.build(bound_name).compute(
                    instance,
                    evaluator.cost_model,
                    partition_from_solution(result.solution),
                    tables=evaluator.tables,
                    regime=result.solution.regime,
                )
                if bound.valid:
                    gaps.append(optimality_gap(bound.value, result.best_cost))

            if algorithm_name == "block_islands":
                runtime = result.meta.get("params", {}).get("runtime", {})

        finite = [cost for cost in costs if np.isfinite(cost)]
        results[arm_name] = {
            "algorithm": algorithm_name,
            "cost": float(np.min(finite)) if finite else float("inf"),
            "mean_cost": float(np.mean(finite)) if finite else float("inf"),
            "std_cost": float(np.std(finite)) if len(finite) > 1 else 0.0,
            "internal": float(np.mean(internals)) if internals else float("nan"),
            "seam": float(np.mean(seams)) if seams else float("nan"),
            "evals": float(np.mean(evaluations)) if evaluations else float("nan"),
            "seconds": float(np.mean(elapsed)) if elapsed else float("nan"),
            "gap": float(np.mean(gaps)) if gaps else float("nan"),
            "verification_failures": verification_failures,
            "islands": runtime.get("n_pi_candidates"),
            "initial_size": runtime.get("initial_size"),
            "generations": runtime.get("generations"),
            "orientation_steps": runtime.get("orientation_steps"),
            "alive": (runtime.get("final") or {}).get("alive"),
        }
    return results


def _format_table(results: Dict[str, Dict[str, Any]], evals: int, seeds: Sequence[int]) -> str:
    header = (
        f"{'arm':22s}{'cost':>10s}{'mean':>10s}{'std':>8s}{'internal':>10s}"
        f"{'seam':>9s}{'evals':>7s}{'t(s)':>7s}{'gap':>8s}{'isl':>5s}{'gen':>5s}{'orient':>7s}"
    )
    lines = [header, "-" * len(header)]
    for name, row in results.items():
        def num(value, pattern="{:.1f}"):
            return "-" if value is None or not np.isfinite(value) else pattern.format(value)

        lines.append(
            f"{name:22s}{num(row['cost']):>10s}{num(row['mean_cost']):>10s}"
            f"{num(row['std_cost']):>8s}{num(row['internal']):>10s}{num(row['seam']):>9s}"
            f"{num(row['evals'], '{:.0f}'):>7s}{num(row['seconds'], '{:.2f}'):>7s}"
            f"{num(row['gap'], '{:.1%}'):>8s}{num(row['islands'], '{:.0f}'):>5s}"
            f"{num(row['generations'], '{:.0f}'):>5s}"
            f"{num(row['orientation_steps'], '{:.0f}'):>7s}"
        )
    lines.append("")
    lines.append(f"budget = {evals} evaluations/run, seeds = {list(seeds)}")
    failures = sum(row["verification_failures"] for row in results.values())
    lines.append(f"verification failures = {failures}")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="block_islands 四臂消融")
    parser.add_argument("--instance", default="data/one_pass_60.json")
    parser.add_argument("--regime", default="no_home", choices=["per_round", "continuous", "no_home"])
    parser.add_argument("--clusterer", default="cluster_blocks")
    parser.add_argument("--cost-model", default="euclidean")
    parser.add_argument("--evals", type=int, default=400)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--bound", default=None, help="可认证下界（no_home 用 no_home_mst）")
    args = parser.parse_args(argv)

    results = study(
        args.instance,
        args.regime,
        args.clusterer,
        args.cost_model,
        args.evals,
        list(args.seeds),
        args.bound,
    )
    print(_format_table(results, args.evals, list(args.seeds)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
