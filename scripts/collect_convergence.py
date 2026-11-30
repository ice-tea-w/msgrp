"""采集各算法的 anytime 曲线（每次刷新最优的 (评估次数, 成本)）。

输出给 ``scripts/paper_figures.py`` 画收敛图用。与 ``study_baselines.py`` 共用
同一套参数与评估器；只额外保存 ``SearchResult.history``。

用法::

    python scripts/collect_convergence.py --evals 2000 --seeds 0 1
    python scripts/collect_convergence.py --instance data/one_pass_100_k10.json \\
        --evals 5000 --seeds 0 1 2 --out results/paper/convergence_k10.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from msgrp.core.cost_models import COST_MODELS  # noqa: E402
from msgrp.data.io import load_instance  # noqa: E402
from msgrp.decomposition.interfaces import CLUSTERERS  # noqa: E402
from msgrp.evaluation.pipeline import Evaluator  # noqa: E402
from msgrp.search import SEARCHERS, Budget  # noqa: E402

ARMS: "Dict[str, tuple[str, Dict[str, Any]]]" = {
    "GA": ("ga", {"popsize": 20, "pc": 0.9, "pm": 0.2, "elite": 2}),
    "ACO": ("aco_flat", {"ant_count": 32, "beta": 3.0, "evaporation": 0.3}),
    "ABC": ("abc", {"psize": 10, "limit": 20}),
    "SA": ("sa", {"t0_ratio": 0.05, "t_end_ratio": 5e-4, "reheat_after": 200}),
    "V2": (
        "block_islands_v2",
        {
            "max_islands": 12,
            "max_size": 2,
            "evals_per_island": 50,
            "sizing": "racing",
            "crossover_rate": 0.0,
            "max_generations": 100000,
        },
    ),
    "DUTTA": ("dutta", {}),
    "TONG": ("tong", {}),
    "HGA": ("hga", {}),
    "VRDABC": ("vrdabc", {}),
    "AEDGA": ("aedga", {}),
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="采集 anytime 曲线")
    parser.add_argument("--instance", default="data/one_pass_100_k10.json")
    parser.add_argument("--regime", default="no_home")
    parser.add_argument("--clusterer", default="cluster_blocks")
    parser.add_argument("--evals", type=int, default=2000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--arms", nargs="+", default=["V2", "SA", "GA", "ACO", "ABC"])
    parser.add_argument("--out", default="results/paper/convergence_k10.json")
    args = parser.parse_args(argv)

    instance = load_instance(args.instance)
    payload: Dict[str, Any] = {
        "instance": args.instance,
        "instance_name": instance.name,
        "regime": args.regime,
        "clusterer": args.clusterer,
        "budget": args.evals,
        "arms": {},
    }
    for arm in args.arms:
        if arm not in ARMS:
            raise SystemExit(f"unknown arm {arm}; choose from {list(ARMS)}")
        name, params = ARMS[arm]
        payload["arms"][arm] = {}
        for seed in args.seeds:
            evaluator = Evaluator(
                instance,
                COST_MODELS.build("euclidean"),
                regime=args.regime,
                clusterer=CLUSTERERS.build({"name": args.clusterer, "params": {"seed": 0}}),
            )
            algorithm = SEARCHERS.build({"name": name, "params": dict(params)})
            started = time.perf_counter()
            result = algorithm.solve(evaluator, Budget(max_evaluations=args.evals, seed=seed))
            elapsed = time.perf_counter() - started
            history: List[List[float]] = [
                [int(evaluation), float(cost)] for evaluation, cost in result.history
            ]
            if history and history[-1][0] < result.evaluations:
                history.append([int(result.evaluations), float(result.best_cost)])
            elif not history:
                history = [[1, float(result.best_cost)]]
            payload["arms"][arm][str(seed)] = {
                "history": history,
                "best_cost": float(result.best_cost),
                "exact_cost": float(result.solution.total_cost) if result.solution else None,
                "evaluations": int(result.evaluations),
                "elapsed_sec": elapsed,
            }
            print(
                f"{arm:<4} seed={seed} best={result.best_cost:10.1f} "
                f"points={len(history):3d} evals={result.evaluations:5d} t={elapsed:.1f}s",
                flush=True,
            )

    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
