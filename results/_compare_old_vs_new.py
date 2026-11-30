"""对照：改造前的解（从历史结果里取回）vs 改造后在不同预算下的表现。

改造前那次运行的 ``best_sequence`` 存在 ``results/boundary/boundary_vs_baseline.json``
里，可以直接用当前评估器重算，作为"改造前"的可靠参照（评估器本身没改）。
"""

import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from msgrp.core.cost_models import EuclideanCost
from msgrp.data import load_instance
from msgrp.decomposition.clustering import ClusterBlockClusterer
from msgrp.evaluation import Evaluator, verify_solution
from msgrp.search import SEARCHERS, Budget

INSTANCE = "data/one_pass_60.json"
OLD_RUNS = Path("results/boundary/boundary_vs_baseline.json")


def seam_report(instance, evaluator, solution):
    """(接缝合计, 固定当前吸盘下的可实现合计, 倍率)。"""
    tables = evaluator.tables
    cup_of = {
        int(p): int(c)
        for r in solution.rounds
        for p, c in zip(r.part_ids, r.cup_ids)
    }

    def step(a, b):
        pa = tables.positions[instance.part_index(a), cup_of[a]]
        pb = tables.positions[instance.part_index(b), cup_of[b]]
        return float(np.linalg.norm(pa - pb))

    realized = sum(float(r.connection) for r in solution.rounds[1:])
    achievable = 0.0
    for i in range(len(solution.rounds) - 1):
        left, right = solution.rounds[i], solution.rounds[i + 1]
        achievable += min(step(a, b) for a in left.part_ids for b in right.part_ids)
    return realized, achievable, realized / max(achievable, 1e-9)


def main():
    instance = load_instance(INSTANCE)

    def fresh():
        return Evaluator(
            instance,
            EuclideanCost(),
            regime="no_home",
            clusterer=ClusterBlockClusterer(seed=0),
        )

    print("=" * 96)
    print("改造前（历史结果里的最优序列，用当前评估器重算）")
    payload = json.loads(OLD_RUNS.read_text(encoding="utf-8"))
    record = next(
        r for r in payload["runs"] if r["algorithm"] == "boundary_stitched"
    )
    evaluator = fresh()
    old_solution = evaluator.evaluate(record["best_sequence"])
    old_seam, old_ach, old_ratio = seam_report(instance, evaluator, old_solution)
    print(
        "  Z=%.1f  internal=%.1f  seam=%.1f  实际/可实现=%.2fx  端点=%s"
        % (
            old_solution.total_cost,
            old_solution.cost_breakdown["internal"],
            old_seam,
            old_ratio,
            [int(r.part_ids[-1]) for r in old_solution.rounds[:-1]],
        )
    )

    print()
    print("=" * 96)
    print("%-12s %8s %10s %10s %9s %10s %8s" %
          ("配置", "evals", "Z", "块内", "接缝", "实际/可实现", "用时"))
    print("-" * 96)
    configs = [
        ("改造前行为", {"legacy_window": True, "realized_refresh": False,
                        "exhaustive_endpoints": False, "joint_pairs": 0}),
        ("改造后", {"legacy_window": False, "realized_refresh": True,
                    "exhaustive_endpoints": True, "joint_pairs": 3}),
    ]
    for evals in (120, 300, 600):
        for label, params in configs:
            evaluator = fresh()
            algo = SEARCHERS.build("boundary_stitched", u=4, max_sweeps=3, **params)
            started = time.perf_counter()
            result = algo.solve(evaluator, Budget(max_evaluations=evals, seed=0))
            elapsed = time.perf_counter() - started
            if not result.feasible:
                print("%-12s %8d 不可行" % (label, evals))
                continue
            seam, ach, ratio = seam_report(instance, evaluator, result.solution)
            print(
                "%-12s %8d %10.1f %10.1f %9.1f %9.2fx %7.1fs"
                % (label, result.evaluations, result.best_cost,
                   result.solution.cost_breakdown["internal"], seam, ratio, elapsed)
            )
    print("-" * 96)


if __name__ == "__main__":
    main()
