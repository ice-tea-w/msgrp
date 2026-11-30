"""``block_islands`` vs ``block_islands_v2`` 的三档预算对照。

六个臂：

* ``A0_boundary``       —— ``boundary_stitched``（确定性参照，只跑一次）；
* ``A1_default``        —— ``block_islands`` 默认参数（proxy 截断 + racing）；
* ``A2_wide_proxy``     —— ``block_islands`` 放宽岛数（仍是"固定首块"的 12 个候选）；
* ``B1_v2_full_racing`` —— v2 全序候选 + racing（无交叉）；
* ``B2_v2_full_ucb``    —— v2 全序候选 + UCB（无交叉）；
* ``B3_v2_full_ucb_x``  —— v2 全序候选 + UCB + 岛内 OX 交叉。

用法::

    python scripts/study_islands_v2.py
    python scripts/study_islands_v2.py --evals 400 2000 5000 --seeds 0 1 2
    python scripts/study_islands_v2.py --instance data/one_pass_60.json --out results/islands_v2
"""

from __future__ import annotations

import argparse
import json
import statistics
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
from msgrp.decomposition.interfaces import CLUSTERERS  # noqa: E402
from msgrp.evaluation.bounds import LOWER_BOUNDS  # noqa: E402
from msgrp.evaluation.common import partition_from_solution  # noqa: E402
from msgrp.evaluation.metrics import optimality_gap  # noqa: E402
from msgrp.evaluation.pipeline import Evaluator  # noqa: E402
from msgrp.evaluation.verification import verify_solution  # noqa: E402
from msgrp.search import SEARCHERS, Budget  # noqa: E402

#: (臂名, 算法名, 参数, 是否确定性)
ARMS: "List[tuple[str, str, Dict[str, Any], bool]]" = [
    ("A0_boundary", "boundary_stitched", {}, True),
    ("A1_default", "block_islands", {}, False),
    (
        "A2_wide_proxy",
        "block_islands",
        {"max_islands": 60, "evals_per_island": 5},
        False,
    ),
    (
        "B1_v2_full_racing",
        "block_islands_v2",
        {"max_islands": 60, "evals_per_island": 5, "sizing": "racing", "crossover_rate": 0.0},
        False,
    ),
    (
        "B2_v2_full_ucb",
        "block_islands_v2",
        {"max_islands": 60, "evals_per_island": 5, "sizing": "ucb", "crossover_rate": 0.0},
        False,
    ),
    (
        "B3_v2_full_ucb_x",
        "block_islands_v2",
        {"max_islands": 60, "evals_per_island": 5, "sizing": "ucb", "crossover_rate": 0.3},
        False,
    ),
    # 全序候选、但岛数与默认版相同（12）：隔离"枚举质量"与"预算稀释"。
    (
        "B4_v2_top12_racing",
        "block_islands_v2",
        {"max_islands": 12, "evals_per_island": 50, "sizing": "racing", "crossover_rate": 0.0},
        False,
    ),
    (
        "B5_v2_top12_ucb",
        "block_islands_v2",
        {"max_islands": 12, "evals_per_island": 50, "sizing": "ucb", "crossover_rate": 0.0},
        False,
    ),
    (
        "B6_v2_top12_ucb_x",
        "block_islands_v2",
        {"max_islands": 12, "evals_per_island": 50, "sizing": "ucb", "crossover_rate": 0.3},
        False,
    ),
    # 全序 + 逐轮砍半（birth/revive 关闭，否则死岛槽位会被立刻补满）。
    (
        "B7_v2_full_sh",
        "block_islands_v2",
        {
            "max_islands": 60,
            "evals_per_island": 5,
            "sizing": "sh",
            "max_size": 32,
            "warmup_evals": 2,
            "birth": False,
            "revive": False,
            "crossover_rate": 0.0,
        },
        False,
    ),
    (
        "B8_v2_full_sh_x",
        "block_islands_v2",
        {
            "max_islands": 60,
            "evals_per_island": 5,
            "sizing": "sh",
            "max_size": 32,
            "warmup_evals": 2,
            "birth": False,
            "revive": False,
            "crossover_rate": 0.3,
        },
        False,
    ),
]


def _make_evaluator(instance, regime: str, clusterer: Dict[str, Any]):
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
    algorithm_name: str,
    params: Dict[str, Any],
    budget: int,
    seed: int,
    bound_name: str,
) -> Dict[str, Any]:
    evaluator = _make_evaluator(instance, regime, clusterer)
    algorithm = SEARCHERS.build({"name": algorithm_name, "params": dict(params)})
    started = time.perf_counter()
    result = algorithm.solve(evaluator, Budget(max_evaluations=budget, seed=seed))
    elapsed = time.perf_counter() - started

    record: Dict[str, Any] = {
        "algorithm": algorithm_name,
        "params": params,
        "budget": budget,
        "seed": seed,
        "elapsed_sec": elapsed,
        "evaluations": result.evaluations,
        "cache_hits": result.cache_hits,
        "feasible": result.feasible,
        "cost": None,
        "internal": None,
        "seam": None,
        "gap": None,
        "verified": None,
        "islands": None,
        "generations": None,
        "alive": None,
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

    if algorithm_name.startswith("block_islands"):
        runtime = result.meta.get("params", {}).get("runtime", {})
        record.update(
            {
                "islands": runtime.get("n_pi_candidates"),
                "generations": runtime.get("generations"),
                "alive": (runtime.get("final") or {}).get("alive"),
            }
        )
    return record


def _format_table(rows: Sequence[Dict[str, Any]], budget: int) -> str:
    header = (
        f"{'arm':22s}{'mean':>10s}{'best':>10s}{'std':>8s}"
        f"{'internal':>10s}{'seam':>9s}{'evals':>7s}{'t(s)':>7s}"
        f"{'gap':>8s}{'isl':>5s}{'gen':>5s}{'ok':>4s}"
    )
    lines = [f"budget = {budget}", header, "-" * len(header)]
    for row in rows:
        if row["mean"] is None:
            lines.append(f"{row['arm']:22s}{'INFEASIBLE':>10s}")
            continue
        lines.append(
            f"{row['arm']:22s}{row['mean']:>10.1f}{row['best']:>10.1f}"
            f"{row['std']:>8.1f}{row['internal']:>10.1f}{row['seam']:>9.1f}"
            f"{row['evals']:>7.0f}{row['seconds']:>7.2f}"
            f"{row['gap']:>8.1%}{row['islands'] if row['islands'] else '-':>5}"
            f"{row['generations'] if row['generations'] else '-':>5}"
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
    only: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    instance = load_instance(instance_path)
    arms = [arm for arm in ARMS if only is None or arm[0] in set(only)]
    payload: Dict[str, Any] = {
        "instance": instance_path,
        "regime": regime,
        "clusterer": clusterer,
        "budgets": {},
    }

    for budget in budgets:
        print(f"\n=== budget {budget} ===", flush=True)
        per_arm: List[Dict[str, Any]] = []
        for arm_name, algorithm_name, params, deterministic in arms:
            runs: List[Dict[str, Any]] = []
            arm_seeds = seeds[:1] if deterministic else seeds
            for seed in arm_seeds:
                record = _run_one(
                    instance,
                    regime,
                    clusterer,
                    algorithm_name,
                    params,
                    budget,
                    seed,
                    bound_name,
                )
                record["arm"] = arm_name
                runs.append(record)
                cost = "inf" if record["cost"] is None else f"{record['cost']:.1f}"
                print(
                    f"  {arm_name:<22} seed={seed} cost={cost:>10} "
                    f"evals={record['evaluations']:<5} t={record['elapsed_sec']:.2f}s "
                    f"isl={record['islands']} gen={record['generations']}",
                    flush=True,
                )
            finite = [r["cost"] for r in runs if r["cost"] is not None]
            if deterministic and finite:
                finite = finite * len(seeds)
            summary = {
                "arm": arm_name,
                "algorithm": algorithm_name,
                "params": params,
                "runs": runs,
                "mean": statistics.fmean(finite) if finite else None,
                "best": min(finite) if finite else None,
                "std": statistics.pstdev(finite) if len(finite) > 1 else 0.0,
                "internal": statistics.fmean(
                    [r["internal"] for r in runs if r["internal"] is not None]
                )
                if finite
                else None,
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
                "generations": runs[0]["generations"],
                "verified": int(sum(1 for r in runs if r["verified"])),
            }
            per_arm.append(summary)
        payload["budgets"][str(budget)] = per_arm
        print(_format_table(per_arm, budget), flush=True)
    return payload


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="block_islands vs block_islands_v2")
    parser.add_argument("--instance", default="data/one_pass_60.json")
    parser.add_argument("--regime", default="no_home")
    parser.add_argument("--clusterer", default="cluster_blocks")
    parser.add_argument("--clusterer-seed", type=int, default=0)
    parser.add_argument("--evals", type=int, nargs="+", default=[400, 2000, 5000])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--bound", default="no_home_mst")
    parser.add_argument("--out", default="results/islands_v2")
    parser.add_argument("--only", nargs="+", default=None, help="只跑指定臂")
    args = parser.parse_args(argv)

    clusterer = {"name": args.clusterer, "params": {"seed": args.clusterer_seed}}
    payload = study(
        args.instance,
        args.regime,
        clusterer,
        list(args.evals),
        list(args.seeds),
        args.bound,
        args.only,
    )

    directory = Path(args.out)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "study.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines: List[str] = [
        "# block_islands vs block_islands_v2",
        "",
        f"- instance: `{payload['instance']}`",
        f"- regime: `{payload['regime']}`",
        f"- clusterer: `{payload['clusterer']}`",
        "",
    ]
    for budget, rows in payload["budgets"].items():
        lines.append(f"## budget = {budget}")
        lines.append("")
        lines.append("```")
        lines.append(_format_table(rows, int(budget)))
        lines.append("```")
        lines.append("")
    (directory / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nwritten: {directory / 'study.json'}")
    print(f"written: {directory / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
