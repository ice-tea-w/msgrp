"""固定序列下的分配器对照（E2 的干净版本）。

动机
----
``results/ablation_lite`` 的消融让每个分配变体各自跑搜索：``nearest_neighbour``
的 2-opt 用各变体自己的目标函数，换 ``group_solver`` 会改变搜索轨迹，于是
"精确分配更好" 的结论被搜索路径混淆了。

本脚本把**序列固定**：同一批序列分别用四种分配器（DP/贪心 × 匈牙利/贪心）
重打分，差异只来自分配器本身。同时报告 ``internal`` 与 ``connection`` 分解，
用来区分：

* ``per_round``：匈牙利最小化的矩阵就是真实轮次成本，精确解应当逐序列不劣于贪心；
* ``no_home``：精确分配只最小化片段内部成本，接缝项依赖组映射，因此**允许**
  贪心在真实目标上偶尔更好——这正是"分解间隙 = 接缝"的直接体现。

用法::

    python scripts/study_assignment_fixed.py --instance data/legacy_30.json \
        --regime per_round --clusterer sequential --seeds 0 1 2 3 4
    python scripts/study_assignment_fixed.py --instance data/one_pass_60.json \
        --regime no_home --clusterer cluster_blocks --seeds 0 1 2 3 4
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from msgrp.core.cost_models import COST_MODELS  # noqa: E402
from msgrp.data.io import load_instance  # noqa: E402
from msgrp.decomposition.assignment import LocalDPHungarianAssigner  # noqa: E402
from msgrp.decomposition.interfaces import CLUSTERERS  # noqa: E402
from msgrp.decomposition.ordering import NearestNeighbourOrderer  # noqa: E402
from msgrp.evaluation.pipeline import Evaluator  # noqa: E402
from msgrp.evaluation.verification import verify_solution  # noqa: E402
from msgrp.search import SEARCHERS, Budget  # noqa: E402

VARIANTS: "List[Tuple[str, str, str]]" = [
    ("dp_hu", "dp", "hungarian"),
    ("greedy_hu", "greedy", "hungarian"),
    ("dp_greedy", "dp", "greedy"),
    ("greedy_greedy", "greedy", "greedy"),
]


def _build_assigner(local: str, group: str) -> LocalDPHungarianAssigner:
    return LocalDPHungarianAssigner(local_solver=local, group_solver=group)


def _add_sequence(
    pool: List[Dict[str, Any]],
    seen: set,
    sequence: Sequence[int],
    source: str,
    seed: Optional[int] = None,
) -> None:
    seq = tuple(int(x) for x in sequence)
    if seq in seen:
        return
    seen.add(seq)
    pool.append({"source": source, "seed": seed, "sequence": seq})


def _search_sequence(
    instance,
    regime: str,
    clusterer: Dict[str, Any],
    name: str,
    params: Dict[str, Any],
    evals: int,
    seed: int,
) -> Tuple[int, ...]:
    evaluator = Evaluator(
        instance,
        COST_MODELS.build("euclidean"),
        regime=regime,
        clusterer=CLUSTERERS.build(clusterer),
    )
    algorithm = SEARCHERS.build({"name": name, "params": dict(params)})
    result = algorithm.solve(evaluator, Budget(max_evaluations=evals, seed=seed))
    if not result.feasible:
        raise RuntimeError(f"{name} failed to find a feasible sequence")
    return tuple(result.best_sequence)


def build_pool(
    instance,
    regime: str,
    clusterer: Dict[str, Any],
    seeds: Sequence[int],
    n_random: int,
    pool_evals: int,
) -> List[Dict[str, Any]]:
    pool: List[Dict[str, Any]] = []
    seen: set = set()

    _add_sequence(pool, seen, instance.part_ids, "identity")
    nn = NearestNeighbourOrderer(metric="part").order(instance, instance.part_ids)
    _add_sequence(pool, seen, nn, "nearest_neighbour")

    for seed in seeds:
        seq = _search_sequence(
            instance, regime, clusterer, "insertion_local_search", {}, pool_evals, seed
        )
        _add_sequence(pool, seen, seq, "insertion_local_search", seed)

    if regime == "no_home":
        seq = _search_sequence(
            instance,
            regime,
            clusterer,
            "boundary_stitched",
            {},
            pool_evals,
            0,
        )
        _add_sequence(pool, seen, seq, "boundary_stitched", 0)

        # 选一个与实例规模匹配的 V2 配置；序列池只需要"有代表性的好序列"。
        k = instance.n_groups
        if k <= 3:
            params = {"max_islands": 3, "max_size": 20, "sizing": "racing", "crossover_rate": 0.0}
        elif k <= 7:
            params = {"max_islands": 12, "evals_per_island": 50, "sizing": "racing", "crossover_rate": 0.0}
        else:
            params = {"max_islands": 12, "max_size": 2, "sizing": "racing", "crossover_rate": 0.0}
        seq = _search_sequence(
            instance, regime, clusterer, "block_islands_v2", params, pool_evals, 0
        )
        _add_sequence(pool, seen, seq, "block_islands_v2", 0)

    rng = np.random.default_rng(20261110)
    for i in range(n_random):
        perm = rng.permutation(np.asarray(instance.part_ids, dtype=int))
        _add_sequence(pool, seen, perm, "random", i)

    return pool


def evaluate_pool(
    instance,
    regime: str,
    clusterer: Dict[str, Any],
    pool: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    evaluators: Dict[str, Evaluator] = {}
    for name, local, group in VARIANTS:
        evaluators[name] = Evaluator(
            instance,
            COST_MODELS.build("euclidean"),
            regime=regime,
            assigner=_build_assigner(local, group),
            clusterer=CLUSTERERS.build(clusterer),
        )

    rows: List[Dict[str, Any]] = []
    for item in pool:
        sequence = item["sequence"]
        per_variant: Dict[str, Any] = {}
        for name, _local, _group in VARIANTS:
            evaluator = evaluators[name]
            solution = evaluator.evaluate(sequence)
            verified = False
            if solution.feasible:
                verified = bool(
                    verify_solution(
                        instance,
                        evaluator.cost_model,
                        solution,
                        tables=evaluator.tables,
                    ).ok
                )
            per_variant[name] = {
                "cost": float(solution.total_cost) if solution.feasible else None,
                "feasible": bool(solution.feasible),
                "internal": float(sum(r.internal for r in solution.rounds)),
                "connection": float(sum(r.connection for r in solution.rounds)),
                "entry": float(sum(r.entry for r in solution.rounds)),
                "exit": float(sum(r.exit for r in solution.rounds)),
                "verified": verified,
                "n_rounds": solution.n_rounds,
            }
        rows.append(
            {
                "source": item["source"],
                "seed": item.get("seed"),
                "sequence": list(sequence),
                "variants": per_variant,
            }
        )
    return {"rows": rows}


def summarise(rows: Sequence[Dict[str, Any]], regime: str) -> Dict[str, Any]:
    exact_name = "dp_hu"
    out: Dict[str, Any] = {"regime": regime, "by_variant": {}, "violations": []}
    for name, _local, _group in VARIANTS:
        costs = [r["variants"][name]["cost"] for r in rows if r["variants"][name]["cost"] is not None]
        out["by_variant"][name] = {
            "n": len(costs),
            "mean": statistics.fmean(costs) if costs else None,
            "best": min(costs) if costs else None,
            "median": statistics.median(costs) if costs else None,
            "std": statistics.pstdev(costs) if len(costs) > 1 else 0.0,
            "infeasible": sum(1 for r in rows if not r["variants"][name]["feasible"]),
            "unverified": sum(
                1
                for r in rows
                if r["variants"][name]["feasible"] and not r["variants"][name]["verified"]
            ),
        }

    for r in rows:
        exact = r["variants"][exact_name]["cost"]
        if exact is None:
            continue
        for name, _local, _group in VARIANTS:
            if name == exact_name:
                continue
            cost = r["variants"][name]["cost"]
            if cost is None:
                continue
            delta = cost - exact
            if delta < -1e-7:
                out["violations"].append(
                    {
                        "source": r["source"],
                        "seed": r["seed"],
                        "variant": name,
                        "exact_cost": exact,
                        "variant_cost": cost,
                        "delta": delta,
                        "exact_internal": r["variants"][exact_name]["internal"],
                        "variant_internal": r["variants"][name]["internal"],
                        "exact_connection": r["variants"][exact_name]["connection"],
                        "variant_connection": r["variants"][name]["connection"],
                    }
                )

    # 与精确分配的逐序列差（正 = 该变体更差）。
    exact_costs = [r["variants"][exact_name]["cost"] for r in rows]
    for name, _local, _group in VARIANTS:
        if name == exact_name:
            continue
        deltas = []
        for r, exact in zip(rows, exact_costs):
            cost = r["variants"][name]["cost"]
            if exact is not None and cost is not None:
                deltas.append(cost - exact)
        out["by_variant"][name]["mean_delta_vs_dp_hu"] = (
            statistics.fmean(deltas) if deltas else None
        )
        out["by_variant"][name]["wins_vs_dp_hu"] = sum(1 for d in deltas if d < -1e-7)
        out["by_variant"][name]["losses_vs_dp_hu"] = sum(1 for d in deltas if d > 1e-7)
        out["by_variant"][name]["ties_vs_dp_hu"] = sum(1 for d in deltas if abs(d) <= 1e-7)
    return out


def render(payload: Dict[str, Any]) -> str:
    lines = [
        "# 固定序列下的分配器对照",
        "",
        f"- instance: `{payload['instance']}`",
        f"- regime: `{payload['regime']}`",
        f"- clusterer: `{payload['clusterer']}`",
        f"- 序列数: {payload['n_sequences']}；评估器：DP/贪心 × 匈牙利/贪心",
        "",
        "正差值 = 该变体比精确（DP+匈牙利）更差；负差值 = 贪心在**真实目标**上反超。",
        "",
        "## 汇总",
        "",
        "| 变体 | 均值 | 最好 | 标准差 | 均值差 vs DP+HU | 胜/平/负 | 不可行 | 未通过校验 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, _local, _group in VARIANTS:
        s = payload["summary"]["by_variant"][name]
        delta = s.get("mean_delta_vs_dp_hu")
        delta_text = "-" if delta is None else f"{delta:+.1f}"
        lines.append(
            f"| {name} | {s['mean']:.1f} | {s['best']:.1f} | {s['std']:.1f} | "
            f"{delta_text} | {s.get('wins_vs_dp_hu', 0)}/{s.get('ties_vs_dp_hu', 0)}/{s.get('losses_vs_dp_hu', 0)} | "
            f"{s['infeasible']} | {s['unverified']} |"
        )
    lines += [
        "",
        f"## 贪心反超精确的序列数：{len(payload['summary']['violations'])}",
        "",
    ]
    if payload["summary"]["violations"]:
        lines += [
            "| 来源 | 变体 | 精确成本 | 变体成本 | 差值 | 精确-接缝 | 变体-接缝 |",
            "|---|---|---|---|---|---|---|",
        ]
        for v in payload["summary"]["violations"][:20]:
            lines.append(
                f"| {v['source']} | {v['variant']} | {v['exact_cost']:.1f} | "
                f"{v['variant_cost']:.1f} | {v['delta']:+.1f} | "
                f"{v['exact_connection']:.1f} | {v['variant_connection']:.1f} |"
            )
        if len(payload["summary"]["violations"]) > 20:
            lines.append(f"| … | 共 {len(payload['summary']['violations'])} 条 | | | | | |")
    else:
        lines.append("无：精确分配在每一个固定序列上都不劣于贪心。")
    lines += [
        "",
        "## 解读",
        "",
        "- `per_round` 下，精确分配最小化的矩阵就是真实轮次成本；若出现反超，说明实现或口径有问题，必须先查清。",
        "- `no_home` 下，精确分配只最小化片段内部成本，接缝项依赖组映射；贪心反超是**可能**的，",
        "  其幅度正是“分解间隙 = 接缝”的直接证据。本次若未观察到反超，只说明该实例上按内部成本",
        "  最优的映射同时也赢了真实目标，不能据此宣称一般性最优。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="固定序列下的分配器对照")
    parser.add_argument("--instance", default="data/legacy_30.json")
    parser.add_argument("--regime", default="per_round", choices=["per_round", "continuous", "no_home"])
    parser.add_argument("--clusterer", default="sequential")
    parser.add_argument("--clusterer-seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--n-random", type=int, default=8)
    parser.add_argument("--pool-evals", type=int, default=200)
    parser.add_argument("--out", default="results/assignment_fixed")
    args = parser.parse_args(argv)

    instance = load_instance(args.instance)
    params: Dict[str, Any] = (
        {} if args.clusterer == "sequential" else {"seed": args.clusterer_seed}
    )
    clusterer = {"name": args.clusterer, "params": params}
    started = time.perf_counter()
    pool = build_pool(
        instance,
        args.regime,
        clusterer,
        list(args.seeds),
        args.n_random,
        args.pool_evals,
    )
    evaluated = evaluate_pool(instance, args.regime, clusterer, pool)
    summary = summarise(evaluated["rows"], args.regime)

    payload: Dict[str, Any] = {
        "instance": args.instance,
        "regime": args.regime,
        "clusterer": clusterer,
        "n_sequences": len(pool),
        "elapsed_sec": time.perf_counter() - started,
        "sources": sorted({p["source"] for p in pool}),
        "summary": summary,
        "rows": evaluated["rows"],
    }

    directory = Path(args.out)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "study.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (directory / "summary.md").write_text(render(payload), encoding="utf-8")
    print(render(payload))
    print(f"\nwritten: {directory / 'study.json'}")
    print(f"written: {directory / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
