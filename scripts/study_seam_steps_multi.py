"""接缝逐步消融（S0–S5）的多 run 运行与汇总。

两种模式：

* ``--seeds 0 1 ...``：固定实例，每个 seed 同时作为搜索种子与**聚类器种子**。
* ``--instance-dir DIR``：对目录下每个 ``*.json`` 实例跑一遍（推荐）。
  ``boundary_stitched`` 本身是确定性的，只换搜索种子会得到完全相同的结果；
  接缝消融的方差应来自**不同的零件布局**，而不是随机种子。

用法::

    # 多布局（推荐）
    python scripts/generate_instance_variants.py --config configs/instance_one_pass_60.json `
        --out-dir data/instances_one_pass_60 --seeds 0 1 2 3 4 5 6 7 8 9
    python scripts/study_seam_steps_multi.py --instance-dir data/instances_one_pass_60 `
        --evals 300 --out results/seam_steps_instances

    # 固定实例、多聚类种子
    python scripts/study_seam_steps_multi.py --evals 300 --seeds 0 1 2 --keep-plots
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
_STEP_SCRIPT = _REPO_ROOT / "scripts" / "study_seam_steps.py"


def _run_one(
    label: str,
    instance_path: str,
    run_seed: int,
    args: argparse.Namespace,
    out_dir: Path,
) -> Dict[str, Any]:
    run_dir = out_dir / f"run_{label}"
    run_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(_STEP_SCRIPT),
        "--instance",
        str(instance_path),
        "--regime",
        str(args.regime),
        "--evals",
        str(args.evals),
        "--seed",
        str(run_seed),
        "--clusterer",
        str(args.clusterer),
        "--clusterer-seed",
        str(run_seed),
        "--u",
        str(args.u),
        "--out-dir",
        str(run_dir),
    ]
    if not args.keep_plots:
        command.append("--no-plot")

    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"

    started = time.perf_counter()
    print(f"[{label}] running ...", flush=True)
    subprocess.run(command, cwd=_REPO_ROOT, env=env, check=True)
    elapsed = time.perf_counter() - started
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        raise RuntimeError(f"missing {summary_path}")
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    print(f"[{label}] done in {elapsed:.1f}s", flush=True)
    return data


def _aggregate(per_seed: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    order: List[str] = []
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for seed in sorted(per_seed):
        for row in per_seed[seed].get("steps", []):
            step = str(row["step"])
            if step not in buckets:
                order.append(step)
                buckets[step] = []
            buckets[step].append(row)

    aggregate: List[Dict[str, Any]] = []
    for step in order:
        rows = buckets[step]
        totals = [float(r["total"]) for r in rows]
        internals = [float(r["internal"]) for r in rows]
        connections = [float(r["connection"]) for r in rows]
        ratios = [float(r["seam_ratio"]) for r in rows]
        changed = [float(r.get("endpoints_changed_vs_S0", 0.0)) for r in rows]
        aggregate.append(
            {
                "step": step,
                "note": rows[0].get("note", ""),
                "n": len(rows),
                "total_mean": statistics.fmean(totals),
                "total_std": statistics.pstdev(totals) if len(totals) > 1 else 0.0,
                "internal_mean": statistics.fmean(internals),
                "connection_mean": statistics.fmean(connections),
                "seam_ratio_mean": statistics.fmean(ratios),
                "endpoints_changed_mean": statistics.fmean(changed),
                "verified": sum(1 for r in rows if r.get("verified")),
            }
        )

    if aggregate:
        base = aggregate[0]
        for row in aggregate:
            row["total_gain_vs_S0_pct"] = (
                100.0 * (base["total_mean"] - row["total_mean"]) / base["total_mean"]
                if base["total_mean"]
                else 0.0
            )
            row["seam_gain_vs_S0_pct"] = (
                100.0
                * (base["connection_mean"] - row["connection_mean"])
                / base["connection_mean"]
                if base["connection_mean"]
                else 0.0
            )
    return aggregate


def _render(payload: Dict[str, Any]) -> str:
    lines = [
        "# 接缝逐步消融（多 run 汇总）",
        "",
        f"- instance: `{payload['instance']}`",
        f"- regime: `{payload['regime']}`",
        f"- evals: {payload['evals']}；u = {payload['u']}",
        f"- mode: {payload['mode']}；runs: {payload['n_runs']}",
        f"- labels: {', '.join(str(s) for s in payload['run_labels'])}",
        "",
        "| 步骤 | 说明 | Z 均值 ± std | 块内 | 接缝 | 接缝/Z | 实际/可实现 | 端点变动 | 相对 S0 总成本 | 相对 S0 接缝 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["aggregate"]:
        total = f"{row['total_mean']:.1f} ± {row['total_std']:.1f}"
        seam_share = (
            100.0 * row["connection_mean"] / row["total_mean"] if row["total_mean"] else 0.0
        )
        lines.append(
            f"| {row['step']} | {row['note']} | {total} | "
            f"{row['internal_mean']:.1f} | {row['connection_mean']:.1f} | "
            f"{seam_share:.1f}% | {row['seam_ratio_mean']:.2f}x | "
            f"{row['endpoints_changed_mean']:.1f} | "
            f"{row['total_gain_vs_S0_pct']:+.1f}% | {row['seam_gain_vs_S0_pct']:+.1f}% |"
        )
    lines += [
        "",
        "正的总成本改进 = 比 S0 更低；正的接缝改进 = 接缝更小。",
        "`实际/可实现` = 当前接缝 / 固定分配下只换端点能达到的最优接缝（越接近 1 越好）。",
        "",
    ]
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="接缝逐步消融的多 run 运行与汇总")
    parser.add_argument("--instance", default="data/one_pass_60.json")
    parser.add_argument(
        "--instance-dir",
        default=None,
        help="若给出，则对该目录下所有 *.json 实例逐个运行；seed 模式被忽略",
    )
    parser.add_argument("--regime", default="no_home")
    parser.add_argument("--clusterer", default="cluster_blocks")
    parser.add_argument("--evals", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--u", type=int, default=4)
    parser.add_argument("--out", default="results/seam_steps_multi")
    parser.add_argument(
        "--keep-plots",
        action="store_true",
        help="保留每个 run 的图（默认关闭，10 runs 会产生 60 张图）",
    )
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = _REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    per_run: Dict[str, Dict[str, Any]] = {}
    started = time.perf_counter()

    if args.instance_dir:
        instance_dir = Path(args.instance_dir)
        if not instance_dir.is_absolute():
            instance_dir = _REPO_ROOT / instance_dir
        paths = sorted(instance_dir.glob("*.json"))
        if not paths:
            raise SystemExit(f"no *.json instances under {instance_dir}")
        for path in paths:
            label = path.stem
            per_run[label] = _run_one(label, str(path), 0, args, out_dir)
        mode = "instances"
        instance_label = str(instance_dir)
        run_labels = [path.stem for path in paths]
        seeds: List[int] = []
    else:
        for seed in args.seeds:
            label = f"seed{int(seed)}"
            per_run[label] = _run_one(label, args.instance, int(seed), args, out_dir)
        mode = "seeds"
        instance_label = args.instance
        run_labels = [f"seed{int(seed)}" for seed in args.seeds]
        seeds = [int(seed) for seed in args.seeds]

    aggregate = _aggregate(per_run)
    payload: Dict[str, Any] = {
        "instance": instance_label,
        "mode": mode,
        "regime": args.regime,
        "evals": args.evals,
        "u": args.u,
        "seeds": seeds,
        "n_runs": len(per_run),
        "run_labels": run_labels,
        "elapsed_sec": time.perf_counter() - started,
        "aggregate": aggregate,
        "per_run": per_run,
    }

    (out_dir / "study.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    text = _render(payload)
    (out_dir / "summary.md").write_text(text, encoding="utf-8")
    print()
    print(text)
    print(f"written: {out_dir / 'study.json'}")
    print(f"written: {out_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
