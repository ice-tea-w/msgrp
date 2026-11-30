"""把按臂拆开跑的主基线结果合并成论文表。

``study_baselines.py`` 支持 ``--only``，因此可以一个臂一个进程并行跑；本脚本
读取同一目录下的 ``*/study.json``，按预算合并，并对每个臂做与参照臂（默认
``V2``）的逐种子配对比较（均值差、胜/平/负、Wilcoxon p）。

用法::

    python scripts/merge_baseline_arms.py --dir results/baselines/one_pass_60
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


def _wilcoxon(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    if len(a) != len(b) or len(a) < 6:
        return None
    if all(abs(x - y) <= 1e-12 for x, y in zip(a, b)):
        return None
    try:
        from scipy.stats import wilcoxon

        _, pvalue = wilcoxon(a, b)
        return float(pvalue)
    except Exception:  # noqa: BLE001 - 统计是可选项
        return None


def _collect(directory: Path) -> Dict[str, Any]:
    payloads = []
    for path in sorted(directory.glob("*/study.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        payloads.append((path, data))
    if not payloads:
        raise SystemExit(f"没有找到 {directory}/*/study.json")

    budgets: Dict[str, Dict[str, Any]] = {}
    instance = payloads[0][1].get("instance")
    regime = payloads[0][1].get("regime")
    for path, data in payloads:
        for budget, rows in data.get("budgets", {}).items():
            bucket = budgets.setdefault(str(budget), {})
            for row in rows:
                row = dict(row)
                row["source_file"] = str(path)
                bucket[row["arm"]] = row

    combined: Dict[str, Any] = {
        "instance": instance,
        "regime": regime,
        "source_dir": str(directory),
        "budgets": {},
    }

    for budget, arms in sorted(budgets.items(), key=lambda kv: int(kv[0])):
        # 参照臂的逐种子成本（按 seed 对齐）。
        reference_runs: Dict[int, float] = {}
        ref_name = "V2" if "V2" in arms else None
        if ref_name:
            for run in arms[ref_name].get("runs", []):
                if run.get("exact_cost") is not None:
                    reference_runs[int(run["seed"])] = float(run["exact_cost"])

        rows: List[Dict[str, Any]] = []
        for arm, row in arms.items():
            runs = row.get("runs", [])
            costs = [float(r["exact_cost"]) for r in runs if r.get("exact_cost") is not None]
            seconds = [float(r["elapsed_sec"]) for r in runs if r.get("elapsed_sec") is not None]
            evals = [float(r["evaluations"]) for r in runs if r.get("evaluations") is not None]
            entry: Dict[str, Any] = {
                "arm": arm,
                "algorithm": row.get("algorithm"),
                "params": row.get("params"),
                "n": len(costs),
                "mean": statistics.fmean(costs) if costs else None,
                "best": min(costs) if costs else None,
                "median": statistics.median(costs) if costs else None,
                "std": statistics.pstdev(costs) if len(costs) > 1 else 0.0,
                "mean_evals": statistics.fmean(evals) if evals else None,
                "mean_seconds": statistics.fmean(seconds) if seconds else None,
                "evals_per_sec": (
                    statistics.fmean(
                        [
                            float(r["evaluations"]) / float(r["elapsed_sec"])
                            for r in runs
                            if r.get("elapsed_sec")
                        ]
                    )
                    if seconds
                    else None
                ),
                "gap": row.get("gap"),
                "verified": row.get("verified"),
                "runs": runs,
            }
            if ref_name and arm != ref_name and reference_runs:
                deltas = []
                wins = ties = losses = 0
                for run in runs:
                    seed = run.get("seed")
                    cost = run.get("exact_cost")
                    if seed is None or cost is None or int(seed) not in reference_runs:
                        continue
                    delta = float(cost) - reference_runs[int(seed)]
                    deltas.append(delta)
                    if delta < -1e-7:
                        wins += 1
                    elif delta > 1e-7:
                        losses += 1
                    else:
                        ties += 1
                entry["vs_reference"] = {
                    "reference": ref_name,
                    "n_pairs": len(deltas),
                    "mean_delta": statistics.fmean(deltas) if deltas else None,
                    "wins": wins,
                    "ties": ties,
                    "losses": losses,
                    "wilcoxon_p": _wilcoxon(
                        [reference_runs[int(r["seed"])] for r in runs if r.get("seed") in reference_runs],
                        [float(r["exact_cost"]) for r in runs if r.get("seed") in reference_runs],
                    ),
                }
            rows.append(entry)
        rows.sort(key=lambda r: (r["mean"] is None, r["mean"] if r["mean"] is not None else float("inf")))
        combined["budgets"][budget] = rows

    return combined


def _render(combined: Dict[str, Any]) -> str:
    n_seeds = 0
    for rows in combined["budgets"].values():
        for row in rows:
            n_seeds = max(n_seeds, int(row.get("n") or 0))
    lines = [
        "# 主基线对比（合并）",
        "",
        f"- instance: `{combined['instance']}`",
        f"- regime: `{combined['regime']}`",
        f"- 每个臂最多 {n_seeds} seeds；成本为 `exact_cost`（真实目标）",
        "",
    ]
    for budget, rows in combined["budgets"].items():
        lines += [
            f"## budget = {budget}",
            "",
            "| 臂 | 均值 | 最好 | 中位 | 标准差 | evals | t(s) | evals/s | 相对 V2 | 胜/平/负 | p |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for row in rows:
            vs = row.get("vs_reference") or {}
            delta = vs.get("mean_delta")
            mean = row["mean"]
            ref_mean = next((r["mean"] for r in rows if r["arm"] == "V2"), None)
            rel = (
                f"{(mean - ref_mean) / ref_mean:+.2%}"
                if mean is not None and ref_mean not in (None, 0)
                else "-"
            )
            pvalue = vs.get("wilcoxon_p")
            lines.append(
                f"| {row['arm']} | {mean:.1f} | {row['best']:.1f} | {row['median']:.1f} | "
                f"{row['std']:.1f} | {row['mean_evals']:.0f} | {row['mean_seconds']:.1f} | "
                f"{row['evals_per_sec']:.1f} | {rel} | "
                f"{vs.get('wins', '-')}/{vs.get('ties', '-')}/{vs.get('losses', '-')} | "
                f"{'n/a' if pvalue is None else f'{pvalue:.3g}'} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="合并按臂拆分的主基线结果")
    parser.add_argument("--dir", default="results/baselines/one_pass_60")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    directory = Path(args.dir)
    combined = _collect(directory)
    out_dir = Path(args.out) if args.out else directory
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "combined.json").write_text(
        json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    text = _render(combined)
    (out_dir / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"\nwritten: {out_dir / 'combined.json'}")
    print(f"written: {out_dir / 'summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
