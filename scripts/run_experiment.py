"""运行一个实验配置。

在仓库根目录下运行::

    python scripts/run_experiment.py configs/experiment_smoke.json
    python scripts/run_experiment.py configs/experiment_ablation.json --out-dir results/ablation
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from msgrp.data.io import load_config  # noqa: E402
from msgrp.experiments import RunConfig, run  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """加载运行配置，执行该配置，并报告结果写出位置。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="RunConfig JSON (or YAML with PyYAML installed)")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--evals", type=int, default=None, help="override the budget")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    config = RunConfig.from_dict(load_config(args.config))
    if args.out_dir:
        config.output_dir = args.out_dir
    if args.evals is not None:
        config.max_evaluations = args.evals

    payload = run(config, verbose=not args.quiet)
    print(
        f"\nwritten: {Path(config.output_dir) / (config.name + '.json')} "
        f"and {Path(config.output_dir) / (config.name + '.config.json')}"
    )
    failures = sum(
        1
        for record in payload["runs"]
        if record.get("verification") and not record["verification"]["ok"]
    )
    if failures:
        print(f"WARNING: {failures} solution(s) failed independent verification")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
