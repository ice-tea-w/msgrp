"""生成框架的标准数据集套件。

在仓库根目录下运行::

    python scripts/generate_datasets.py [--out-dir data]

生成的实例均为纯 JSON，既可直接入库提交，也可由各自的随机种子逐位复现
（每个文件都记录了自己的构件生成配置）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from msgrp.data import InstanceConfig, generate_instance, save_instance  # noqa: E402

#: 数据集套件。``legacy_30`` 逐位复现先前流程的数据集，
#: 其余数据集则各自针对问题某一特定结构特征施压。
SUITE = (
    {
        "name": "legacy_30",
        "seed": 42,
        "cup_layout": "legacy_spiral",
        "n_groups": 5,
        "cup_cols": 2,
        "cup_rows": 3,
        "part_layout": "legacy_uniform",
        "field_size": [600.0, 500.0],
        "home": [-350.0, 0.0, 200.0],
        "meta": {"note": "基准数据集：逐位复现旧流水线的 30 零件 / 30 吸盘实例。"},
    },
    {
        "name": "large_168",
        "seed": 42,
        "cup_layout": "legacy_spiral",
        "n_groups": 14,
        "cup_cols": 2,
        "cup_rows": 6,
        "part_layout": "numpy_uniform",
        "field_size": [600.0, 500.0],
        "home": [-350.0, 0.0, 200.0],
        "meta": {"note": "规模压力测试：168 零件 / 168 吸盘 / 14 组（每组 12 个吸盘）。"},
    },
    {
        "name": "clustered_30",
        "seed": 11,
        "cup_layout": "legacy_spiral",
        "n_groups": 5,
        "cup_cols": 2,
        "cup_rows": 3,
        "part_layout": "clustered_gauss",
        "part_layout_params": {"n_clusters": 4, "cluster_std": 35.0},
        "field_size": [600.0, 500.0],
        "home": [-350.0, 0.0, 200.0],
        "meta": {"note": "聚簇分布的零件：检验聚类阶段的贡献。"},
    },
    {
        "name": "sparse_capacity_24",
        "seed": 5,
        "cup_layout": "legacy_spiral",
        "n_groups": 4,
        "cup_cols": 2,
        "cup_rows": 3,
        "part_layout": "numpy_uniform",
        "n_parts": 24,
        "field_size": [600.0, 500.0],
        "home": [-350.0, 0.0, 200.0],
        "meta": {"note": "零件数少于吸盘数：检验末轮不满载时的分配与轮次划分。"},
    },
    {
        "name": "forbidden_30",
        "seed": 42,
        "cup_layout": "legacy_spiral",
        "n_groups": 5,
        "cup_cols": 2,
        "cup_rows": 3,
        "part_layout": "legacy_uniform",
        "field_size": [600.0, 500.0],
        "home": [-350.0, 0.0, 200.0],
        "forbidden_rule": "random",
        "forbidden_params": {"ratio": 0.15},
        "meta": {"note": "含 15% 禁忌配对：模拟可达性 / 碰撞约束（扩展点 A1）。"},
    },
)


def main(argv: list[str] | None = None) -> int:
    """写出套件中的每一个实例并打印摘要。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--only", nargs="*", default=None, help="subset of names")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    index = []
    for spec in SUITE:
        if args.only and spec["name"] not in args.only:
            continue
        config = InstanceConfig.from_dict(spec)
        instance = generate_instance(config)
        path = save_instance(instance, out_dir / f"{config.name}.json")
        index.append({"name": config.name, "path": str(path), **instance.describe()})
        print(
            f"{config.name:<20} parts={instance.n_parts:<4} cups={instance.n_cups:<4} "
            f"groups={instance.n_groups:<3} capacity={instance.capacity:<3} -> {path}"
        )

    (out_dir / "index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nindex written to {out_dir / 'index.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
