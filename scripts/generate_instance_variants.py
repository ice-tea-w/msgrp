"""从一份实例配置生成多个 seed 变体（只改 ``seed`` 与 ``name``）。

``msgrp gen --config`` 目前会忽略命令行 ``--seed``（配置里的 seed 优先），
所以做“多布局”实验时用本脚本生成变体，再交给 ``study_seam_steps_multi.py
--instance-dir`` 或 ``study_baselines.py --instance``。

用法::

    python scripts/generate_instance_variants.py `
        --config configs/instance_one_pass_60.json `
        --out-dir data/instances_one_pass_60 --seeds 0 1 2 3 4 5 6 7 8 9
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))

from msgrp.data.generators import InstanceConfig, generate_instance  # noqa: E402
from msgrp.data.io import save_instance  # noqa: E402


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="生成实例的 seed 变体")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--prefix", default=None)
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    data = json.loads(config_path.read_text(encoding="utf-8"))
    prefix = args.prefix or f"{config_path.stem}_s"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for seed in args.seeds:
        config = InstanceConfig.from_dict(data)
        config.seed = int(seed)
        config.name = f"{prefix}{int(seed)}"
        instance = generate_instance(config)
        target = out_dir / f"{prefix}{int(seed)}.json"
        save_instance(instance, target)
        print(f"written: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
