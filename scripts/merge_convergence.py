"""合并多次 ``collect_convergence.py`` 的输出。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def main() -> int:
    parser = argparse.ArgumentParser(description="合并 convergence JSON")
    parser.add_argument("--base", default="results/paper/convergence_k10.json")
    parser.add_argument(
        "--extra",
        nargs="+",
        default=[
            "results/paper/convergence_k10_DUTTA.json",
            "results/paper/convergence_k10_TONG.json",
            "results/paper/convergence_k10_HGA.json",
            "results/paper/convergence_k10_VRDABC.json",
            "results/paper/convergence_k10_AEDGA.json",
        ],
    )
    parser.add_argument("--out", default="results/paper/convergence_k10_all.json")
    args = parser.parse_args()

    base: Dict[str, Any] = json.loads(Path(args.base).read_text(encoding="utf-8"))
    arms: Dict[str, Any] = dict(base.get("arms", {}))
    for extra_path in args.extra:
        path = Path(extra_path)
        if not path.exists():
            print(f"skip missing: {path}")
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        for arm, seeds in payload.get("arms", {}).items():
            arms[arm] = seeds
        print(f"merged {path} ({len(payload.get('arms', {}))} arms)")

    base["arms"] = arms
    base["merged_from"] = [args.base] + list(args.extra)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(base, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"written: {args.out} ({len(arms)} arms)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
