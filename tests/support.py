"""测试套件共用的构造工具。"""

from __future__ import annotations

import contextlib
import os
import shutil
import uuid
from pathlib import Path
from typing import Iterator

import numpy as np

from msgrp.core.geometry import Pose
from msgrp.core.instance import Instance
from msgrp.core.types import Cup, CupGroup, MotionConfig, Part


@contextlib.contextmanager
def temp_dir(prefix: str = "msgrp_test_") -> Iterator[Path]:
    """工作区内的临时目录。

    此处刻意不使用 ``tempfile.mkdtemp``：它以受限的权限模式创建目录，而某些
    受限环境会拒绝向其写入。目录改用普通的 ``mkdir`` 创建，并在结束时尽力删除。
    """
    base = Path(__file__).resolve().parent / "_tmp"
    base.mkdir(parents=True, exist_ok=True)
    path = base / f"{prefix}{uuid.uuid4().hex[:10]}"
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)

#: 旧流程项目的根目录，供旧流程兼容性测试使用。
LEGACY_ROOT = Path(
    os.environ.get(
        "MSGRP_LEGACY_ROOT",
        str(
            Path(__file__).resolve().parents[2]
            / "机器人多吸盘抓取"
            / "机器人多吸盘抓取-暑假"
        ),
    )
)
LEGACY_INSTANCE = LEGACY_ROOT / "generated_tool_and_parts.json"
LEGACY_RESULT = LEGACY_ROOT / "part_path_result.json"


def random_instance(
    rng: np.random.Generator,
    n_parts: int,
    n_cups: int,
    n_groups: int,
    *,
    forbidden_ratio: float = 0.0,
) -> Instance:
    """构造一个小规模随机实例，位姿均为平面位姿，且不依赖任何外部文件。"""
    cups_per_group = n_cups // n_groups
    cups = []
    groups = []
    cup_id = 0
    for group in range(n_groups):
        ids = []
        for _ in range(cups_per_group):
            cups.append(
                Cup(
                    id=cup_id,
                    offset=Pose.translation(
                        float(rng.uniform(-80, 80)), float(rng.uniform(-80, 80)), 0.0
                    ),
                    group_id=group,
                )
            )
            ids.append(cup_id)
            cup_id += 1
        groups.append(CupGroup(id=group, cup_ids=tuple(ids)))

    parts = [
        Part(
            id=index,
            pose=Pose.from_xyz_yaw_deg(
                float(rng.uniform(-200, 200)),
                float(rng.uniform(-200, 200)),
                0.0,
                float(rng.uniform(-180, 180)),
            ),
        )
        for index in range(n_parts)
    ]

    forbidden = None
    if forbidden_ratio > 0.0:
        forbidden = rng.random((n_parts, n_cups)) < forbidden_ratio
        for row in range(n_parts):
            if not (~forbidden[row]).any():
                forbidden[row, 0] = False

    return Instance(
        name=f"random_{n_parts}p_{n_cups}c",
        parts=parts,
        cups=cups,
        cup_groups=groups,
        home=Pose.translation(-250.0, 0.0, 200.0),
        motion=MotionConfig(),
        forbidden=forbidden,
    )
