"""实例、解与实验配置的 JSON 持久化。

支持两种实例文件格式：

``msgrp``（原生）
    ``{"schema_version": ..., "kind": "instance", "parts": [...], "cups": [...], ...}``
    由 :func:`save_instance` 写出。

``legacy``（上一代流水线）
    由 ``module1_spiral_groups.py`` 生成的 ``generated_tool_and_parts.json``
    （含 ``tool`` / ``parts`` / ``part_groups`` 键）。正是加载该格式，才使本框架
    能够立刻用于既有的 30 零件数据集。

两种文件格式中的角度均以度为单位（legacy 约定），而框架内部使用弧度。
"""

from __future__ import annotations

import dataclasses
import enum
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from ..core.geometry import Pose, is_planar_z
from ..core.instance import Instance
from ..core.solution import RoundSolution, Solution
from ..core.types import CostRegime, Cup, CupGroup, MotionConfig, Part

__all__ = [
    "SCHEMA_VERSION",
    "LEGACY_PRODUCTION_HOME",
    "dump_json",
    "load_json",
    "load_config",
    "instance_to_dict",
    "instance_from_dict",
    "save_instance",
    "load_instance",
    "is_legacy_instance",
    "instance_from_legacy_dict",
    "save_solution",
    "load_solution",
    "solution_from_legacy_result",
]

#: 原生实例文件格式的版本。
SCHEMA_VERSION = "1.0"

#: legacy *生产*运行所用的复位位（home 位），位于场地后方 ``FIELD_LEN / 2 + 50`` 处。
#: legacy 实例文件不存储该值，因此在复现已发表的数值时需显式传入：::
#:
#:     load_instance(path, home=LEGACY_PRODUCTION_HOME)
LEGACY_PRODUCTION_HOME = (-350.0, 0.0, 200.0)


# --------------------------------------------------------------------------- #
# JSON 辅助函数
# --------------------------------------------------------------------------- #
def _json_default(value: Any) -> Any:
    """兜底编码器，处理 numpy 标量 / 数组、位姿、数据类与枚举。"""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Pose):
        return pose_to_dict(value)
    if isinstance(value, enum.Enum):
        return value.value
    if dataclasses.is_dataclass(value):
        return dataclasses.asdict(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"object of type {type(value).__name__} is not JSON serialisable")


def dump_json(obj: Any, path: Union[str, Path], *, indent: int = 2) -> Path:
    """把 ``obj`` 写成 UTF-8 编码的 JSON，并自动创建父目录。"""
    target = Path(path)
    if target.parent and not target.parent.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, ensure_ascii=False, indent=indent, default=_json_default)
    return target


def load_json(path: Union[str, Path]) -> Any:
    """读取一个 JSON 文件。

    这里使用 ``utf-8-sig``，以便同样接受 Windows 工具写出的、带字节顺序标记的
    文件。
    """
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def load_config(path: Union[str, Path]) -> Dict[str, Any]:
    """加载配置文件：``.json`` 原生支持，``.yaml``/``.yml`` 需已安装 PyYAML。"""
    target = Path(path)
    suffix = target.suffix.lower()
    if suffix in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
        except ImportError as exc:  # pragma: no cover - 取决于运行环境
            raise ImportError(
                "reading YAML configs requires PyYAML (pip install pyyaml); "
                "JSON configs need no extra dependency"
            ) from exc
        with target.open("r", encoding="utf-8-sig") as handle:
            return dict(yaml.safe_load(handle) or {})
    return dict(load_json(target))


# --------------------------------------------------------------------------- #
# 位姿的序列化与反序列化
# --------------------------------------------------------------------------- #
def pose_to_dict(pose: Pose) -> Dict[str, float]:
    """序列化平面位姿；非平面的旋转会被显式拒绝。"""
    if not is_planar_z(pose.rotation):
        raise NotImplementedError(
            "only planar (z-rotation) poses can be serialised; extend "
            "pose_to_dict/pose_from_dict for full 6-DOF support"
        )
    return {
        "x": pose.x,
        "y": pose.y,
        "z": pose.z,
        "yaw_deg": pose.yaw_deg,
    }


def pose_from_dict(data: Mapping[str, Any]) -> Pose:
    """:func:`pose_to_dict` 的逆操作（接受 ``yaw_deg``，或单位为弧度的 ``yaw``）。"""
    if "yaw_deg" in data:
        yaw_deg = float(data["yaw_deg"])
    elif "yaw" in data:
        yaw_deg = math.degrees(float(data["yaw"]))
    else:
        yaw_deg = 0.0
    return Pose.from_xyz_yaw_deg(
        float(data.get("x", 0.0)), float(data.get("y", 0.0)), float(data.get("z", 0.0)), yaw_deg
    )


# --------------------------------------------------------------------------- #
# 原生实例格式
# --------------------------------------------------------------------------- #
def instance_to_dict(instance: Instance) -> Dict[str, Any]:
    """把实例序列化为原生 ``msgrp`` 格式。"""
    cups: List[Dict[str, Any]] = []
    for cup in instance.cups:
        entry = {"id": cup.id, "group_id": cup.group_id, **pose_to_dict(cup.offset)}
        if cup.max_load != 1.0:
            entry["max_load"] = cup.max_load
        if cup.reliability != 1.0:
            entry["reliability"] = cup.reliability
        cups.append(entry)

    parts: List[Dict[str, Any]] = []
    for part in instance.parts:
        entry = {"id": part.id, **pose_to_dict(part.pose)}
        if part.demand_cups != 1:
            entry["demand_cups"] = part.demand_cups
        if part.weight != 1.0:
            entry["weight"] = part.weight
        parts.append(entry)

    data: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "instance",
        "name": instance.name,
        "home": pose_to_dict(instance.home),
        "motion": instance.motion.to_dict(),
        "field_size": list(instance.field_size) if instance.field_size else None,
        "parts": parts,
        "cups": cups,
        "cup_groups": [
            {
                "group_id": group.id,
                "cup_ids": list(group.cup_ids),
                "center": list(group.center) if group.center else None,
            }
            for group in instance.cup_groups
        ],
        "forbidden": [list(pair) for pair in instance.forbidden_pairs()],
        "meta": _jsonable_meta(instance.meta),
    }
    return data


def _jsonable_meta(meta: Mapping[str, Any]) -> Dict[str, Any]:
    """丢弃无法序列化的 meta 值，而不是让整次写出失败。"""
    safe: Dict[str, Any] = {}
    for key, value in meta.items():
        try:
            json.dumps(value, default=_json_default)
        except TypeError:
            safe[key] = repr(value)
        else:
            safe[key] = value
    return safe


def instance_from_dict(data: Mapping[str, Any]) -> Instance:
    """由原生格式重建实例。"""
    if data.get("kind") not in (None, "instance"):
        raise ValueError(f"not an instance document: kind={data.get('kind')!r}")

    parts = [
        Part(
            id=int(item["id"]),
            pose=pose_from_dict(item),
            demand_cups=int(item.get("demand_cups", 1)),
            weight=float(item.get("weight", 1.0)),
        )
        for item in data["parts"]
    ]
    cups = [
        Cup(
            id=int(item["id"]),
            offset=pose_from_dict(item),
            group_id=int(item["group_id"]),
            max_load=float(item.get("max_load", 1.0)),
            reliability=float(item.get("reliability", 1.0)),
        )
        for item in data["cups"]
    ]
    groups = [
        CupGroup(
            id=int(item["group_id"]),
            cup_ids=tuple(int(c) for c in item["cup_ids"]),
            center=tuple(item["center"]) if item.get("center") else None,
        )
        for item in data["cup_groups"]
    ]

    n_parts, n_cups = len(parts), len(cups)
    forbidden_pairs = data.get("forbidden") or []
    forbidden = None
    if forbidden_pairs:
        index_of_part = {p.id: i for i, p in enumerate(parts)}
        index_of_cup = {c.id: j for j, c in enumerate(cups)}
        forbidden = np.zeros((n_parts, n_cups), dtype=bool)
        for part_id, cup_id in forbidden_pairs:
            forbidden[index_of_part[int(part_id)], index_of_cup[int(cup_id)]] = True

    field_size = data.get("field_size")
    meta = dict(data.get("meta", {}))
    known = {
        "schema_version",
        "kind",
        "name",
        "home",
        "motion",
        "field_size",
        "parts",
        "cups",
        "cup_groups",
        "forbidden",
        "meta",
    }
    extra = {k: v for k, v in data.items() if k not in known}
    if extra:
        meta["extra_keys"] = extra

    instance = Instance(
        name=str(data.get("name", "instance")),
        parts=parts,
        cups=cups,
        cup_groups=groups,
        home=pose_from_dict(data.get("home", {"x": 0.0, "y": 0.0, "z": 0.0})),
        motion=MotionConfig.from_dict(data.get("motion")),
        field_size=(float(field_size[0]), float(field_size[1])) if field_size else None,
        forbidden=forbidden,
        meta=meta,
    )
    return instance.validate()


def save_instance(instance: Instance, path: Union[str, Path]) -> Path:
    """把实例写入磁盘。"""
    return dump_json(instance_to_dict(instance), path)


# --------------------------------------------------------------------------- #
# legacy 实例格式
# --------------------------------------------------------------------------- #
def is_legacy_instance(data: Mapping[str, Any]) -> bool:
    """若该映射看起来像 legacy ``generated_tool_and_parts.json``，则返回 ``True``。"""
    return "tool" in data and "parts" in data and "cups" in dict(data.get("tool", {}))


def instance_from_legacy_dict(
    data: Mapping[str, Any],
    *,
    name: Optional[str] = None,
    home: Optional[Sequence[float]] = None,
    motion: Optional[Mapping[str, Any]] = None,
) -> Instance:
    """加载 legacy 数据集。

    legacy 文件把吸盘安装偏移存为 ``local_x`` / ``local_y``（世界位置减去 TCP
    位置），外加 ``rz``（吸盘在 TCP 坐标系下的 z 偏移，在所有已存储数据集中均为
    ``0``）。零件使用以度为单位的 ``angle``。

    参数
    ----
    home:
        要使用的复位位（home 位）。legacy 实例文件不含该值；生产运行使用
        :data:`LEGACY_PRODUCTION_HOME`，而此处默认采用文件自身的
        ``tool.tcp``。若存在 ``data['motion_config']`` 则读取它
        （它出现在 legacy *结果* 文件中）。
    motion:
        可选的运动参数；否则使用 ``data['motion_config']``。
    """
    tool = dict(data["tool"])
    tcp = dict(tool.get("tcp", {}))
    tcp_x, tcp_y = float(tcp.get("x", 0.0)), float(tcp.get("y", 0.0))

    cups: List[Cup] = []
    for item in tool.get("cups", []):
        local_x = float(item.get("local_x", float(item.get("x", 0.0)) - tcp_x))
        local_y = float(item.get("local_y", float(item.get("y", 0.0)) - tcp_y))
        local_z = float(item.get("rz", 0.0))
        cups.append(
            Cup(
                id=int(item["id"]),
                offset=Pose.translation(local_x, local_y, local_z),
                group_id=int(item.get("group_id", 0)),
                meta={"legacy_world": [item.get("x"), item.get("y"), item.get("z")]},
            )
        )

    groups: List[CupGroup] = []
    for item in tool.get("cup_groups", []):
        center = None
        if "center_x" in item and "center_y" in item:
            center = (float(item["center_x"]), float(item["center_y"]))
        groups.append(
            CupGroup(
                id=int(item["group_id"]),
                cup_ids=tuple(int(c) for c in item["cup_ids"]),
                center=center,
            )
        )
    if not groups:
        by_group: Dict[int, List[int]] = {}
        for cup in cups:
            by_group.setdefault(cup.group_id, []).append(cup.id)
        groups = [
            CupGroup(id=gid, cup_ids=tuple(sorted(ids)))
            for gid, ids in sorted(by_group.items())
        ]

    parts: List[Part] = []
    for item in data.get("parts", []):
        parts.append(
            Part(
                id=int(item["id"]),
                pose=Pose.from_xyz_yaw_deg(
                    float(item.get("x", 0.0)),
                    float(item.get("y", 0.0)),
                    float(item.get("z", 0.0)),
                    float(item.get("angle", 0.0)),
                ),
                meta={"legacy_group_id": item.get("group_id")},
            )
        )

    if motion is not None:
        motion_config = MotionConfig.from_dict(motion)
    else:
        motion_config = MotionConfig.from_dict(data.get("motion_config"))

    if home is not None:
        home_pose = Pose.translation(*[float(v) for v in home])
    elif data.get("motion_config", {}).get("home_position"):
        home_pose = Pose.translation(
            *[
                float(data["motion_config"]["home_position"].get(key, 0.0))
                for key in ("x", "y", "z")
            ]
        )
    else:
        home_pose = Pose.translation(
            tcp_x, tcp_y, float(tcp.get("z", 0.0))
        )

    config = dict(data.get("config", {}))
    instance = Instance(
        name=name or f"legacy_{len(parts)}p_{len(cups)}c",
        parts=parts,
        cups=cups,
        cup_groups=groups,
        home=home_pose,
        motion=motion_config,
        field_size=(
            float(config["FIELD_LEN"]) if "FIELD_LEN" in config else None,
            float(config["FIELD_WIDE"]) if "FIELD_WIDE" in config else None,
        )
        if "FIELD_LEN" in config
        else None,
        meta={
            "format": "legacy",
            "legacy_config": config,
            "legacy_tcp": tcp,
        },
    )
    return instance.validate()


def load_instance(
    path: Union[str, Path],
    *,
    name: Optional[str] = None,
    home: Optional[Sequence[float]] = None,
    motion: Optional[Mapping[str, Any]] = None,
) -> Instance:
    """从原生或 legacy 格式加载实例。"""
    data = load_json(path)
    if is_legacy_instance(data):
        return instance_from_legacy_dict(data, name=name, home=home, motion=motion)
    instance = instance_from_dict(data)
    if name:
        instance.name = name
    return instance


# --------------------------------------------------------------------------- #
# 解
# --------------------------------------------------------------------------- #
def save_solution(solution: Solution, path: Union[str, Path]) -> Path:
    """把解写入磁盘。"""
    return dump_json(solution.as_dict(), path)


def load_solution(path: Union[str, Path]) -> Solution:
    """读取由 :func:`save_solution` 写出的解（或 legacy 格式）。"""
    data = load_json(path)
    if "rounds" in data and data.get("rounds") and "part_order" in data["rounds"][0]:
        return solution_from_legacy_result(data)
    return Solution.from_dict(data)


def solution_from_legacy_result(
    data: Mapping[str, Any], *, instance_name: Optional[str] = None
) -> Solution:
    """把 legacy ``part_path_result.json`` 转换为 :class:`Solution`。

    legacy 的轮次存储 ``part_order``，外加由 ``{step, part_id, cup_id}`` 条目
    组成的 ``sequence`` 以及每轮的 ``cost``；代价明细位于顶层 ``cost_detail``
    之下。由于 legacy 文件没有逐轮明细，故只有轮次总代价能被精确还原。
    """
    detail = dict(data.get("cost_detail", {}))
    rounds: List[RoundSolution] = []
    for item in data.get("rounds", []):
        sequence = item.get("sequence") or []
        part_ids = [int(entry["part_id"]) for entry in sequence]
        cup_ids = [int(entry["cup_id"]) for entry in sequence]
        if not part_ids:
            part_ids = [int(p) for p in item.get("part_order", [])]
            cup_ids = []
        total = float(item.get("cost", 0.0))
        rounds.append(
            RoundSolution(
                index=int(item.get("round", len(rounds))),
                group_id=int(item.get("group_id", -1)),
                part_ids=tuple(part_ids),
                cup_ids=tuple(cup_ids),
                internal=total,
                meta={"legacy_cost": total},
            )
        )
    input_files = data.get("input_files") or []
    return Solution(
        instance_name=instance_name or (Path(input_files[0]).stem if input_files else ""),
        cost_model=str(data.get("cost_model", "euclidean")),
        regime=str(data.get("home_return_model", CostRegime.PER_ROUND.value)),
        rounds=rounds,
        meta={
            "format": "legacy_result",
            "algorithm": data.get("algorithm"),
            "legacy_total_cost": data.get("total_cost"),
            "legacy_cost_detail": detail,
            "evals": data.get("evals"),
            "runtime_sec": data.get("runtime_sec"),
        },
    )
