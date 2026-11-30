"""构件（实例）生成 —— 即“构件生成”层。

一个**实例**是 (tool, parts) 这一对：

* *tool* 是一组吸盘，并划分为若干吸盘组；每个吸盘携带一个 TCP 坐标系下的安装
  偏移，正是这一偏移使得 ``(part, cup)`` 配对的 TCP 位姿依赖于具体吸盘；
* *parts* 是待抓取的物体，每个物体带有一个抓取位姿；
* 可选地，一个 *forbidden* 掩码标记物理上不可行的 ``(part, cup)`` 配对
  （吸盘不可达、碰撞、禁忌抓取区域）。

一切都由 :class:`InstanceConfig` 驱动，它是一个可序列化的普通配置对象，因此数据集
可以用 JSON 描述，并能依据种子逐位重新生成。

向后兼容
--------
``legacy_spiral`` 吸盘布局与 ``legacy_uniform`` 零件布局精确复现上一代流水线的
``module1_spiral_groups.py``（相同的中心、相同的标准库 ``random`` 抽样顺序、相同的
4 位小数取整），从而保证结果与既有数据集可比。``tests/test_generators.py``
依据已存储的 ``generated_tool_and_parts.json`` 对此加以校验。

扩展点
------
* ``CUP_LAYOUTS``   -- 新增一种工具几何（网格、随机，或*设计*布局：
  吸盘布局与路径规划的协同设计，见 ``docs/extension_points.md`` X1）。
* ``PART_LAYOUTS``  -- 新增一种零件空间分布（均匀 / 聚簇 / 网格 / 真实视觉数据）。
* ``FORBIDDEN_RULES`` -- 新增一条物理可行性规则（可达性、碰撞、抓取面积），
  分配阶段会自动遵守该规则。
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..core.geometry import Pose
from ..core.instance import Instance
from ..core.registry import Registry
from ..core.types import Cup, CupGroup, MotionConfig, Part

__all__ = [
    "InstanceConfig",
    "CupLayout",
    "generate_instance",
    "CUP_LAYOUTS",
    "PART_LAYOUTS",
    "FORBIDDEN_RULES",
    "LEGACY_SPIRAL_CENTERS",
]

#: legacy 螺旋布局的吸盘组中心（单位 cm），按螺旋顺序排列。
#: 第 0 组由吸盘网格决定，见 :func:`_legacy_centers`。
LEGACY_SPIRAL_CENTERS: Tuple[Tuple[float, float], ...] = (
    (100.0, -80.0),
    (-100.0, -80.0),
    (-100.0, 80.0),
    (100.0, 160.0),
    (200.0, 160.0),
    (200.0, 80.0),
    (200.0, -80.0),
    (200.0, -160.0),
    (100.0, -160.0),
    (-100.0, -160.0),
    (-200.0, -160.0),
    (-200.0, -80.0),
    (-200.0, 80.0),
    (-200.0, 160.0),
)

#: 吸盘布局工厂的注册表，签名为 ``factory(config, rng) -> CupLayout``。
CUP_LAYOUTS: Registry[CupLayout] = Registry("cup layout")

#: 零件布局工厂的注册表，签名为 ``factory(config, n_parts, rng) -> list[Part]``。
PART_LAYOUTS: Registry[List[Part]] = Registry("part layout")

#: 可行性规则工厂的注册表，签名为
#: ``factory(config, n_parts, n_cups, rng) -> list[(part_id, cup_id)]``。
FORBIDDEN_RULES: Registry[List[Tuple[int, int]]] = Registry("forbidden-pair rule")

_CONFIG_FIELDS = (
    "name",
    "seed",
    "cup_layout",
    "cup_layout_params",
    "n_groups",
    "cup_cols",
    "cup_rows",
    "cup_spacing_x",
    "cup_spacing_y",
    "group_centers",
    "tcp",
    "cup_z_offset",
    "part_layout",
    "part_layout_params",
    "parts_per_group",
    "n_parts",
    "field_size",
    "demand_cups",
    "part_z",
    "motion",
    "home",
    "forbidden_rule",
    "forbidden_params",
    "meta",
)


# --------------------------------------------------------------------------- #
# 配置
# --------------------------------------------------------------------------- #
@dataclass
class InstanceConfig:
    """所生成实例的可序列化描述。

    默认值复现 legacy 生产数据集：5 个吸盘组、每组 3x2 个吸盘（共 30 个吸盘），
    30 个零件在 600 x 500 的场地上均匀分布，seed 为 42，
    复位位（home 位）位于 ``(-350, 0, 200)``。
    """

    name: str = "legacy_30"
    seed: Optional[int] = 42

    # --- 工具 ---
    cup_layout: str = "legacy_spiral"
    cup_layout_params: Dict[str, Any] = field(default_factory=dict)
    n_groups: int = 5
    cup_cols: int = 2
    cup_rows: int = 3
    cup_spacing_x: float = 40.0
    cup_spacing_y: float = 40.0
    group_centers: Optional[List[Tuple[float, float]]] = None
    tcp: Tuple[float, float, float] = (0.0, 0.0, 200.0)
    cup_z_offset: float = 0.0

    # --- 零件 ---
    part_layout: str = "legacy_uniform"
    part_layout_params: Dict[str, Any] = field(default_factory=dict)
    parts_per_group: Optional[int] = None
    n_parts: Optional[int] = None
    field_size: Tuple[float, float] = (600.0, 500.0)
    demand_cups: int = 1
    part_z: float = 0.0

    # --- 工艺 / 可行性 ---
    motion: Dict[str, Any] = field(default_factory=dict)
    home: Optional[Tuple[float, float, float]] = None
    forbidden_rule: str = "none"
    forbidden_params: Dict[str, Any] = field(default_factory=dict)

    meta: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------- 派生量
    @property
    def cups_per_group(self) -> int:
        """单个吸盘组内的吸盘数量（``cup_rows * cup_cols``）。"""
        return int(self.cup_rows) * int(self.cup_cols)

    @property
    def parts_per_group_resolved(self) -> int:
        """在计算总数之前，分配给每个吸盘组的零件数量。"""
        return int(self.parts_per_group) if self.parts_per_group else self.cups_per_group

    @property
    def total_cups(self) -> int:
        """工具的全部吸盘数量。"""
        return int(self.n_groups) * self.cups_per_group

    @property
    def total_parts(self) -> int:
        """零件的总数。"""
        if self.n_parts is not None:
            return int(self.n_parts)
        return int(self.n_groups) * self.parts_per_group_resolved

    # -------------------------------------------------------------- 序列化 / 反序列化
    def to_dict(self) -> Dict[str, Any]:
        """可直接写入 JSON 的表示（元组转换为列表）。"""
        data: Dict[str, Any] = {}
        for name in _CONFIG_FIELDS:
            value = getattr(self, name)
            if isinstance(value, tuple):
                value = list(value)
            elif name == "group_centers" and value is not None:
                value = [list(centre) for centre in value]
            data[name] = value
        data["cups_per_group"] = self.cups_per_group
        data["total_cups"] = self.total_cups
        data["total_parts"] = self.total_parts
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "InstanceConfig":
        """由映射构建，拒绝未知的键。"""
        payload = dict(data)
        for derived in ("cups_per_group", "total_cups", "total_parts"):
            payload.pop(derived, None)
        unknown = sorted(set(payload) - set(_CONFIG_FIELDS))
        if unknown:
            raise ValueError(
                f"unknown InstanceConfig key(s): {', '.join(unknown)}; "
                f"allowed: {', '.join(_CONFIG_FIELDS)}"
            )
        if payload.get("group_centers") is not None:
            payload["group_centers"] = [
                tuple(float(v) for v in centre) for centre in payload["group_centers"]
            ]
        for key in ("field_size", "tcp", "home"):
            if payload.get(key) is not None:
                payload[key] = tuple(float(v) for v in payload[key])
        return cls(**payload)


@dataclass
class CupLayout:
    """工具：吸盘及其分组。"""

    cups: List[Cup]
    groups: List[CupGroup]


# --------------------------------------------------------------------------- #
# 吸盘布局
# --------------------------------------------------------------------------- #
def _legacy_centers(config: InstanceConfig) -> List[Tuple[float, float]]:
    """legacy 螺旋中心；第 0 组由吸盘网格尺寸算出。"""
    first = (
        (config.cup_cols + 1) * config.cup_spacing_x / 2.0,
        (config.cup_rows + 1) * config.cup_spacing_y / 2.0,
    )
    all_centres = [first, *LEGACY_SPIRAL_CENTERS]
    if config.n_groups > len(all_centres):
        raise ValueError(
            f"legacy_spiral defines {len(all_centres)} group centres, "
            f"n_groups={config.n_groups} requested"
        )
    return all_centres[: config.n_groups]


def _build_cups_on_centers(
    config: InstanceConfig, centers: Sequence[Tuple[float, float]]
) -> CupLayout:
    """在每个中心周围放置一个 ``cup_rows x cup_cols`` 的吸盘网格。

    吸盘组中心位于世界坐标系，而吸盘偏移在 TCP 坐标系下表示 —— 因此需要减去
    TCP 位置，与 legacy 生成器完全一致。吸盘 id 按行优先、逐组依次分配。
    """
    cols, rows = int(config.cup_cols), int(config.cup_rows)
    spx, spy = float(config.cup_spacing_x), float(config.cup_spacing_y)
    width = (cols - 1) * spx
    height = (rows - 1) * spy
    tcp_x, tcp_y = float(config.tcp[0]), float(config.tcp[1])

    cups: List[Cup] = []
    groups: List[CupGroup] = []
    cup_id = 0
    for group_index, (centre_x, centre_y) in enumerate(centers):
        ids: List[int] = []
        for row in range(rows):
            for col in range(cols):
                world_x = centre_x - width / 2.0 + col * spx
                world_y = centre_y - height / 2.0 + row * spy
                cups.append(
                    Cup(
                        id=cup_id,
                        offset=Pose.translation(
                            world_x - tcp_x, world_y - tcp_y, config.cup_z_offset
                        ),
                        group_id=group_index,
                        meta={"world_x": world_x, "world_y": world_y},
                    )
                )
                ids.append(cup_id)
                cup_id += 1
        groups.append(
            CupGroup(id=group_index, cup_ids=tuple(ids), center=(centre_x, centre_y))
        )
    return CupLayout(cups=cups, groups=groups)


@CUP_LAYOUTS("legacy_spiral")
def legacy_spiral_layout(config: InstanceConfig, rng: np.random.Generator) -> CupLayout:
    """吸盘组的 legacy 顺时针螺旋排布（精确移植）。"""
    centers = (
        list(config.group_centers)
        if config.group_centers is not None
        else _legacy_centers(config)
    )
    return _build_cups_on_centers(config, centers)


@CUP_LAYOUTS("grid_groups")
def grid_groups_layout(config: InstanceConfig, rng: np.random.Generator) -> CupLayout:
    """把吸盘组中心布置在规则矩形上（参数见 ``cup_layout_params``）。

    参数：``center_cols``、``center_rows``（默认由 ``n_groups`` 推出）、
    ``center_spacing_x``、``center_spacing_y``。
    """
    params = dict(config.cup_layout_params or {})
    center_rows = int(params.get("center_rows", config.n_groups))
    center_cols = int(params.get("center_cols", 1))
    if center_rows * center_cols < config.n_groups:
        raise ValueError(
            "grid_groups: center_rows * center_cols must cover n_groups "
            f"({center_rows}*{center_cols} < {config.n_groups})"
        )
    spx = float(params.get("center_spacing_x", 200.0))
    spy = float(params.get("center_spacing_y", 160.0))
    centers: List[Tuple[float, float]] = []
    for row in range(center_rows):
        for col in range(center_cols):
            if len(centers) >= config.n_groups:
                break
            centers.append(
                ((col - (center_cols - 1) / 2.0) * spx, (row - (center_rows - 1) / 2.0) * spy)
            )
    return _build_cups_on_centers(config, centers)


@CUP_LAYOUTS("random_groups")
def random_groups_layout(config: InstanceConfig, rng: np.random.Generator) -> CupLayout:
    """吸盘组中心在场地内均匀抽样（参数见 ``cup_layout_params``）。

    参数：``area`` = ``[x_min, x_max, y_min, y_max]``（默认：场地尺寸）。
    """
    params = dict(config.cup_layout_params or {})
    half_len, half_wid = config.field_size[0] / 2.0, config.field_size[1] / 2.0
    area = params.get("area", [-half_len, half_len, -half_wid, half_wid])
    x_min, x_max, y_min, y_max = (float(v) for v in area)
    centers = [
        (float(rng.uniform(x_min, x_max)), float(rng.uniform(y_min, y_max)))
        for _ in range(int(config.n_groups))
    ]
    return _build_cups_on_centers(config, centers)


@CUP_LAYOUTS("single_group")
def single_group_layout(config: InstanceConfig, rng: np.random.Generator) -> CupLayout:
    """单个大吸盘组：一个轮次即可抓取全部零件（n_parts <= n_cups）。"""
    centers = config.group_centers if config.group_centers is not None else [(0.0, 0.0)]
    saved_groups = config.n_groups
    try:
        config.n_groups = len(centers)
        return _build_cups_on_centers(config, centers)
    finally:
        config.n_groups = saved_groups


# --------------------------------------------------------------------------- #
# 零件布局
# --------------------------------------------------------------------------- #
def _make_parts(
    positions: np.ndarray,
    yaws_deg: np.ndarray,
    config: InstanceConfig,
    *,
    source: str,
) -> List[Part]:
    parts: List[Part] = []
    for index in range(len(positions)):
        parts.append(
            Part(
                id=index,
                pose=Pose.from_xyz_yaw_deg(
                    float(positions[index, 0]),
                    float(positions[index, 1]),
                    float(config.part_z),
                    float(yaws_deg[index]),
                ),
                demand_cups=int(config.demand_cups),
                meta={"layout": source},
            )
        )
    return parts


@PART_LAYOUTS("legacy_uniform")
def legacy_uniform_parts(
    config: InstanceConfig, n_parts: int, rng: np.random.Generator
) -> List[Part]:
    """legacy 均匀零件生成的精确移植。

    使用标准库 ``random`` 模块（而非 numpy），因为已存储的数据集正是用它生成的；
    每个零件的抽样顺序为 ``x, y, angle``，角度以度为单位、取值 ``[-180, 180]``，
    并按 legacy 写出时的做法统一取整到 4 位小数。
    """
    if config.seed is not None:
        random.seed(config.seed)
    half_len, half_wid = config.field_size[0] / 2.0, config.field_size[1] / 2.0
    positions = np.zeros((n_parts, 2))
    yaws = np.zeros(n_parts)
    for index in range(n_parts):
        x = round(random.uniform(-half_len, half_len), 4)
        y = round(random.uniform(-half_wid, half_wid), 4)
        angle = round(random.uniform(-180.0, 180.0), 4)
        positions[index] = (x, y)
        yaws[index] = angle
    return _make_parts(positions, yaws, config, source="legacy_uniform")


@PART_LAYOUTS("numpy_uniform")
def numpy_uniform_parts(
    config: InstanceConfig, n_parts: int, rng: np.random.Generator
) -> List[Part]:
    """用 numpy 抽样的均匀随机零件（受种子控制，与 legacy 并不逐位相同）。"""
    half_len, half_wid = config.field_size[0] / 2.0, config.field_size[1] / 2.0
    positions = np.column_stack(
        [rng.uniform(-half_len, half_len, n_parts), rng.uniform(-half_wid, half_wid, n_parts)]
    )
    yaws = rng.uniform(-180.0, 180.0, n_parts)
    return _make_parts(positions, yaws, config, source="numpy_uniform")


@PART_LAYOUTS("clustered_gauss")
def clustered_gauss_parts(
    config: InstanceConfig, n_parts: int, rng: np.random.Generator
) -> List[Part]:
    """高斯聚簇的零件分布 —— 贴近实际的“料盒装零件”分布。

    参数：``n_clusters``（默认 ``n_groups``）、``cluster_std``（默认 40）、
    ``center_area``（默认 ``[x_min, x_max, y_min, y_max]``）。
    """
    params = dict(config.part_layout_params or {})
    n_clusters = int(params.get("n_clusters", config.n_groups))
    std = float(params.get("cluster_std", 40.0))
    half_len, half_wid = config.field_size[0] / 2.0, config.field_size[1] / 2.0
    area = params.get("center_area", [-half_len, half_len, -half_wid, half_wid])
    x_min, x_max, y_min, y_max = (float(v) for v in area)
    centers = rng.uniform([x_min, y_min], [x_max, y_max], size=(n_clusters, 2))
    assignment = rng.integers(0, n_clusters, size=n_parts)
    positions = centers[assignment] + rng.normal(0.0, std, size=(n_parts, 2))
    yaws = rng.uniform(-180.0, 180.0, n_parts)
    return _make_parts(positions, yaws, config, source="clustered_gauss")


@PART_LAYOUTS("grid_jittered")
def grid_jittered_parts(
    config: InstanceConfig, n_parts: int, rng: np.random.Generator
) -> List[Part]:
    """带抖动的近似规则零件网格 —— 用于对聚类做压力测试。"""
    params = dict(config.part_layout_params or {})
    jitter = float(params.get("jitter", 5.0))
    cols = int(np.ceil(np.sqrt(n_parts)))
    rows = int(np.ceil(n_parts / cols))
    half_len, half_wid = config.field_size[0] / 2.0, config.field_size[1] / 2.0
    xs = np.linspace(-half_len, half_len, cols)
    ys = np.linspace(-half_wid, half_wid, rows)
    grid = np.array([(x, y) for y in ys for x in xs])[:n_parts]
    positions = grid + rng.normal(0.0, jitter, size=grid.shape)
    yaws = rng.uniform(-180.0, 180.0, n_parts)
    return _make_parts(positions, yaws, config, source="grid_jittered")


# --------------------------------------------------------------------------- #
# 可行性规则
# --------------------------------------------------------------------------- #
@FORBIDDEN_RULES("none")
def no_forbidden(
    config: InstanceConfig, n_parts: int, n_cups: int, rng: np.random.Generator
) -> List[Tuple[int, int]]:
    """不含禁忌配对：经典的无约束模型。"""
    return []


@FORBIDDEN_RULES("random")
def random_forbidden(
    config: InstanceConfig, n_parts: int, n_cups: int, rng: np.random.Generator
) -> List[Tuple[int, int]]:
    """把随机一部分配对标记为不可行。

    参数：``ratio`` 取值于 ``[0, 1]``（默认 0.0）。用于在没有运动学模型的情况下
    研究可达性 / 碰撞约束。
    """
    ratio = float((config.forbidden_params or {}).get("ratio", 0.0))
    if not 0.0 <= ratio <= 1.0:
        raise ValueError("forbidden ratio must be in [0, 1]")
    total = n_parts * n_cups
    count = int(round(ratio * total))
    if count <= 0:
        return []
    flat = rng.choice(total, size=count, replace=False)
    return sorted((int(idx // n_cups), int(idx % n_cups)) for idx in flat)


# --------------------------------------------------------------------------- #
# 组装
# --------------------------------------------------------------------------- #
def _default_home(config: InstanceConfig, motion: MotionConfig) -> Pose:
    """复位位（home 位）：优先显式配置，其次 ``motion.extra['home_position']``，最后取 TCP。"""
    if config.home is not None:
        x, y, z = config.home
        return Pose.translation(float(x), float(y), float(z))
    legacy_home = (motion.extra or {}).get("home_position")
    if isinstance(legacy_home, Mapping):
        return Pose.translation(
            float(legacy_home.get("x", 0.0)),
            float(legacy_home.get("y", 0.0)),
            float(legacy_home.get("z", 0.0)),
        )
    return Pose.translation(*[float(v) for v in config.tcp])


def generate_instance(config: "InstanceConfig | Mapping[str, Any]") -> Instance:
    """由配置构建 :class:`~msgrp.core.instance.Instance`。

    该函数对 ``config.seed`` 是确定性的，并把完整配置记录在
    ``instance.meta["generator"]`` 中，使任何实验结果都能追溯到确切的数据集配方。
    """
    cfg = config if isinstance(config, InstanceConfig) else InstanceConfig.from_dict(config)
    rng = np.random.default_rng(cfg.seed)

    layout = CUP_LAYOUTS.get_factory(cfg.cup_layout)(cfg, rng)
    n_parts = cfg.total_parts
    parts = PART_LAYOUTS.get_factory(cfg.part_layout)(cfg, n_parts, rng)
    motion = MotionConfig.from_dict(cfg.motion)

    forbidden_pairs = FORBIDDEN_RULES.get_factory(cfg.forbidden_rule)(
        cfg, n_parts, len(layout.cups), rng
    )
    forbidden = np.zeros((n_parts, len(layout.cups)), dtype=bool)
    for part_id, cup_id in forbidden_pairs:
        forbidden[part_id, cup_id] = True

    instance = Instance(
        name=cfg.name,
        parts=parts,
        cups=layout.cups,
        cup_groups=layout.groups,
        home=_default_home(cfg, motion),
        motion=motion,
        field_size=(float(cfg.field_size[0]), float(cfg.field_size[1])),
        forbidden=forbidden if forbidden_pairs else None,
        meta={
            "generator": cfg.to_dict(),
            "layout": cfg.cup_layout,
            "part_layout": cfg.part_layout,
            **dict(cfg.meta),
        },
    )
    return instance.validate()
