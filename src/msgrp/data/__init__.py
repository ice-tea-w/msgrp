"""数据层：实例（构件）生成与 JSON 持久化。"""

from __future__ import annotations

from .generators import (
    CUP_LAYOUTS,
    FORBIDDEN_RULES,
    LEGACY_SPIRAL_CENTERS,
    PART_LAYOUTS,
    CupLayout,
    InstanceConfig,
    generate_instance,
)
from .io import (
    LEGACY_PRODUCTION_HOME,
    SCHEMA_VERSION,
    dump_json,
    instance_from_dict,
    instance_from_legacy_dict,
    instance_to_dict,
    is_legacy_instance,
    load_config,
    load_instance,
    load_json,
    load_solution,
    save_instance,
    save_solution,
    solution_from_legacy_result,
)

__all__ = [
    "CUP_LAYOUTS",
    "FORBIDDEN_RULES",
    "LEGACY_SPIRAL_CENTERS",
    "PART_LAYOUTS",
    "CupLayout",
    "InstanceConfig",
    "generate_instance",
    "LEGACY_PRODUCTION_HOME",
    "SCHEMA_VERSION",
    "dump_json",
    "instance_from_dict",
    "instance_from_legacy_dict",
    "instance_to_dict",
    "is_legacy_instance",
    "load_config",
    "load_instance",
    "load_json",
    "load_solution",
    "save_instance",
    "save_solution",
    "solution_from_legacy_result",
]
