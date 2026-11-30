"""实验层：配置、种子循环与结果报告。"""

from __future__ import annotations

from .config import RunConfig
from .runner import (
    build_instance,
    make_evaluator,
    report_table,
    run,
    summarise,
)

__all__ = [
    "RunConfig",
    "build_instance",
    "make_evaluator",
    "report_table",
    "run",
    "summarise",
]
