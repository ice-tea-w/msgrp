"""可选的绘图功能（需要 matplotlib）。"""

from __future__ import annotations

from .plots import (
    plot_cluster_seams,
    plot_instance,
    plot_solution,
    save_figure,
    seam_costs,
)

__all__ = [
    "plot_instance",
    "plot_solution",
    "plot_cluster_seams",
    "seam_costs",
    "save_figure",
]
