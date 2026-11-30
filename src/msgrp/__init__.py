"""MSGRP —— 多吸盘抓取器路径规划问题研究框架。

本框架研究的三阶段分解
----------------------
1. **聚类**（``msgrp.decomposition.clustering``）：在工具单轮容量约束下，
   把零件集合划分为若干吸取*轮次*。
2. **零件吸取顺序**（``msgrp.decomposition.ordering`` + ``msgrp.search``）：
   确定零件的访问顺序。
3. **吸盘分配**（``msgrp.decomposition.assignment``）：在划分与顺序固定时，
   精确判定由哪个物理吸盘吸取哪个零件。

三个阶段通过 ``msgrp.decomposition.interfaces`` 中的抽象接口对外暴露，
并由 :class:`msgrp.evaluation.pipeline.Evaluator` 组装为可执行的解；
该评估器实现*真实解嵌入评价*原则：候选解依据完整分配后的
(part, cup) 序列的真实 TCP 运动代价评分，而不是依据几何代理量。

各阶段预留的扩展位置参见 ``docs/architecture.md`` 与
``docs/extension_points.md``。
"""

from __future__ import annotations

from .version import __version__

__all__ = ["__version__"]
