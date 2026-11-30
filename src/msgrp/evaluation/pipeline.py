"""阶段编排——*真实解嵌入*的评价器。

候选方案按其完整 ``(part, cup)`` 序列的真实成本打分，而绝不使用几何代理（近似）
指标。具体而言，:meth:`Evaluator.evaluate` 依次运行三个阶段，并返回一个
:class:`~msgrp.core.solution.Solution`，其成本由真实的 TCP 位姿算出：

.. code-block:: text

    1. 划分 (Clusterer)               : 零件序列 -> 轮次
    2. 排序（已含在序列中 / Orderer）  : 轮次内的访问顺序
    3. 分配 (Assigner，精确求解)       : (part, cup) 配对
    4. 核算（本模块）                  : TCP 位姿 -> entry/internal/connection/exit

阶段 3 是精确求解的，因此这里返回的成本是给定轮次划分与顺序下*可达的最优*成本。
于是搜索需要决策的一切都被限制在阶段 1-2，这正是"精确目标函数"得以承受的原因。

成本核算口径
------------
``PER_ROUND``（默认）
    每一轮都从 ``home`` 出发并返回 ``home``：
    ``Z_r = d(home, x_1) + sum d(x_p, x_{p+1}) + d(x_n, home)``。
    由于进入项与退出项属于单个轮次，"片段到吸盘组"的分配问题*就是*真实目标函数
    ——此时分解是严格的。
``CONTINUOUS``
    各轮次串联起来：``connection`` 成本取代了反复的返回 home 运动，只有最初的进入
    与最末的退出涉及 ``home``。此时分解后的目标函数是真实成本的严格下界。

两种口径都实现的原因在于：核算口径会改变分解的最优性结构（在 ``CONTINUOUS`` 下
实测约 28% 的间隙）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.cost_models import CostModel
from ..core.instance import Instance
from ..core.paths import path_cost, step_array
from ..core.solution import RoundSolution, Solution
from ..core.types import CostRegime
from ..decomposition.assignment import (
    LocalDPHungarianAssigner,
    PoseTables,
    build_pose_tables,
)
from ..decomposition.clustering import SequentialClusterer
from ..decomposition.interfaces import (
    ASSIGNERS,
    CLUSTERERS,
    ORDERERS,
    Assigner,
    Clusterer,
    Orderer,
    PartitionResult,
)
from ..decomposition.ordering import AsGivenOrderer

__all__ = ["Evaluator"]


@dataclass
class EvaluationTrace:
    """最近一次评估的诊断信息（划分、目标值、耗时）。"""

    partition: PartitionResult
    decomposed_objective: float
    feasible: bool
    meta: Dict[str, Any]


class Evaluator:
    """把三个阶段组合成可执行方案，并对其进行精确打分。

    参数
    ----------
    instance:
        问题实例。
    cost_model:
        任意 :class:`~msgrp.core.cost_models.CostModel`；它会 ``bind`` 到实例的
        运动配置上，使带可选参数的代价模型能够取到实例中的取值。
    regime:
        ``"per_round"``（默认）或 ``"continuous"``。
    assigner, clusterer, orderer:
        各阶段的实现；默认分别是精确的
        :class:`~msgrp.decomposition.assignment.LocalDPHungarianAssigner`、旧版
        :class:`~msgrp.decomposition.clustering.SequentialClusterer` 与
        :class:`~msgrp.decomposition.ordering.AsGivenOrderer`。
    """

    def __init__(
        self,
        instance: Instance,
        cost_model: CostModel,
        *,
        regime: "CostRegime | str" = CostRegime.PER_ROUND,
        assigner: Optional[Assigner] = None,
        clusterer: Optional[Clusterer] = None,
        orderer: Optional[Orderer] = None,
    ) -> None:
        self.instance = instance
        self.cost_model = cost_model.bind(instance.motion)
        self.regime = CostRegime.from_value(regime)
        self.assigner: Assigner = assigner or LocalDPHungarianAssigner()
        self.clusterer: Clusterer = clusterer or SequentialClusterer()
        self.orderer: Orderer = orderer or AsGivenOrderer()

        self.tables: PoseTables = build_pose_tables(instance)
        self.assigner.prepare(instance, self.cost_model)

        self.n_evaluations = 0
        self.last_trace: Optional[EvaluationTrace] = None

    # ------------------------------------------------------------- 成本核算
    def round_positions(
        self, segment: Sequence[int], cup_ids: Sequence[int]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """一轮 ``(part, cup)`` 序列中 TCP 的位置与偏航角。"""
        rows = [self.instance.part_index(pid) for pid in segment]
        cols = [self.instance.cup_index(cid) for cid in cup_ids]
        return self.tables.positions[rows, cols], self.tables.yaws[rows, cols]

    def _build_round(
        self,
        index: int,
        n_rounds: int,
        segment: Sequence[int],
        group_id: int,
        cup_ids: Sequence[int],
        previous_tail: Optional[Tuple[np.ndarray, float]],
    ) -> Tuple[RoundSolution, Optional[Tuple[np.ndarray, float]]]:
        """核算一轮；返回该轮次及用于串联的末端位姿。"""
        positions, yaws = self.round_positions(segment, cup_ids)
        internal = path_cost(self.cost_model, positions, yaws)

        entry = 0.0
        connection = 0.0
        exit_cost = 0.0
        if len(positions):
            first = (positions[:1], yaws[:1])
            last = (positions[-1:], yaws[-1:])
            home = (self.tables.home_position, self.tables.home_yaw)
            if self.regime is CostRegime.PER_ROUND:
                entry = float(
                    np.asarray(
                        self.cost_model.step(home[0], home[1], first[0], first[1])
                    ).reshape(-1)[0]
                )
                exit_cost = float(
                    np.asarray(
                        self.cost_model.step(last[0], last[1], home[0], home[1])
                    ).reshape(-1)[0]
                )
            else:
                # CONTINUOUS / NO_HOME：都只按"上一片段的末端位姿"衔接。
                if previous_tail is not None:
                    connection = float(
                        np.asarray(
                            self.cost_model.step(
                                previous_tail[0], previous_tail[1], first[0], first[1]
                            )
                        ).reshape(-1)[0]
                    )
                if self.regime is CostRegime.CONTINUOUS:
                    if previous_tail is None:
                        entry = float(
                            np.asarray(
                                self.cost_model.step(home[0], home[1], first[0], first[1])
                            ).reshape(-1)[0]
                        )
                    if index == n_rounds - 1:
                        exit_cost = float(
                            np.asarray(
                                self.cost_model.step(last[0], last[1], home[0], home[1])
                            ).reshape(-1)[0]
                        )
                # NO_HOME：entry = exit = 0（两个端点自由），只保留 connection。

        motion = self.instance.motion
        suction = float(len(segment)) * float(motion.t_suction)
        if len(segment):
            suction += float(motion.t_release)

        round_solution = RoundSolution(
            index=index,
            group_id=group_id,
            part_ids=tuple(int(p) for p in segment),
            cup_ids=tuple(int(c) for c in cup_ids),
            entry=entry,
            internal=internal,
            connection=connection,
            exit=exit_cost,
            suction=suction,
        )
        tail = (positions[-1], float(yaws[-1])) if len(positions) else previous_tail
        return round_solution, tail

    # -------------------------------------------------------------- 主接口
    def evaluate(
        self,
        ordered_part_ids: Optional[Sequence[int]] = None,
        *,
        partition: Optional[PartitionResult] = None,
    ) -> Solution:
        """构建并给一个方案打分。

        参数
        ----------
        ordered_part_ids:
            全局零件吸取顺序。给出后它即为准据：聚类只决定该序列在哪里切开，而
            轮内顺序就是该序列本身（经典的搜索表示方式）。
        partition:
            显式给定的轮次划分；其优先级高于 ``ordered_part_ids``。各片段按给定
            原样使用，不再经由 orderer 重新排序。

        当两个参数都未给出时，由 clusterer 对实例做轮次划分，并由 orderer 对
        每一轮排序。
        """
        self.n_evaluations += 1

        if partition is not None:
            result = partition
        elif ordered_part_ids is not None:
            result = self.clusterer.partition(self.instance, ordered_part_ids)
        else:
            result = self.clusterer.partition(self.instance)
            result = PartitionResult(
                segments=tuple(
                    self.orderer.order(
                        self.instance, segment, cost_model=self.cost_model
                    )
                    for segment in result.segments
                ),
                group_ids=result.group_ids,
                meta={**result.meta, "ordered_by": self.orderer.describe()},
            )

        segments = result.segments
        assignment = self.assigner.assign(
            self.instance, self.cost_model, segments, regime=self.regime
        )

        solution = Solution(
            instance_name=self.instance.name,
            cost_model=self.cost_model.name,
            regime=self.regime.value,
            feasible=assignment.feasible,
            rounds=[],
            meta={
                "partition": result.describe(),
                "assigner": self.assigner.describe(),
                "cost_model": self.cost_model.describe(),
                "clustering": self.clusterer.describe(),
                "decomposed_objective": assignment.decomposed_objective
                if assignment.feasible
                else None,
            },
        )

        self.last_trace = EvaluationTrace(
            partition=result,
            decomposed_objective=assignment.decomposed_objective
            if assignment.feasible
            else float("inf"),
            feasible=assignment.feasible,
            meta={"cost_matrix": assignment.cost_matrix},
        )

        if not assignment.feasible:
            return solution

        previous_tail: Optional[Tuple[np.ndarray, float]] = None
        for index, (segment, group_id, cup_ids) in enumerate(
            zip(segments, assignment.group_ids, assignment.cup_ids)
        ):
            round_solution, previous_tail = self._build_round(
                index, len(segments), segment, group_id, cup_ids, previous_tail
            )
            solution.rounds.append(round_solution)

        return solution

    # ---------------------------------------------------------------- 辅助函数
    def objective(self, ordered_part_ids: Sequence[int]) -> float:
        """某个零件顺序的目标函数值（不可行时为 ``inf``）。

        这正是搜索所最小化的函数；它与启发式算法候选评价所调用的机制完全一致。
        """
        return self.evaluate(ordered_part_ids).total_cost

    def describe(self) -> Dict[str, Any]:
        """整条流水线的可序列化描述。"""
        return {
            "instance": self.instance.name,
            "cost_model": self.cost_model.describe(),
            "regime": self.regime.value,
            "clusterer": self.clusterer.describe(),
            "orderer": self.orderer.describe(),
            "assigner": self.assigner.describe(),
        }

    @classmethod
    def from_config(
        cls, instance: Instance, config: Dict[str, Any]
    ) -> "Evaluator":
        """由配置映射构建一个评价器。

        可识别的键：``cost_model``、``regime``、``clusterer``、``orderer``、
        ``assigner``——每个键的取值要么是一个名称，要么是
        ``{"name": ..., "params": {...}}``。
        """
        from ..core.cost_models import COST_MODELS

        cost_model = COST_MODELS.build(config.get("cost_model", "euclidean"))
        return cls(
            instance,
            cost_model,
            regime=config.get("regime", CostRegime.PER_ROUND),
            clusterer=CLUSTERERS.build(config["clusterer"])
            if config.get("clusterer")
            else None,
            orderer=ORDERERS.build(config["orderer"]) if config.get("orderer") else None,
            assigner=ASSIGNERS.build(config["assigner"])
            if config.get("assigner")
            else None,
        )
