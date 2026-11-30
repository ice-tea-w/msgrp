"""对方案进行独立复算与结构不变量检查。

本框架发布的每一个数字都应当可以通过回放方案文件来复现：本模块正是做这件事。
它经由与评估器*不同的*代码路径（:mod:`msgrp.core.paths`），根据存储的
``(part, cup)`` 序列重新计算各轮次成本，并检查全部结构不变量（每个吸盘在每轮
中至多使用一次、吸盘属于该轮次对应的吸盘组、禁忌（不可行）配对从未被使用、
每个零件恰好被吸取一次）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from ..core.cost_models import CostModel
from ..core.instance import Instance
from ..core.paths import path_cost
from ..core.solution import Solution
from ..core.types import CostRegime
from ..decomposition.assignment import PoseTables, build_pose_tables

__all__ = ["VerificationReport", "verify_solution"]


@dataclass
class VerificationReport:
    """:func:`verify_solution` 的结果。"""

    ok: bool
    stored_total: float
    recomputed_total: float
    deltas: Dict[str, float] = field(default_factory=dict)
    messages: List[str] = field(default_factory=list)

    @property
    def max_delta(self) -> float:
        """所有已核算分量中最大的绝对偏差。"""
        return max((abs(value) for value in self.deltas.values()), default=0.0)

    def raise_if_failed(self) -> None:
        """用已收集的消息抛出 :class:`AssertionError`。"""
        if not self.ok:
            raise AssertionError(
                "solution verification failed:\n  - " + "\n  - ".join(self.messages)
            )

    def as_dict(self) -> Dict[str, Any]:
        """可序列化的表示。"""
        return {
            "ok": self.ok,
            "stored_total": self.stored_total,
            "recomputed_total": self.recomputed_total,
            "max_delta": self.max_delta,
            "deltas": self.deltas,
            "messages": self.messages,
        }


def verify_solution(
    instance: Instance,
    cost_model: CostModel,
    solution: Solution,
    *,
    regime: Optional["CostRegime | str"] = None,
    tolerance: float = 1e-6,
    tables: Optional[PoseTables] = None,
) -> VerificationReport:
    """复算方案并检查其不变量。

    参数
    ----------
    regime:
        回放所用的成本口径；默认为方案中记录的口径。
    tolerance:
        复算成本分量的绝对容差。
    """
    model = cost_model.bind(instance.motion)
    regime = CostRegime.from_value(regime or solution.regime or CostRegime.PER_ROUND)
    tables = tables or build_pose_tables(instance)

    messages: List[str] = []
    deltas: Dict[str, float] = {}

    if not solution.feasible:
        return VerificationReport(
            ok=True, stored_total=float("inf"), recomputed_total=float("inf"),
            messages=["solution is marked infeasible: nothing to verify"],
        )

    picked: List[int] = []
    recomputed_total = 0.0
    previous_tail: Optional[tuple] = None

    for round_solution in solution.rounds:
        segment = list(round_solution.part_ids)
        cups = list(round_solution.cup_ids)
        picked.extend(segment)

        if len(segment) != len(cups):
            messages.append(
                f"round {round_solution.index}: {len(segment)} parts but {len(cups)} cups"
            )
            continue
        if len(set(cups)) != len(cups):
            messages.append(f"round {round_solution.index}: a cup is used twice")
        if round_solution.group_id >= 0:
            allowed_cups = set(instance.cup_ids_of_group(round_solution.group_id))
            outside = [c for c in cups if c not in allowed_cups]
            if outside:
                messages.append(
                    f"round {round_solution.index}: cups {outside} are not in group "
                    f"{round_solution.group_id}"
                )

        rows = np.asarray([instance.part_index(pid) for pid in segment], dtype=int)
        cols = np.asarray([instance.cup_index(cid) for cid in cups], dtype=int)
        for part_id, cup_id in zip(segment, cups):
            if not instance.is_pair_allowed(part_id, cup_id):
                messages.append(
                    f"round {round_solution.index}: forbidden pair ({part_id}, {cup_id}) is used"
                )

        positions = tables.positions[rows, cols]
        yaws = tables.yaws[rows, cols]
        internal = path_cost(model, positions, yaws)

        entry = connection = exit_cost = 0.0
        if len(positions):
            home = (tables.home_position, tables.home_yaw)
            if regime is CostRegime.PER_ROUND:
                entry = float(
                    model.step(home[0], home[1], positions[0], yaws[0])
                )
                exit_cost = float(
                    model.step(positions[-1], yaws[-1], home[0], home[1])
                )
            elif regime is CostRegime.CONTINUOUS:
                is_first = round_solution.index == 0
                is_last = round_solution.index == len(solution.rounds) - 1
                if is_first:
                    entry = float(
                        model.step(home[0], home[1], positions[0], yaws[0])
                    )
                elif previous_tail is not None:
                    connection = float(
                        model.step(
                            previous_tail[0], previous_tail[1], positions[0], yaws[0]
                        )
                    )
                if is_last:
                    exit_cost = float(
                        model.step(positions[-1], yaws[-1], home[0], home[1])
                    )
            else:  # NO_HOME：两端都没有复位位，只有片段之间的衔接项
                if previous_tail is not None:
                    connection = float(
                        model.step(
                            previous_tail[0], previous_tail[1], positions[0], yaws[0]
                        )
                    )
            previous_tail = (positions[-1], float(yaws[-1]))

        motion = instance.motion
        suction = float(len(segment)) * float(motion.t_suction)
        if segment:
            suction += float(motion.t_release)

        for label, stored, recomputed in (
            ("entry", round_solution.entry, entry),
            ("internal", round_solution.internal, internal),
            ("connection", round_solution.connection, connection),
            ("exit", round_solution.exit, exit_cost),
            ("suction", round_solution.suction, suction),
        ):
            deltas[f"round{round_solution.index}.{label}"] = float(recomputed - stored)
            if abs(recomputed - stored) > tolerance:
                messages.append(
                    f"round {round_solution.index}: {label} stored={stored:.6f} "
                    f"recomputed={recomputed:.6f}"
                )
        recomputed_total += entry + internal + connection + exit_cost + suction

    duplicates = sorted(pid for pid in set(picked) if picked.count(pid) > 1)
    if duplicates:
        messages.append(f"parts picked more than once: {duplicates}")
    missing = sorted(set(instance.part_ids) - set(picked))
    if missing:
        messages.append(f"parts never picked: {missing}")

    deltas["total"] = float(recomputed_total - solution.total_cost)
    if abs(recomputed_total - solution.total_cost) > tolerance:
        messages.append(
            f"total stored={solution.total_cost:.6f} recomputed={recomputed_total:.6f}"
        )

    return VerificationReport(
        ok=not messages,
        stored_total=solution.total_cost,
        recomputed_total=recomputed_total,
        deltas=deltas,
        messages=messages,
    )
