"""带显式成本明细的解容器。

成本明细刻意与成本口径保持同一套术语（见 :class:`msgrp.core.types.CostRegime`），
这样一份解可以逐条运动被审计，并由
:func:`msgrp.evaluation.verification.verify_solution` 独立重算。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import math

__all__ = ["RoundSolution", "Solution"]


@dataclass
class RoundSolution:
    """一个抓取轮次：有序的零件序列以及服务该轮次的吸盘。

    属性
    ----------
    index:
        轮次在执行顺序中的下标。
    group_id:
        服务该轮次的吸盘组（当轮次尚未被分配时为 ``-1``）。
    part_ids, cup_ids:
        该轮次完整吸取序列的平行元组 ``((v_1, a_1), ..., (v_n, a_n))``。
    entry, internal, connection, exit, suction:
        成本分量。``PER_ROUND`` 使用 ``entry``（home 位 -> 首个零件）、``internal``
        与 ``exit``（末个零件 -> home 位）；``CONTINUOUS`` 则使用 ``connection``
        （上一轮最后一个 TCP 位姿 -> 首个零件）来代替反复的 home 位往返。
        ``suction`` 累计工艺时间（吸取/释放），与口径无关。
    """

    index: int
    group_id: int
    part_ids: Tuple[int, ...]
    cup_ids: Tuple[int, ...]
    entry: float = 0.0
    internal: float = 0.0
    connection: float = 0.0
    exit: float = 0.0
    suction: float = 0.0
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.part_ids = tuple(self.part_ids)
        self.cup_ids = tuple(self.cup_ids)
        if len(self.part_ids) != len(self.cup_ids):
            raise ValueError(
                f"round {self.index}: {len(self.part_ids)} parts but "
                f"{len(self.cup_ids)} cups"
            )

    @property
    def n_parts(self) -> int:
        """该轮次抓取的零件数量。"""
        return len(self.part_ids)

    @property
    def cost(self) -> float:
        """该轮次的总成本。"""
        return self.entry + self.internal + self.connection + self.exit + self.suction

    @property
    def motion_cost(self) -> float:
        """不包含工艺（吸取）贡献的成本。"""
        return self.entry + self.internal + self.connection + self.exit

    @property
    def n_moves(self) -> int:
        """TCP 运动次数：在 ``PER_ROUND`` 语义下为 ``n_parts + 1``。"""
        return self.n_parts + 1 if self.n_parts else 0

    def sequence(self) -> List[Tuple[int, int]]:
        """该轮次的 ``(part_id, cup_id)`` 配对序列。"""
        return list(zip(self.part_ids, self.cup_ids))

    def breakdown(self) -> Dict[str, float]:
        """以字典形式给出的成本分量。"""
        return {
            "entry": self.entry,
            "internal": self.internal,
            "connection": self.connection,
            "exit": self.exit,
            "suction": self.suction,
            "total": self.cost,
        }

    def as_dict(self) -> Dict[str, Any]:
        """可序列化的表示形式。"""
        data = {
            "round": self.index,
            "group_id": self.group_id,
            "part_ids": list(self.part_ids),
            "cup_ids": list(self.cup_ids),
            "sequence": [list(pair) for pair in self.sequence()],
            "n_parts": self.n_parts,
            "cost": self.cost,
            "cost_detail": self.breakdown(),
        }
        if self.meta:
            data["meta"] = dict(self.meta)
        return data


@dataclass
class Solution:
    """一份完整方案：一个或多个轮次，外加来源信息。

    ``total_cost`` 是搜索所最小化的目标函数；``makespan`` 是最长轮次的成本，也就是
    最小化最大值/节拍变体的目标函数（见 ``docs/extension_points.md``）。
    """

    instance_name: str
    cost_model: str
    regime: str
    rounds: List[RoundSolution] = field(default_factory=list)
    feasible: bool = True
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_rounds(self) -> int:
        """轮次的数量。"""
        return len(self.rounds)

    @property
    def n_parts(self) -> int:
        """被抓取零件的总数。"""
        return sum(r.n_parts for r in self.rounds)

    @property
    def n_moves(self) -> int:
        """TCP 运动的总次数。"""
        return sum(r.n_moves for r in self.rounds)

    @property
    def total_cost(self) -> float:
        """目标函数值：各轮次成本之和（不可行时为 ``inf``）。"""
        if not self.feasible:
            return math.inf
        return float(sum(r.cost for r in self.rounds))

    @property
    def makespan(self) -> float:
        """代价最高的那一轮的成本（节拍目标）。"""
        if not self.feasible:
            return math.inf
        return float(max((r.cost for r in self.rounds), default=0.0))

    @property
    def balance_ratio(self) -> float:
        """``makespan * n_rounds / total_cost``；取值为 ``1.0`` 表示完全均衡。"""
        total = self.total_cost
        if total <= 0.0:
            return 1.0
        return self.makespan * self.n_rounds / total

    @property
    def cost_breakdown(self) -> Dict[str, float]:
        """所有轮次汇总后的成本分量。"""
        keys = ("entry", "internal", "connection", "exit", "suction")
        agg = {key: 0.0 for key in keys}
        for round_solution in self.rounds:
            for key in keys:
                agg[key] += getattr(round_solution, key)
        agg["total"] = self.total_cost
        return agg

    def sequence(self) -> List[Tuple[int, int]]:
        """整份方案展平后的 ``(part_id, cup_id)`` 序列。"""
        flat: List[Tuple[int, int]] = []
        for round_solution in self.rounds:
            flat.extend(round_solution.sequence())
        return flat

    def as_dict(self) -> Dict[str, Any]:
        """可序列化的表示形式。"""
        return {
            "instance": self.instance_name,
            "cost_model": self.cost_model,
            "regime": self.regime,
            "feasible": self.feasible,
            "n_rounds": self.n_rounds,
            "n_parts": self.n_parts,
            "total_cost": None if not self.feasible else self.total_cost,
            "makespan": None if not self.feasible else self.makespan,
            "balance_ratio": None if not self.feasible else self.balance_ratio,
            "cost_detail": None if not self.feasible else self.cost_breakdown,
            "rounds": [r.as_dict() for r in self.rounds],
            "meta": dict(self.meta),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Solution":
        """由 :meth:`as_dict` 的输出重建解对象。"""
        rounds = [
            RoundSolution(
                index=int(item["round"]),
                group_id=int(item.get("group_id", -1)),
                part_ids=tuple(item["part_ids"]),
                cup_ids=tuple(item["cup_ids"]),
                entry=float(item.get("cost_detail", {}).get("entry", 0.0)),
                internal=float(item.get("cost_detail", {}).get("internal", 0.0)),
                connection=float(item.get("cost_detail", {}).get("connection", 0.0)),
                exit=float(item.get("cost_detail", {}).get("exit", 0.0)),
                suction=float(item.get("cost_detail", {}).get("suction", 0.0)),
                meta=dict(item.get("meta", {})),
            )
            for item in data.get("rounds", [])
        ]
        return cls(
            instance_name=str(data.get("instance", "")),
            cost_model=str(data.get("cost_model", "")),
            regime=str(data.get("regime", "")),
            rounds=rounds,
            feasible=bool(data.get("feasible", True)),
            meta=dict(data.get("meta", {})),
        )

    def __repr__(self) -> str:  # pragma: no cover - 仅用于展示
        return (
            f"Solution(instance={self.instance_name!r}, rounds={self.n_rounds}, "
            f"parts={self.n_parts}, cost={self.total_cost:.4f}, "
            f"makespan={self.makespan:.4f})"
        )
