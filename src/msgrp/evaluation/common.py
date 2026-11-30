"""评估层内部共用的小工具函数。"""

from __future__ import annotations

from typing import Any, Optional, Sequence

from ..decomposition.interfaces import PartitionResult
from ..core.solution import Solution

__all__ = ["as_partition", "partition_from_solution"]


def as_partition(partition: Any) -> PartitionResult:
    """把类划分对象统一转换为 :class:`PartitionResult`。

    可接受 :class:`PartitionResult` 本身、零件序列构成的序列，或一个含
    ``segments`` 键的映射（便于从 JSON 读取结果时使用）。
    """
    if isinstance(partition, PartitionResult):
        return partition
    if isinstance(partition, dict) and "segments" in partition:
        return PartitionResult(
            segments=tuple(tuple(segment) for segment in partition["segments"]),
            group_ids=tuple(partition["group_ids"]) if partition.get("group_ids") else None,
        )
    if isinstance(partition, Sequence) and not isinstance(partition, (str, bytes)):
        return PartitionResult(segments=tuple(tuple(segment) for segment in partition))
    raise TypeError(
        "partition must be a PartitionResult or a sequence of part sequences, "
        f"got {type(partition).__name__}"
    )


def partition_from_solution(solution: Solution) -> PartitionResult:
    """把一条方案的轮次还原成**带吸盘组映射**的划分。

    这是给"报告方案 → 认证下界"这条链路用的：界对轮次→吸盘组映射条件化时会*更紧*
    （该轮可用的吸盘子集更小），而聚类器输出的 :class:`PartitionResult` 本身并不带
    这个映射（映射是阶段 3 的产物）。若把聚类器的输出直接喂给下界，界会退化成
    "对全部吸盘取最小"，gap 被系统性放大——这正是本函数存在的理由。

    当某轮没有组映射（``group_id < 0``，例如不可行方案）时，整体退化为不带映射，
    以保证界仍然有效。
    """
    segments = tuple(round_solution.part_ids for round_solution in solution.rounds)
    group_ids = tuple(round_solution.group_id for round_solution in solution.rounds)
    if not group_ids or any(group_id < 0 for group_id in group_ids):
        return PartitionResult(segments=segments)
    return PartitionResult(segments=segments, group_ids=group_ids)
