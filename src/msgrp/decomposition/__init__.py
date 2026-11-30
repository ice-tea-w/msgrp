"""各阶段接口及其已注册的实现。"""

from __future__ import annotations

from .assignment import (
    GROUP_SOLVERS,
    LOCAL_SOLVERS,
    LinearAssignmentResult,
    LocalDPHungarianAssigner,
    PoseTables,
    SegmentAssignment,
    build_pose_tables,
    greedy_group_assign,
    greedy_segment_assignment,
    hungarian_assign,
    solve_segment_assignment,
)
from .clustering import (
    BalancedKMeansClusterer,
    GreedyCapacitatedClusterer,
    SequentialClusterer,
    SingleRoundClusterer,
    mst_length,
)
from .interfaces import (
    ASSIGNERS,
    CLUSTERERS,
    ORDERERS,
    Assigner,
    AssignmentResult,
    Clusterer,
    Orderer,
    PartitionResult,
)
from .ordering import AsGivenOrderer, NearestNeighbourOrderer, TwoOptOrderer

__all__ = [
    "GROUP_SOLVERS",
    "LOCAL_SOLVERS",
    "LinearAssignmentResult",
    "LocalDPHungarianAssigner",
    "PoseTables",
    "SegmentAssignment",
    "build_pose_tables",
    "greedy_group_assign",
    "greedy_segment_assignment",
    "hungarian_assign",
    "solve_segment_assignment",
    "BalancedKMeansClusterer",
    "GreedyCapacitatedClusterer",
    "SequentialClusterer",
    "SingleRoundClusterer",
    "mst_length",
    "ASSIGNERS",
    "CLUSTERERS",
    "ORDERERS",
    "Assigner",
    "AssignmentResult",
    "Clusterer",
    "Orderer",
    "PartitionResult",
    "AsGivenOrderer",
    "NearestNeighbourOrderer",
    "TwoOptOrderer",
]
