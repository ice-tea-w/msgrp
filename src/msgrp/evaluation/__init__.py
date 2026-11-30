"""评估层：精确的方案成本核算、可认证下界与校验。"""

from __future__ import annotations

from .bounds import (
    LOWER_BOUNDS,
    BoundResult,
    LowerBound,
    MstRelaxationBound,
    NoHomeMstBound,
    TrivialBound,
)
from .common import as_partition, partition_from_solution
from .metrics import balance_report, gap_percent, optimality_gap, price_of_decoupling
from .pipeline import EvaluationTrace, Evaluator
from .reference import (
    brute_force_plan,
    brute_force_segment_assignment,
    reference_local_dp,
)
from .verification import VerificationReport, verify_solution

__all__ = [
    "LOWER_BOUNDS",
    "BoundResult",
    "LowerBound",
    "MstRelaxationBound",
    "NoHomeMstBound",
    "TrivialBound",
    "as_partition",
    "partition_from_solution",
    "balance_report",
    "gap_percent",
    "optimality_gap",
    "price_of_decoupling",
    "EvaluationTrace",
    "Evaluator",
    "brute_force_plan",
    "brute_force_segment_assignment",
    "reference_local_dp",
    "VerificationReport",
    "verify_solution",
]
