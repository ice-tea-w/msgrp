"""实验配置。

:class:`RunConfig` 是对一次实验的完整、可序列化描述：使用哪个实例、哪些
流水线构件、哪些算法、哪个预算以及哪些随机种子。结果中总是内嵌产生该结果的
配置，因此一个数值永远不会与它的配方脱钩。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

__all__ = ["RunConfig"]

_CONFIG_FIELDS = (
    "name",
    "instance",
    "instance_path",
    "home",
    "cost_model",
    "regime",
    "clusterer",
    "orderer",
    "assigner",
    "variants",
    "algorithms",
    "algorithm_params",
    "seeds",
    "max_evaluations",
    "time_limit_s",
    "bound",
    "compute_bound",
    "reevaluate_exact",
    "verify",
    "output_dir",
    "tag",
    "meta",
)


@dataclass
class RunConfig:
    """可序列化的实验描述。

    属性
    ----------
    instance:
        被 :class:`~msgrp.data.generators.InstanceConfig` 接受的映射（生成的实例）。
    instance_path:
        已存储实例（原生格式或旧格式）的路径。优先于 ``instance``。
    home:
        可选的复位位（home 位）覆盖，例如 ``[-350, 0, 200]``，用于复现遗留的
        生产运行。
    cost_model, regime, clusterer, orderer, assigner:
        构件规格：一个名称，或 ``{"name": ..., "params": {...}}``。
    algorithms:
        待比较的搜索算法，规格写法相同。
    variants:
        可选的流水线变体列表。每一项必须携带 ``name``，并可以覆盖
        ``cost_model``、``regime``、``clusterer``、``orderer`` 与
        ``assigner``。每个 (variant, algorithm, seed) 组合都会运行；吸盘分配的
        精确对贪心研究（V0..V3）正是据此复现的，无需重复配置。
    algorithm_params:
        可选的逐算法参数覆盖，
        ``{"nearest_neighbour": {"two_opt": false}}``。
    seeds:
        随机种子；每个 (algorithm, seed) 组合执行一次独立运行。
    max_evaluations / time_limit_s:
        预算。为得到干净的对比只应设置其中之一：等评估次数对精确内层求解器
        有利，等 CPU 时间则不然。
    compute_bound, bound:
        计算认证下界（默认为 MST 松弛）与最优性间隙（gap）。该下界以最优解的
        划分为条件，这一点在结果中被显式说明。
    reevaluate_exact:
        用**精确**分配器（划分与排序语义相同）对每条返回的序列重新打分，并在
        变体自身的目标值旁报告 ``exact_cost``。跨分配变体做公平比较时必须如此：
        贪心内层求解器报告的是其自身序列真实成本的*上界*，因此跨变体比较所
        报告的目标值实际上是在比较不同的函数。启用该项后，认证下界会被附加到
        精确成本上。
    verify:
        在写出每个解之前对其进行独立校验。
    """

    name: str = "experiment"
    instance: Dict[str, Any] = field(default_factory=dict)
    instance_path: Optional[str] = None
    home: Optional[Sequence[float]] = None
    cost_model: Any = "euclidean"
    regime: str = "per_round"
    clusterer: Any = None
    orderer: Any = None
    assigner: Any = None
    variants: List[Dict[str, Any]] = field(default_factory=list)
    algorithms: List[Any] = field(default_factory=lambda: ["nearest_neighbour"])
    algorithm_params: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    seeds: List[int] = field(default_factory=lambda: [0, 1, 2])
    max_evaluations: Optional[int] = 2000
    time_limit_s: Optional[float] = None
    bound: Any = "mst_relaxation"
    compute_bound: bool = True
    reevaluate_exact: bool = True
    verify: bool = True
    output_dir: str = "results"
    tag: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------ （反）序列化
    def to_dict(self) -> Dict[str, Any]:
        """可直接序列化为 JSON 的表示。"""
        data: Dict[str, Any] = {}
        for key in _CONFIG_FIELDS:
            value = getattr(self, key)
            if key == "home" and value is not None:
                value = list(value)
            data[key] = value
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RunConfig":
        """从映射构建，并拒绝未知键（防止拼写错误）。"""
        payload = dict(data)
        unknown = sorted(set(payload) - set(_CONFIG_FIELDS))
        if unknown:
            raise ValueError(
                f"unknown RunConfig key(s): {', '.join(unknown)}; "
                f"allowed: {', '.join(_CONFIG_FIELDS)}"
            )
        if payload.get("home") is not None:
            payload["home"] = [float(v) for v in payload["home"]]
        if payload.get("max_evaluations") is not None:
            payload["max_evaluations"] = int(payload["max_evaluations"])
        if payload.get("time_limit_s") is not None:
            payload["time_limit_s"] = float(payload["time_limit_s"])
        payload["seeds"] = [int(s) for s in payload.get("seeds", [0])]
        algorithms = payload.get("algorithms", ["nearest_neighbour"])
        if isinstance(algorithms, str):
            algorithms = [algorithms]
        payload["algorithms"] = list(algorithms)
        payload["variants"] = [dict(v) for v in payload.get("variants", [])]
        return cls(**payload)

    @property
    def output_path(self) -> Path:
        """实验写出结果的目录。"""
        return Path(self.output_dir)
