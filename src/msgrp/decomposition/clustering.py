"""阶段 1 —— 聚类 / 轮次划分。

一个*轮次*是机械臂的一次行程：用一个吸盘组的吸盘抓取一组零件，并在
``PER_ROUND`` 口径下返回 home 位。因此聚类要回答的是：*哪些零件被一起抓取，
一共分成多少个轮次？*

可用策略
--------------------
``sequential``
    旧有行为：把访问顺序切成固定规模的轮次。开销低，但目标函数忽略了切分的
    几何形状。
``single_round``
    全部零件放进一个轮次（``n_parts <= capacity``）。
``balanced_kmeans``
    对零件位置做带容量约束的 k-means，并附加修复步骤。空间上填充良好，
    但与路径无关。
``greedy_capacitated``
    带容量约束的聚类，**最小化可插拔的轮次级目标函数**。内置目标包含一个
    感知路径的代理（``round_proxy`` = 聚类的 MST + 往返 home 位），它正是
    ``docs/extension_points.md``（条目 *C1*、*C2*、*C5*）中感知路径 / 感知
    下界聚类的改动点。

每个策略都返回一个 :class:`~msgrp.decomposition.interfaces.PartitionResult`，
其片段为*有序*元组；阶段 2（排序）可以再细化顺序，因此空间聚类器可以输出
任意方便的顺序。
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.instance import Instance
from .interfaces import CLUSTERERS, Clusterer, PartitionResult

__all__ = [
    "SequentialClusterer",
    "SingleRoundClusterer",
    "BalancedKMeansClusterer",
    "PlainKMeansClusterer",
    "GreedyCapacitatedClusterer",
    "ClusterBlockClusterer",
    "mst_length",
]


# --------------------------------------------------------------------------- #
# 共享辅助函数
# --------------------------------------------------------------------------- #
def mst_length(points: np.ndarray) -> float:
    """二维点集上最小生成树的长度（Prim 稠密实现）。"""
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    if n <= 1:
        return 0.0
    dist = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    in_tree = np.zeros(n, dtype=bool)
    best = np.full(n, np.inf)
    in_tree[0] = True
    best[:] = dist[0]
    total = 0.0
    for _ in range(n - 1):
        candidates = np.where(in_tree, np.inf, best)
        node = int(np.argmin(candidates))
        if not np.isfinite(candidates[node]):
            break
        total += float(candidates[node])
        in_tree[node] = True
        best = np.minimum(best, dist[node])
    return total


def _kmeans_plus_plus(
    points: np.ndarray, k: int, rng: np.random.Generator
) -> np.ndarray:
    """二维点集上的 k-means++ 初始化。"""
    n = len(points)
    centers = np.empty((k, 2))
    centers[0] = points[int(rng.integers(n))]
    closest = np.sum((points - centers[0]) ** 2, axis=1)
    for index in range(1, k):
        total = float(closest.sum())
        if total <= 0.0:
            centers[index] = points[int(rng.integers(n))]
        else:
            centers[index] = points[int(rng.choice(n, p=closest / total))]
        closest = np.minimum(closest, np.sum((points - centers[index]) ** 2, axis=1))
    return centers


def _assign_to_centers(points: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """最近中心标签，距离相等时取较小的簇下标。"""
    dist = np.linalg.norm(points[:, None, :] - centers[None, :, :], axis=-1)
    return np.argmin(dist, axis=1)


# --------------------------------------------------------------------------- #
# 顺序切分（旧有行为）
# --------------------------------------------------------------------------- #
@CLUSTERERS("sequential")
class SequentialClusterer(Clusterer):
    """把访问顺序切成每轮 ``capacity`` 个零件（旧有行为）。

    这是旧流水线的基线：划分由搜索顺序隐含决定，因此聚类本身不贡献目标函数。
    """

    name = "sequential"

    def __init__(self, capacity: Optional[int] = None) -> None:
        self.capacity = capacity

    def partition(
        self, instance: Instance, ordered_part_ids: Optional[Sequence[int]] = None
    ) -> PartitionResult:
        order = (
            tuple(int(p) for p in ordered_part_ids)
            if ordered_part_ids is not None
            else instance.part_ids
        )
        capacity = int(self.capacity or instance.capacity)
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        segments = tuple(
            order[start : start + capacity] for start in range(0, len(order), capacity)
        )
        return PartitionResult(
            segments=segments,
            meta={"rule": "sequential", "capacity": capacity},
        )

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "capacity": self.capacity}


@CLUSTERERS("single_round")
class SingleRoundClusterer(Clusterer):
    """把所有零件放进一个轮次；要求 ``n_parts <= capacity``。"""

    name = "single_round"

    def partition(
        self, instance: Instance, ordered_part_ids: Optional[Sequence[int]] = None
    ) -> PartitionResult:
        order = (
            tuple(int(p) for p in ordered_part_ids)
            if ordered_part_ids is not None
            else instance.part_ids
        )
        if len(order) > instance.capacity:
            raise ValueError(
                f"single_round needs n_parts <= capacity, got {len(order)} > "
                f"{instance.capacity}"
            )
        return PartitionResult(segments=(order,), meta={"rule": "single_round"})


# --------------------------------------------------------------------------- #
# 均衡 k-means
# --------------------------------------------------------------------------- #
@CLUSTERERS("balanced_kmeans")
class BalancedKMeansClusterer(Clusterer):
    """对零件位置做带容量约束的 k-means。

    普通 k-means 会产生不均衡的簇，而容量约束不允许这样。每次 Lloyd 迭代之后
    都要修复划分：只要仍有簇超出容量，就把能以最低距离代价移入空闲簇的点移走。
    这就是用作聚类基线的 *KMCMSS 风格* ``balanced_kmeans`` 例程。

    参数
    ----------
    n_clusters:
        轮次数量；默认为 ``instance.min_rounds``。
    capacity:
        每轮最多零件数；默认为 ``instance.capacity``。
    seed, n_init, max_iter, tol:
        标准的 k-means 控制参数。
    """

    name = "balanced_kmeans"
    uses_permutation = False

    def __init__(
        self,
        n_clusters: Optional[int] = None,
        capacity: Optional[int] = None,
        seed: int = 0,
        n_init: int = 5,
        max_iter: int = 100,
        tol: float = 1e-9,
    ) -> None:
        self.n_clusters = n_clusters
        self.capacity = capacity
        self.seed = int(seed)
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

    # ------------------------------------------------------------------ 核心
    def _repair_capacity(
        self, points: np.ndarray, labels: np.ndarray, k: int, capacity: int
    ) -> np.ndarray:
        """修复容量可行性：先填满空簇，再把超载簇的多余成员搬到有空位的簇。

        空簇必须先处理：空簇的计数为 0，若不区分就会被当成"有空位"的搬运目标，
        而对空簇求质心会得到 ``nan``（numpy 的 "Mean of empty slice" 警告），
        进而污染距离计算。因此这里先把最远点填进空簇，再处理超载。
        """
        labels = labels.copy()
        if k * capacity < len(points):
            raise ValueError(
                f"capacity infeasible: {k} clusters x {capacity} = {k * capacity} "
                f"< {len(points)} parts"
            )
        for _ in range(10 * len(points)):
            counts = np.bincount(labels, minlength=k)

            # 1) 空簇：从当前最大的簇里搬入"离该簇质心最远"的点
            empty = np.nonzero(counts == 0)[0]
            if empty.size:
                source = int(np.argmax(counts))
                if counts[source] <= 1:
                    break  # 已无点可搬，交由外层判定失败
                members = np.nonzero(labels == source)[0]
                center = points[members].mean(axis=0)
                farthest = members[
                    int(np.argmax(np.linalg.norm(points[members] - center, axis=1)))
                ]
                labels[farthest] = int(empty[0])
                continue

            # 2) 超载簇：搬到"到自身质心的距离相对更近"的空位簇
            overloaded = np.nonzero(counts > capacity)[0]
            if overloaded.size == 0:
                return labels
            source = int(overloaded[np.argmax(counts[overloaded])])
            slack = np.nonzero((counts > 0) & (counts < capacity))[0]
            slack = slack[slack != source]
            if slack.size == 0:
                raise ValueError("capacity repair failed: no cluster with slack")
            members = np.nonzero(labels == source)[0]
            own_center = points[members].mean(axis=0)
            # 把成员移入空闲簇的代价 = 到该簇质心的距离减去到自身质心的距离
            # （越小越好）
            slack_centroids = np.vstack(
                [points[labels == target].mean(axis=0) for target in slack]
            )
            to_slack = np.linalg.norm(
                points[members][:, None, :] - slack_centroids[None, :, :], axis=-1
            )
            own_distance = np.linalg.norm(points[members] - own_center, axis=1)
            gain = to_slack - own_distance[:, None]
            best_member, best_slack = np.unravel_index(int(np.argmin(gain)), gain.shape)
            labels[members[best_member]] = slack[best_slack]

        counts = np.bincount(labels, minlength=k)
        if counts.max() > capacity or (counts == 0).all():
            raise RuntimeError("capacity repair did not converge")
        return labels

    def _single_run(
        self, points: np.ndarray, k: int, capacity: int, rng: np.random.Generator
    ) -> Tuple[float, np.ndarray]:
        centers = _kmeans_plus_plus(points, k, rng)
        labels = _assign_to_centers(points, centers)
        for _ in range(self.max_iter):
            labels = self._repair_capacity(points, labels, k, capacity)
            new_centers = centers.copy()
            for cluster in range(k):
                members = points[labels == cluster]
                if len(members):
                    new_centers[cluster] = members.mean(axis=0)
            shift = float(np.max(np.linalg.norm(new_centers - centers, axis=1)))
            centers = new_centers
            new_labels = _assign_to_centers(points, centers)
            if np.array_equal(new_labels, labels) or shift <= self.tol:
                labels = self._repair_capacity(points, new_labels, k, capacity)
                break
            labels = new_labels
        labels = self._repair_capacity(points, labels, k, capacity)
        inertia = float(
            sum(
                np.sum((points[labels == cluster] - centers[cluster]) ** 2)
                for cluster in range(k)
                if np.any(labels == cluster)
            )
        )
        return inertia, labels

    def partition(
        self, instance: Instance, ordered_part_ids: Optional[Sequence[int]] = None
    ) -> PartitionResult:
        points = instance.part_xy
        n_parts = len(points)
        k = int(self.n_clusters or instance.min_rounds)
        capacity = int(self.capacity or instance.capacity)
        if k < 1:
            raise ValueError("n_clusters must be >= 1")

        best_inertia = np.inf
        best_labels: Optional[np.ndarray] = None
        for run in range(max(1, self.n_init)):
            rng = np.random.default_rng(self.seed + run)
            inertia, labels = self._single_run(points, k, capacity, rng)
            if inertia < best_inertia:
                best_inertia, best_labels = inertia, labels
        assert best_labels is not None

        ids = np.asarray([instance.part_index(pid) for pid in instance.part_ids])
        segments: List[Tuple[int, ...]] = []
        for cluster in range(k):
            members = np.sort(ids[best_labels == cluster])
            if members.size:
                segments.append(tuple(int(instance.parts[i].id) for i in members))
        return PartitionResult(
            segments=tuple(segments),
            meta={
                "rule": "balanced_kmeans",
                "n_clusters": k,
                "capacity": capacity,
                "inertia": best_inertia,
            },
        )

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "n_clusters": self.n_clusters,
            "capacity": self.capacity,
            "seed": self.seed,
            "n_init": self.n_init,
        }


# --------------------------------------------------------------------------- #
# 朴素 k-means（无容量修复，作为 balanced_kmeans 的对照基线）
# --------------------------------------------------------------------------- #
@CLUSTERERS("plain_kmeans")
class PlainKMeansClusterer(Clusterer):
    """朴素 k-means 分组基线：只做 Lloyd 迭代，不做任何容量修复。

    来源：旧流水线 ``module2_kmeans.py`` 的 ``_run_kmeans`` 与
    ``create_kmeans_groups``（模块常量 ``KMEANS_MAX_ITER = 100``、
    ``KMEANS_RANDOM_STATE = 42``）。这是 :class:`BalancedKMeansClusterer` 的
    对照基线：两者都是"质心迭代 + 按几何形状切分"，区别在于本基线**没有**容量
    修复步骤（不会为了消解超载簇而搬运零件），容量可行性只由
    ``k = ceil(n_parts / capacity)`` 推出的 ``k * capacity >= n_parts`` 保证。

    流程与旧实现逐条对应：

    1. 取 ``k = ceil(n_parts / capacity)`` 个中心，用 ``np.random.Generator``
       **均匀随机抽取 k 个零件**作为初始质心（旧实现用
       ``random.Random(random_state).sample``）。这里刻意不使用
       :func:`_kmeans_plus_plus` 初始化，以保持与旧结果的对照性；
    2. 交替执行"最近中心分配 / 质心重算"，最多 ``max_iter`` 轮；某一轮标签没有
       任何变化时立即停止（旧实现的 ``changed`` 标志），该轮也不再更新质心；
       空簇保持其质心不变；
    3. 每个簇内按"到自身质心的距离"升序排序（旧实现
       ``clusters[c].sort(key=距质心距离)``）；
    4. 轮询（round-robin）地依次从各簇取一个零件装进当前轮次，装满 ``capacity``
       个就开下一轮（旧实现 ``while True`` + 各簇迭代器）。这一步正是旧实现保证
       容量可行的方式，也是"朴素 k-means 分组"的既有语义。

    返回前仍会做一次可行性检查（与 :class:`GreedyCapacitatedClusterer` 的口径
    相同）：若某个轮次超出 ``capacity``，直接抛出带 ``capacity infeasible``
    字样的 :class:`ValueError`，而不是交出一个不可行划分。

    参数
    ----------
    n_clusters:
        轮次数量；默认为 ``instance.min_rounds``，即
        ``ceil(n_parts / capacity)``，与旧实现的 ``k`` 一致。
    capacity:
        每轮最多零件数；默认为 ``instance.capacity``（旧实现的 ``CUP_NUM``）。
    seed:
        质心初始化的随机种子；默认 ``42``，即旧实现的 ``KMEANS_RANDOM_STATE``
        （按本框架其他聚类器的命名习惯改名为 ``seed``）。
    max_iter:
        最大 Lloyd 迭代次数；默认 ``100``，即旧实现的 ``KMEANS_MAX_ITER``。

    说明
    --------
    轮次内的零件顺序沿用旧实现（簇内按距质心距离升序，跨簇再轮询），而不像
    :class:`BalancedKMeansClusterer` 那样按零件 id 排序；阶段 2（排序）可以再
    细化该顺序。
    """

    name = "plain_kmeans"
    uses_permutation = False

    def __init__(
        self,
        n_clusters: Optional[int] = None,
        capacity: Optional[int] = None,
        seed: int = 42,
        max_iter: int = 100,
    ) -> None:
        self.n_clusters = n_clusters
        self.capacity = capacity
        self.seed = int(seed)
        self.max_iter = int(max_iter)

    # ------------------------------------------------------------------ 核心
    def _single_run(
        self, points: np.ndarray, k: int, rng: np.random.Generator
    ) -> Tuple[float, np.ndarray]:
        """朴素 Lloyd 迭代：返回 ``(inertia, labels)``，不做容量修复。"""
        n = len(points)
        if k >= n:
            # 旧实现：k >= n 时每个零件自成一簇
            return 0.0, np.arange(n, dtype=int)

        centers = np.asarray(points[rng.choice(n, size=k, replace=False)], dtype=float)
        labels = np.zeros(n, dtype=int)
        for _ in range(self.max_iter):
            assigned = _assign_to_centers(points, centers)
            if np.array_equal(assigned, labels):
                break  # 旧实现的 changed 标志：标签无变化则不再重算质心
            labels = assigned
            for cluster in range(k):
                members = points[labels == cluster]
                if len(members):
                    centers[cluster] = members.mean(axis=0)

        inertia = float(
            sum(
                float(np.sum((points[labels == cluster] - centers[cluster]) ** 2))
                for cluster in range(k)
                if np.any(labels == cluster)
            )
        )
        return inertia, labels

    def partition(
        self, instance: Instance, ordered_part_ids: Optional[Sequence[int]] = None
    ) -> PartitionResult:
        points = instance.part_xy
        n_parts = len(points)
        capacity = int(self.capacity or instance.capacity)
        k = int(self.n_clusters or instance.min_rounds)
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        if k < 1:
            raise ValueError("n_clusters must be >= 1")
        if k * capacity < n_parts:
            raise ValueError(f"capacity infeasible: {k} x {capacity} < {n_parts}")

        meta: Dict[str, Any] = {
            "rule": "plain_kmeans",
            "n_clusters": k,
            "capacity": capacity,
        }

        if n_parts == 0:
            return PartitionResult(segments=(), meta={**meta, "inertia": 0.0})
        if k >= n_parts:
            # 旧实现：k >= n 时每个零件自成一个轮次（跳过分簇与轮询装配）
            segments = tuple((int(part.id),) for part in instance.parts)
            return PartitionResult(segments=segments, meta={**meta, "inertia": 0.0})

        rng = np.random.default_rng(self.seed)
        inertia, labels = self._single_run(points, k, rng)

        # 每个簇内按"到自身质心的距离"升序（旧实现的簇内排序）
        clusters: List[List[int]] = []
        for cluster in range(k):
            members = np.nonzero(labels == cluster)[0]
            if members.size == 0:
                clusters.append([])
                continue
            center = points[members].mean(axis=0)
            distance = np.linalg.norm(points[members] - center, axis=1)
            order = members[np.argsort(distance, kind="stable")]
            clusters.append([int(index) for index in order])

        # 轮询装配轮次：每轮最多 capacity 个零件（旧实现的 while 循环）
        groups: List[List[int]] = []
        current: List[int] = []
        iterators = [iter(members) for members in clusters]
        while True:
            added = False
            for iterator in iterators:
                try:
                    part = next(iterator)
                except StopIteration:
                    continue
                current.append(part)
                added = True
                if len(current) >= capacity:
                    groups.append(current)
                    current = []
            if not added:
                break
        if current:
            groups.append(current)

        # 返回前的可行性检查：与 GreedyCapacitatedClusterer 同一口径，宁可明确报错
        oversized = sorted(len(group) for group in groups if len(group) > capacity)
        if oversized:
            raise ValueError(
                f"capacity infeasible: plain_kmeans produced rounds of size "
                f"{oversized} > capacity {capacity}; use a clusterer with capacity "
                "repair (e.g. balanced_kmeans) instead"
            )
        covered = sorted(part for group in groups for part in group)
        if covered != list(range(n_parts)):
            raise RuntimeError(
                "plain_kmeans lost or duplicated parts during round assignment"
            )

        segments = tuple(
            tuple(int(instance.parts[index].id) for index in group) for group in groups
        )
        return PartitionResult(
            segments=segments,
            meta={**meta, "inertia": inertia, "max_iter": self.max_iter},
        )

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "n_clusters": self.n_clusters,
            "capacity": self.capacity,
            "seed": self.seed,
            "max_iter": self.max_iter,
        }


# --------------------------------------------------------------------------- #
# 目标函数驱动的带容量聚类
# --------------------------------------------------------------------------- #
@CLUSTERERS("greedy_capacitated")
class GreedyCapacitatedClusterer(Clusterer):
    """最小化轮次级目标函数的带容量聚类。

    这是本框架的聚类改动点：候选轮次的目标函数是一个可插拔函数，因此
    *感知路径的*代理（或可认证的下界）可以替换单纯的紧凑度，而不必改动分配
    或搜索 —— 见 ``docs/extension_points.md``（条目 C1/C2）。

    内置目标函数
    -------------------
    ``radius``          到簇质心的最大距离（紧凑度）
    ``mst``             簇内零件位置上的 MST 长度，即轮次内行驶成本的下界
    ``home_roundtrip``  ``2 * d(home, centroid)``：一个轮次无法避免的
                        进入/退出成本
    ``round_proxy``     ``mst + home_roundtrip``：真实 ``PER_ROUND`` 轮次
                        成本的代理（默认）

    也接受可调用对象作为目标函数；它接收 ``(points (n, 2), instance)``
    并返回一个浮点数。

    分配步骤采用*最受约束优先*的贪心：离所有中心都远的零件先放置，每个零件放
    到使目标函数增量最小的可行簇中。随后重新计算中心，该过程重复 ``n_iter``
    次。这是一种带容量约束的 k-medoids 风格启发式，而非精确求解器。
    """

    name = "greedy_capacitated"
    uses_permutation = False

    def __init__(
        self,
        n_clusters: Optional[int] = None,
        capacity: Optional[int] = None,
        objective: str = "round_proxy",
        seed: int = 0,
        n_iter: int = 8,
    ) -> None:
        self.n_clusters = n_clusters
        self.capacity = capacity
        self.objective = objective
        self.seed = int(seed)
        self.n_iter = int(n_iter)

    # ------------------------------------------------------------- 目标函数
    def objective_value(self, points: np.ndarray, instance: Instance) -> float:
        """单个候选轮次的目标函数值（可插拔钩子）。"""
        pts = np.asarray(points, dtype=float).reshape(-1, 2)
        if len(pts) == 0:
            return 0.0
        if callable(self.objective):
            return float(self.objective(pts, instance))

        centroid = pts.mean(axis=0)
        if self.objective == "radius":
            return float(np.max(np.linalg.norm(pts - centroid, axis=1)))
        if self.objective == "mst":
            return mst_length(pts)
        if self.objective == "home_roundtrip":
            return 2.0 * float(np.linalg.norm(centroid - instance.home.position[:2]))
        if self.objective == "round_proxy":
            return mst_length(pts) + 2.0 * float(
                np.linalg.norm(centroid - instance.home.position[:2])
            )
        raise ValueError(
            f"unknown objective '{self.objective}'; use radius / mst / "
            "home_roundtrip / round_proxy or a callable"
        )

    def _objective_delta(
        self,
        cluster_members: Sequence[int],
        candidate: int,
        points: np.ndarray,
        instance: Instance,
    ) -> float:
        before = self.objective_value(points[list(cluster_members)], instance)
        after = self.objective_value(
            points[list(cluster_members) + [candidate]], instance
        )
        return after - before

    def partition(
        self, instance: Instance, ordered_part_ids: Optional[Sequence[int]] = None
    ) -> PartitionResult:
        points = instance.part_xy
        n_parts = len(points)
        k = int(self.n_clusters or instance.min_rounds)
        capacity = int(self.capacity or instance.capacity)
        if k * capacity < n_parts:
            raise ValueError(
                f"capacity infeasible: {k} x {capacity} < {n_parts}"
            )
        rng = np.random.default_rng(self.seed)

        centers = _kmeans_plus_plus(points, k, rng)
        members: List[List[int]] = [[] for _ in range(k)]
        for iteration in range(max(1, self.n_iter)):
            members = [[] for _ in range(k)]
            # 最受约束优先：离最近中心最远的零件先放置
            nearest = np.min(
                np.linalg.norm(points[:, None, :] - centers[None, :, :], axis=-1), axis=1
            )
            for candidate in np.argsort(-nearest):
                feasible = [
                    cluster
                    for cluster in range(k)
                    if len(members[cluster]) < capacity
                ]
                if not feasible:
                    raise ValueError("capacity infeasible during greedy assignment")
                deltas = [
                    (
                        self._objective_delta(
                            members[cluster], int(candidate), points, instance
                        ),
                        cluster,
                    )
                    for cluster in feasible
                ]
                _, best_cluster = min(deltas, key=lambda item: (item[0], item[1]))
                members[best_cluster].append(int(candidate))
            for cluster in range(k):
                if members[cluster]:
                    centers[cluster] = points[members[cluster]].mean(axis=0)

        segments = tuple(
            tuple(int(instance.parts[i].id) for i in sorted(cluster_members))
            for cluster_members in members
            if cluster_members
        )
        objective = float(
            sum(self.objective_value(points[list(m)], instance) for m in members if m)
        )
        return PartitionResult(
            segments=segments,
            meta={
                "rule": "greedy_capacitated",
                "objective": self.objective
                if isinstance(self.objective, str)
                else getattr(self.objective, "__name__", "callable"),
                "objective_value": objective,
                "n_clusters": k,
                "capacity": capacity,
                "n_iter": self.n_iter,
            },
        )

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "n_clusters": self.n_clusters,
            "capacity": self.capacity,
            "objective": self.objective
            if isinstance(self.objective, str)
            else getattr(self.objective, "__name__", "callable"),
            "seed": self.seed,
        }


# --------------------------------------------------------------------------- #
# 固定空间划分 + 可搜索的块顺序
# --------------------------------------------------------------------------- #
@CLUSTERERS("cluster_blocks")
class ClusterBlockClusterer(Clusterer):
    """``K = 吸盘组数`` 的带容量 k-means，并把访问排列切成"连续同标签段"。

    与 :class:`BalancedKMeansClusterer` 的差别只有一点，但它是决定性的：本类
    **使用传入的排列**。规则是

    * 把排列切成"连续且标签相同"的若干段；
    * 段的出现顺序 = 各簇在排列中首次出现的顺序。

    于是划分本身仍然完全由 k-means 决定（搜索不能把零件挪到别的簇），但**块的访问
    顺序**、以及每个块内部的顺序，都由排列控制——这正是"固定空间划分 + 搜索顺序"
    的正确表示方式。:class:`BalancedKMeansClusterer` 忽略排列，用它做搜索会让目标
    函数变成常数（见 :mod:`msgrp.search.base` 的警告）。

    容量取 :attr:`msgrp.core.instance.Instance.single_pass_segment_capacity`
    （``min(最小组大小, ceil(n_parts / n_groups))``），从而保证 ``no_home`` 口径下
    "片段 -> 吸盘组"的双射一定存在，且每个组都会被用到。

    注意
    ----
    ``repair=True``（默认）时，传入的排列被**确定性地投影**为块连续排列：块顺序 =
    各簇在排列中首次出现的顺序，簇内顺序 = 各零件在排列中出现的顺序。这是一个
    *解码器*（幂等、不做任何优化），使"任意排列"都能映射到一个合法解——否则
    ``random_restart`` 之类算法在 ``no_home`` 下会全部落到"片段数 != 组数"的不可行区。

    ``repair=False`` 时严格按"连续同标签段"切分、不做投影：一个把同一簇拆成两段的
    排列会得到多于 ``K`` 个片段，``no_home`` 随即报告不可行（响亮失败）。这一档用于
    测试"续段性被破坏"的行为。
    """

    name = "cluster_blocks"
    uses_permutation = True
    permutation_orders_blocks = True

    def __init__(
        self,
        n_clusters: Optional[int] = None,
        capacity: Optional[int] = None,
        seed: int = 0,
        n_init: int = 5,
        max_iter: int = 100,
        repair: bool = True,
    ) -> None:
        self.n_clusters = n_clusters
        self.capacity = capacity
        self.seed = int(seed)
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.repair = bool(repair)
        self._cache_key: Optional[Tuple[int, int]] = None
        self._cache: Optional[Tuple[Dict[int, int], Tuple[Tuple[int, ...], ...]]] = None

    # ------------------------------------------------------------------ 内部
    def _resolved_capacity(self, instance: Instance) -> int:
        if self.capacity is not None:
            return max(1, int(self.capacity))
        single_pass = instance.single_pass_segment_capacity
        return max(1, int(single_pass or instance.capacity))

    def _clusters(
        self, instance: Instance
    ) -> Tuple[Dict[int, int], Tuple[Tuple[int, ...], ...]]:
        """``(part_id -> 簇下标, 各簇的零件 id)``；按实例缓存。"""
        key = (id(instance), instance.n_parts)
        if self._cache_key == key and self._cache is not None:
            return self._cache
        k = int(self.n_clusters or instance.n_groups)
        k = max(1, min(k, instance.n_parts))
        capacity = self._resolved_capacity(instance)
        base = BalancedKMeansClusterer(
            n_clusters=k,
            capacity=capacity,
            seed=self.seed,
            n_init=self.n_init,
            max_iter=self.max_iter,
        )
        partition = base.partition(instance)
        labels: Dict[int, int] = {}
        for index, segment in enumerate(partition.segments):
            for part_id in segment:
                labels[int(part_id)] = index
        self._cache_key = key
        self._cache = (labels, tuple(partition.segments))
        return self._cache

    def cluster_labels(self, instance: Instance) -> Dict[int, int]:
        """``part_id -> 簇下标``（供搜索构建接缝结构时读取，保证同源）。"""
        return dict(self._clusters(instance)[0])

    def clusters(self, instance: Instance) -> Tuple[Tuple[int, ...], ...]:
        """各簇的零件 id（规范顺序，与排列无关）。"""
        return tuple(self._clusters(instance)[1])

    # ------------------------------------------------------------------ 阶段 1
    def partition(
        self, instance: Instance, ordered_part_ids: Optional[Sequence[int]] = None
    ) -> PartitionResult:
        labels, clusters = self._clusters(instance)
        canonical = clusters
        meta: Dict[str, Any] = {
            "rule": "cluster_blocks",
            "n_clusters": len(canonical),
            "capacity": self._resolved_capacity(instance),
            "canonical_sizes": [len(c) for c in canonical],
        }

        if ordered_part_ids is None:
            # 不给出排列时返回规范划分（各簇按簇序号），供"只看划分"的调用方使用。
            return PartitionResult(
                segments=tuple(tuple(int(pid) for pid in cluster) for cluster in canonical),
                meta={**meta, "contiguous": True},
            )

        order = tuple(int(pid) for pid in ordered_part_ids)
        if sorted(order) != sorted(instance.part_ids):
            raise ValueError(
                "cluster_blocks: ordered_part_ids must be a permutation of "
                "instance.part_ids"
            )

        if self.repair:
            # 确定性投影（解码器）：块顺序 = 首次出现顺序，簇内顺序 = 出现顺序。
            block_sequence: List[int] = []
            buckets: Dict[int, List[int]] = {}
            for part_id in order:
                label = labels[int(part_id)]
                if label not in buckets:
                    buckets[label] = []
                    block_sequence.append(label)
                buckets[label].append(int(part_id))
            segments = tuple(tuple(buckets[label]) for label in block_sequence)
            return PartitionResult(
                segments=segments,
                meta={**meta, "contiguous": True, "projected": True},
            )

        segments: List[Tuple[int, ...]] = []
        for part_id in order:
            label = labels[int(part_id)]
            if segments and labels.get(segments[-1][0]) == label:
                segments[-1] = segments[-1] + (int(part_id),)
            else:
                segments.append((int(part_id),))

        return PartitionResult(
            segments=tuple(segments),
            meta={**meta, "contiguous": len(segments) == len(canonical)},
        )

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "n_clusters": self.n_clusters,
            "capacity": self.capacity,
            "seed": self.seed,
            "n_init": self.n_init,
        }
