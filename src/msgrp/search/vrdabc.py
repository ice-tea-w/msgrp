"""VRDABC（可变表示离散人工蜂群）搜索算法。

来源
----
移植自旧管线 ``module3_hungarian_abc.py``（原件在
``..\\机器人多吸盘抓取\\机器人多吸盘抓取-暑假\\``），对应关系：

* ``_insert_neighbor``           -> :func:`_insert_neighbor`（模块级私有函数）
* ``_double_insert_jump``        -> :func:`_double_insert_jump`
* ``find_best_grouping_vrdabc``  -> :meth:`VRDABCSearch._run`（三蜜蜂阶段 + 双档案）

论文：Wang, Pan, Gao, Miao, Sang (2024). *A variable-representation discrete
artificial bee colony algorithm for a constrained hybrid flow shop.*
Expert Systems with Applications 254, 124349。

ABC 参数与旧管线一致（``psize=10`` / ``selfevo=5`` / ``save_age=30`` /
``jump_time=5``）。**论文 VRDABC 的 selfEvo=20，旧管线为控制单次评估成本取 5**；
本移植沿用旧管线的 5（便于与旧结果对照），如需回到论文取值，传入
``selfevo=20`` 即可。

与旧实现最本质的差异：不再自行切分片段
--------------------------------------
旧实现内部用 ``PARTS_PER_SEGMENT``（=12 或 6）把排列切成若干「片段」：
片段 ↔ 吸盘组、片段内顺序 ↔ 组内零件顺序，之后才交给 module4 的
「局部 DP + 匈牙利」管道求真实成本。

新框架里**不需要**自己做这件事：排列本身就是「划分 + 顺序」的编码，
划分（聚类）与组内吸盘分配都由 ``objective`` 内部的流水线承担。
因此本模块只维护一条完整排列，没有 ``decode_permutation``、没有片段下标换算，
邻域算子在整条排列上直接作用 —— 一次插入即可同时改变「分组」与「组内顺序」，
这正是论文 §4.1「可变表示」的语义。

相对旧实现的其他改动（逐条）
----------------------------
1. **评估接口**：``evaluator(perm) -> (seq, cost)`` → ``objective(perm) -> float``；
   旧实现的 ``local_fn`` / ``assign_fn`` / ``reconstruct_fn`` 注入点整体删除，
   因为评估统一由 :class:`~msgrp.search.base.Objective` 承担。
2. **预算**：删除 ``max_evals`` / ``time_limit`` / ``cpu_time_limit`` 三个参数
   与内部的 ``_time_up()`` 轮询；改由框架 ``Budget`` 在耗尽时抛
   ``BudgetExhausted``，本模块**不捕获**该异常（直接冒泡到
   :meth:`~msgrp.search.base.SearchAlgorithm.solve`）。
3. **随机数**：``random.Random(random_state)`` → ``_run`` 注入的
   ``numpy.random.Generator``，``random_state`` 参数随之删除；因此逐位复现旧
   结果不可能，算法结构与参数保持一致。
4. **序列类型**：``list[int]`` → 不可变 ``tuple[int, ...]``（算子返回新序列）。
5. **删除内部最优记录**：``best_perm`` / ``best_seq`` / ``best_cost`` 三个变量
   与 ``sequences`` 列表删除；最优解由 ``Objective.best_cost`` /
   ``Objective.best_sequence`` 统一记账，避免算法侧维护第二份账本。
6. **删除旧模块级常量**：``ABC_TIME_LIMIT`` / ``ABC_RANDOM_STATE`` /
   ``PARTS_PER_SEGMENT`` / ``HOME_RETURN_MODEL`` 随职责一并删除（时间上限与
   随机种子属 ``Budget``，片段切分与成本口径属 ``objective``）。
7. **``trials`` 状态照旧维护**：旧实现同样只写不读（自进化与跳跃时清零、
   无改进时累加）；保留以忠实对应 ABC 结构，不参与任何决策。
8. **参数 ``psize`` 的两个用途与旧实现完全一致**，未做夹取：既是档案容量，
   又经 ``food_count = max(4, psize)`` 参与种群规模。
9. **新增"整轮无新评估即返回"的收敛保险**（唯一一处主动新增的逻辑，理由见下）。

终止条件
--------
:meth:`VRDABCSearch._run` 是 ``while True``，主要依赖 ``Budget`` 抛异常终止
（与仓库既有基线 :class:`~msgrp.search.local_search.RandomRestartSearch` 一致）；
请给 ``Budget`` 传 ``max_evaluations`` 或 ``time_limit_s``。

但新框架的预算以**唯一**评估计数，而 :class:`~msgrp.search.base.Objective`
会按候选排列缓存成本：当实例小到邻域被穷尽时（例如 ``n_parts=2`` 时只有 2 个
排列），后续所有候选都命中缓存、不再消耗预算，``BudgetExhausted`` 永远不会抛出，
``while True`` 就成了空转死循环（仓库既有基线 ``random_restart`` 在同样情形下也
会空转）。旧实现有 ``ABC_TIME_LIMIT = 60.0`` 兜底，新框架没有等价的兜底，
因此本移植在每轮迭代末尾加一道保险：**若整轮没有任何新增的唯一评估，说明可达的
候选已被穷尽，直接返回**（此时 ``Objective`` 已持有最优解）。对 ``n_parts`` 正常
的实例（一轮上百次插入移动全部命中缓存）这一分支实际不可达，不会改变搜索轨迹。
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from .base import SEARCHERS, Objective, SearchAlgorithm
from .operators import Permutation, insertion_move, tournament

__all__ = ["VRDABCSearch"]


def _insert_neighbor(sequence: Permutation, rng: np.random.Generator) -> Permutation:
    """插入算子：抽取位置 ``x`` 的零件插入位置 ``y``（论文 §4.4）。

    移植自旧 ``module3_hungarian_abc._insert_neighbor``。旧实现在**整条零件排列**上
    抽样，因此一次插入可以跨轮次搬运零件 —— 等价于同时改变分组与组内顺序；
    新框架同样不做片段限制（见模块 docstring）。

    与旧实现一致的两点细节：``x`` / ``y`` 是两次独立的 ``[0, n)`` 均匀抽样
    （允许 ``x == y``，此时返回等值的新序列，即一次"空移动"），
    移动本身用 :func:`~msgrp.search.operators.insertion_move`（语义与旧
    ``list.pop(x)`` + ``list.insert(y, item)`` 完全相同）。
    """
    n = len(sequence)
    if n < 2:
        return tuple(sequence)
    x = int(rng.integers(n))
    y = int(rng.integers(n))
    if x == y:
        return tuple(sequence)
    return insertion_move(sequence, x, y)


def _double_insert_jump(sequence: Permutation, rng: np.random.Generator) -> Permutation:
    """侦察蜂跳跃：连续两次插入操作（论文 §4.5.3）。

    移植自旧 ``module3_hungarian_abc._double_insert_jump``。
    """
    return _insert_neighbor(_insert_neighbor(sequence, rng), rng)


@SEARCHERS(
    "vrdabc",
    doc="VRDABC 离散人工蜂群：插入算子自进化 + 二元锦标赛 + 双插入跳跃 + 双档案（ESWA 2024）",
)
class VRDABCSearch(SearchAlgorithm):
    """论文 VRDABC 风格 ABC：三蜜蜂阶段 + 双档案。

    移植自旧 ``module3_hungarian_abc.find_best_grouping_vrdabc``，四个组件逐一对应：

    * **改进插入算子**（:func:`_insert_neighbor`，论文 §4.4）：整条排列上的一次插入；
    * **雇佣蜂自进化**（论文 §4.5.1）：每个个体做 ``selfevo`` 次插入，贪心接受；
    * **观察蜂二元锦标赛**（论文 §4.5.2）：二元锦标赛选出高质个体再做 ``selfevo`` 次自进化，
      共 ``psize`` 次；
    * **侦察蜂双插入跳跃**（:func:`_double_insert_jump`，论文 §4.5.3）：
      ``存活代数 survival > save_age`` 的个体做 ``jump_time`` 次双插入跳跃并保留其中最优，
      然后**无条件替换**该个体（跳出局部最优）；
    * **双档案**（论文 §4.6）：``feasible-archive`` 按成本升序保存历史最优个体
      （按排列去重、上限 ``psize``），每 5 次迭代把档案首位回注给
      ``survival > save_age // 2`` 的个体以补充多样性。

    参数
    ----------
    psize:
        种群规模（论文 ``PSize=10``）。同时用作档案容量，且 ``food_count = max(4, psize)``
        —— 与旧实现一致，未做夹取。
    selfevo:
        雇佣蜂 / 观察蜂的自进化次数。**论文 VRDABC 的 selfEvo=20，旧管线为控制单次
        评估成本取 5**，本移植沿用旧管线的 5；改回论文值传 ``selfevo=20``。
    save_age:
        个体无改进的存活代数上限（论文 ``saveAge=30``）。
    jump_time:
        侦察蜂跳跃次数（论文 ``jumpTime=5``）。

    片段切分说明
    -------------
    旧实现内部用 ``PARTS_PER_SEGMENT``（=12 或 6）把排列切分成「片段」再评估；
    新框架**不需要**自行切分 —— 排列本身就是「划分 + 顺序」的编码，聚类与吸盘分配
    都在 ``objective`` 内部完成，因此本类只操作一条完整排列。

    评估与预算
    ----------
    所有候选一律经 ``objective(候选排列)`` 打分（禁止绕过它直接调 ``Evaluator``）；
    预算耗尽时 ``objective`` 抛出的 ``BudgetExhausted`` 不被本类捕获。
    另有一道"整轮无新评估即返回"的收敛保险，见模块 docstring「终止条件」。
    """

    name = "vrdabc"

    def __init__(
        self,
        psize: int = 10,
        selfevo: int = 5,
        save_age: int = 30,
        jump_time: int = 5,
    ) -> None:
        self.psize = int(psize)
        self.selfevo = int(selfevo)
        self.save_age = int(save_age)
        self.jump_time = int(jump_time)

    # ------------------------------------------------------------------ 主体
    def _run(
        self, instance, objective: Objective, rng: np.random.Generator
    ) -> None:
        """ABC 主循环：初始化 → {雇佣蜂 → 观察蜂 → 侦察蜂 → 档案回注} 反复，直至预算耗尽。"""
        if instance.n_parts < 2:
            return

        # 旧实现的 base_order（新框架里实例顺序即默认起始顺序）
        base_order = tuple(instance.part_ids)
        food_count = max(4, self.psize)

        # ---- 初始化 (§4.3): 1 个启发式基线(顺序) + 随机个体 ----
        foods: List[Permutation] = [base_order]
        for _ in range(food_count - 1):
            order = list(base_order)
            rng.shuffle(order)
            foods.append(tuple(order))

        costs: List[float] = [0.0] * food_count
        # trials / survival 与旧实现同源；trials 旧实现只写不读，保留以对应 ABC 结构
        trials: List[int] = [0] * food_count
        survival: List[int] = [0] * food_count

        # feasible-archive (§4.6.1): 历史最优个体集合, 去重, 上限 psize
        archive: List[Tuple[float, Permutation]] = []

        def remember(candidate: Permutation, cost: float) -> None:
            """档案登记：按排列去重 → 按成本升序 → 截断到 ``psize``（旧 ``_remember``）。"""
            for _cost, perm in archive:
                if perm == candidate:
                    return
            archive.append((cost, candidate))
            archive.sort(key=lambda item: item[0])
            if len(archive) > self.psize:
                del archive[self.psize :]

        # ---- 初始评估 ----
        for k in range(food_count):
            cost = float(objective(foods[k]))
            costs[k] = cost
            remember(foods[k], cost)

        iterations = 0
        # 旧实现由 _time_up() 轮询终止；新框架由 Budget 抛 BudgetExhausted 终止
        while True:
            iterations += 1
            # 收敛保险：本框架的预算按「唯一评估」计数，Objective 缓存饱和
            # （小实例邻域被穷尽）后不会再抛 BudgetExhausted，旧实现的
            # ABC_TIME_LIMIT 兜底在新框架里没有等价物。若整轮没有产生任何新评估，
            # 说明可达候选已穷尽，直接结束（见模块 docstring「终止条件」）。
            evaluations_before = objective.n_evaluations

            # ---- 雇佣蜂阶段 (§4.5.1): 自进化 selfevo 次, 贪心接受 ----
            for i in range(food_count):
                current = foods[i]
                current_cost = costs[i]
                improved = False
                for _ in range(self.selfevo):
                    candidate = _insert_neighbor(current, rng)
                    cost = float(objective(candidate))
                    if cost < current_cost:
                        current, current_cost = candidate, cost
                        improved = True
                if improved:
                    foods[i] = current
                    costs[i] = current_cost
                    trials[i] = 0
                    survival[i] = 0
                    remember(current, current_cost)
                else:
                    trials[i] += 1
                    survival[i] += 1

            # ---- 观察蜂阶段 (§4.5.2): 二元锦标赛 + 自进化, PSize 次 ----
            for _ in range(self.psize):
                # 旧实现 i1 = randrange(food_count); i2 = randrange(food_count);
                # i = i1 if costs[i1] <= costs[i2] else i2 —— 与 operators.tournament(k=2)
                # 完全等价（含平局取先抽中者）
                i = tournament(foods, costs, rng, k=2)
                current = foods[i]
                current_cost = costs[i]
                improved = False
                for _ in range(self.selfevo):
                    candidate = _insert_neighbor(current, rng)
                    cost = float(objective(candidate))
                    if cost < current_cost:
                        current, current_cost = candidate, cost
                        improved = True
                if improved:
                    foods[i] = current
                    costs[i] = current_cost
                    trials[i] = 0
                    survival[i] = 0
                    remember(current, current_cost)
                else:
                    trials[i] += 1
                    survival[i] += 1

            # ---- 侦察蜂阶段 (§4.5.3): survival age > saveAge → 双插入跳跃 ----
            for i in range(food_count):
                if survival[i] > self.save_age:
                    best_jump = foods[i]
                    best_jump_cost = costs[i]
                    for _ in range(self.jump_time):
                        candidate = _double_insert_jump(foods[i], rng)
                        cost = float(objective(candidate))
                        if cost < best_jump_cost:
                            best_jump = candidate
                            best_jump_cost = cost
                    # 无条件替换 (论文: 即使更差也接受, 跳出局部最优)
                    foods[i] = best_jump
                    costs[i] = best_jump_cost
                    trials[i] = 0
                    survival[i] = 0
                    remember(best_jump, best_jump_cost)

            # ---- 档案回注 (§4.6.2 思想): 用历史最优个体补充多样性 ----
            if iterations % 5 == 0 and archive:
                for k in range(food_count):
                    if survival[k] > self.save_age // 2 and archive:
                        _cost, perm = archive[0]
                        if perm != foods[k]:
                            cost = float(objective(perm))
                            foods[k] = perm
                            costs[k] = cost
                            trials[k] = 0
                            survival[k] = 0

            # ---- 一轮结束：没有任何新评估 ⇒ 邻域已穷尽，收敛退出 ----
            if objective.n_evaluations == evaluations_before:
                return

    # ------------------------------------------------------------------ 描述
    def describe(self) -> Dict[str, Any]:
        """本次运行用到的参数（随结果一同记录）。"""
        return {
            "name": self.name,
            "psize": self.psize,
            "selfevo": self.selfevo,
            "save_age": self.save_age,
            "jump_time": self.jump_time,
        }
