"""诊断：当前"接缝调优零件"的选择依据到底准不准。

不改任何框架代码，只读一条真实方案并回答问题：
1) 名义组映射（建表时假设的 block<->group）与实现组映射（Hungarian 实际选的）是否一致；
2) 每个接缝上，实际落位的端点零件在"固定当前吸盘"下是否是最优的零件对；
3) 按代理 A[p,B] 排出来的名次，与按真实代价排出来的名次差多少。
"""
import numpy as np

from msgrp.data import load_instance
from msgrp.evaluation import Evaluator
from msgrp.core.cost_models import EuclideanCost
from msgrp.decomposition.boundary import build_block_structure, select_endpoints
from msgrp.decomposition.clustering import ClusterBlockClusterer
from msgrp.search import SEARCHERS, Budget

inst = load_instance('data/one_pass_60.json')
ev = Evaluator(inst, EuclideanCost(), regime='no_home', clusterer=ClusterBlockClusterer(seed=0))
res = SEARCHERS.build('boundary_stitched', u=4).solve(ev, Budget(max_evaluations=120, seed=0))
sol = res.solution
cl = ev.clusterer
blocks = tuple(tuple(s) for s in cl.partition(inst).segments)
S = build_block_structure(inst, ev.cost_model, blocks, tables=ev.tables)
print('== 名义组映射 vs 实现组映射 ==')
print('  名义 (block -> group):', S.nominal_groups)
realized = {}
for r in sol.rounds:
    # 该轮次承载的块下标 = 该轮次零件所属的簇
    b = S.labels[r.part_ids[0]]
    realized[b] = r.group_id
print('  实现 (block -> group):', tuple(realized[b] for b in range(len(blocks))))
mismatch = [b for b in range(len(blocks)) if realized[b] != S.nominal_groups[b]]
print('  不一致的块:', mismatch, f'({len(mismatch)}/{len(blocks)})')

T = ev.tables.positions
cup_of = {}
for r in sol.rounds:
    for pid, cid in zip(r.part_ids, r.cup_ids):
        cup_of[int(pid)] = int(cid)

def realized_step(p, q):
    """固定当前方案给每个零件分配的吸盘，p->q 的真实 TCP 单步代价。"""
    return float(np.linalg.norm(T[inst.part_index(p), cup_of[p]] - T[inst.part_index(q), cup_of[q]]))

print()
print('== 每个接缝：实际落位 vs 固定吸盘下的最优零件对 ==')
print('%-8s %10s %10s %8s %10s %10s' % ('接缝', '实际', '可实现最优', '倍率', '代理名次', '真实名次'))
total_real, total_best = 0.0, 0.0
for i in range(len(sol.rounds) - 1):
    a, b = sol.rounds[i], sol.rounds[i + 1]
    p = int(a.part_ids[-1]); q = int(b.part_ids[0])
    real = float(b.connection)
    best = min(realized_step(x, y) for x in a.part_ids for y in b.part_ids)
    total_real += real; total_best += best
    # 名次：按代理 vs 按固定吸盘真实代价，在 A x B 里排第几
    pa = list(a.part_ids); pb = list(b.part_ids)
    proxy = sorted((S.steps_between(x, y), x, y) for x in pa for y in pb)
    true = sorted((realized_step(x, y), x, y) for x in pa for y in pb)
    pr = next(k for k, (_, x, y) in enumerate(proxy) if x == p and y == q) + 1
    tr = next(k for k, (_, x, y) in enumerate(true) if x == p and y == q) + 1
    print('%-8s %10.1f %10.1f %8.1fx %10d %10d' % (f'{i}->{i+1}', real, best, real / max(best, 1e-9), pr, tr))
print('合计: 实际 %.1f, 固定吸盘下可实现 %.1f, 差距 %.1f%%'
      % (total_real, total_best, 100 * (total_real - total_best) / max(total_best, 1e-9)))

print()
print('== 端点零件在自己簇里的"内嵌度"（到本簇其它零件的最近距离，越小越靠内） ==')
inside = []
for r in sol.rounds:
    parts = list(r.part_ids)
    for label, pid in (('head', parts[0]), ('tail', parts[-1])):
        d = min(realized_step(pid, other) for other in parts if other != pid)
        mean_d = np.mean([realized_step(pid, other) for other in parts if other != pid])
        inside.append((label, int(pid), d, mean_d))
for label, pid, d, mean_d in inside:
    print('  %-4s part=%2d  最近同簇 %.1f  平均同簇 %.1f  (比值 %.2f)'
          % (label, pid, d, mean_d, d / max(mean_d, 1e-9)))
