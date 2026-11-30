# 启动接口与命令行

本框架有四类入口 + 一个测试入口，**全部落到同一套记账**（评估计数 / 候选缓存 /
预算 / 尝试次数闸门），所以从哪个入口跑，报告的数值口径都一致。

---

## 0. 环境准备

### 方式 A：免安装（先用这个）

```powershell
cd "C:\Users\ice_tea\Desktop\桌面文件夹\路径规划\msgrp"
$env:PYTHONPATH = "src"          # 让 python 找到 src/msgrp
$env:PYTHONIOENCODING = "utf-8"  # Windows 控制台正确显示中文

python -m msgrp registries       # 冒烟：应打印 11 个注册表的全部策略
```

### 方式 B：安装（长期使用）

```powershell
python -m pip install -r requirements.txt   # numpy + scipy
python -m pip install -e .                  # 安装后可用 `msgrp` 命令
python -m pip install -e ".[viz,yaml]"      # 可选：matplotlib 绘图 / PyYAML 配置
```

两种方式下命令完全等价，只是安装后 `python -m msgrp` 可简写为 `msgrp`。
依赖：Python ≥ 3.9、numpy、scipy（绘图与 YAML 为可选项）。

---

## 1. 入口总览

| 入口 | 形态 | 用途 | 随包分发 | 例 |
|---|---|---|---|---|
| `python -m msgrp <子命令>` | 库 CLI（6 个子命令） | 查注册表、生成/查看实例、出单方案、跑搜索、跑实验 | 是 | `python -m msgrp plan --instance data/legacy_30.json` |
| `msgrp <子命令>` | 控制台脚本 | 同上（需 `pip install -e .`） | 是 | `msgrp registries` |
| `python scripts/*.py` | 仓库脚本（9 个） | 数据集生成、完整实验、聚类/接缝/块序种群专项研究、框架自认证 | 否 | `python scripts/verify_framework.py` |
| `python -c "..."` / notebook | Python API | 嵌入到自己的代码/大循环/CI | 是 | `from msgrp.experiments import run` |
| `python -m unittest discover -s tests` | 测试入口 | 202 个契约用例，改完代码先跑它 | — | 见 §6 |

---

## 2. 库 CLI：`python -m msgrp`

```
usage: msgrp [-h] {registries,gen,describe,plan,search,experiment} ...
```

### 2.1 `registries` —— 列出所有可插拔策略

```powershell
python -m msgrp registries
```

打印 11 个族的中文说明（代价模型、吸盘布局、零件分布、可行性规则、聚类器、排序器、
分配器、局部/组求解器、下界、搜索算法）。**改配置前先跑这个**，名字都在这里。

### 2.2 `gen` —— 生成实例

```powershell
# 用配置文件（推荐，参数可提交、可复现）
python -m msgrp gen --config configs/instance_legacy30.json --out data/legacy_30.json

# 或用纯命令行参数
python -m msgrp gen --name probe --n-groups 2 --cup-cols 2 --cup-rows 3 --n-parts 6 `
    --out data/probe.json
```

参数：`--config` / `--name` / `--seed` / `--cup-layout` / `--n-groups` / `--cup-cols` /
`--cup-rows` / `--part-layout` / `--n-parts` / `--field-len` / `--field-wide` /
`--home X Y Z` / `--out`。输出实例摘要并（若给了 `--out`）写出 JSON。

### 2.3 `describe` —— 查看实例

```powershell
python -m msgrp describe --instance data/legacy_30.json
python -m msgrp describe --config configs/instance_small.json
python -m msgrp describe --instance data/legacy_30.json --home -350 0 200
```

打印零件数 / 吸盘数 / 组规模 / 容量 / 最少轮数 / home / 禁忌配对数 / 场地尺寸，
并给出 `validation: OK`（结构校验结果）。

### 2.4 `plan` —— 构建并对一个方案评分（三步全跑 + 下界 + 校验）

```powershell
python -m msgrp plan --instance data/legacy_30.json
python -m msgrp plan --instance data/legacy_30.json --clusterer balanced_kmeans
python -m msgrp plan --instance data/legacy_30.json --cost-model motion_time --regime per_round
python -m msgrp plan --instance data/legacy_30.json --bound mst_relaxation `
    --out results/plan.json --plot results/plan.png
```

常用参数：`--clusterer` / `--orderer` / `--assigner` / `--cost-model` / `--regime` /
`--bound` / `--no-verify` / `--out` / `--plot`（需 matplotlib）。
另有 `--plot-seams <path>` / `--seam-u2 <n>`：按簇着色、并用**同色深色**标出每侧
`u/2` 个接缝调优零件（左图零件空间 / 右图 TCP 轨迹，接缝单独画粗虚线并标注代价）。
可用下界见 `python -m msgrp registries` 的 "lower bounds" 一节；注意 `no_home`
口径必须配 `--bound no_home_mst`，否则旧界会返回 `valid=False`（这是有意的保护）。

输出示例（真实运行）：

```
instance      : legacy_30 (30 parts, 30 cups)
rounds        : 5
cost          : entry=2724.306, internal=4667.513, connection=0.000, exit=2454.747, total=9846.566
makespan      : 2446.355
bound         : mst_relaxation = 5431.760 (valid=True), gap = 81.28% [conditional on this plan's partition and cup-group map]
verification  : OK
```

### 2.5 `search` —— 在预算下跑搜索算法

```powershell
python -m msgrp search --instance data/legacy_30.json --algorithm aco tong --evals 20 --seeds 0 1
python -m msgrp search --instance data/legacy_30.json --algorithm vrdabc `
    --params '{selfevo=20}' --evals 5000 --seeds 0 1 2 3 4 --out results/search.json
python -m msgrp search --instance data/legacy_30.json --algorithm insertion_local_search `
    --time-limit 60            # 等算力口径（不设 --evals）
```

参数：`--algorithm`（可多个）/ `--params`（逐算法参数覆盖）/ `--evals` /
`--time-limit` / `--seeds`（可多个）/ `--out`。`--out` 会写出运行记录，
并把**全局最好解**另存为 `<out 同名>.solution.json`。

**`--params` 的四种写法**（`_parse_params` 全部支持，实测）：

| 写法 | 例 | 说明 |
|---|---|---|
| 严格 JSON | `--params '{"psize": 10}'` | bash / 脚本里最自然 |
| Python 字面量 | `--params "{'psize': 10}"` | |
| **裸键 JSON** | `--params '{psize: 10}'` | **PowerShell 会吞掉双引号**，实际收到的就是这种形态 |
| `key=value` | `--params '{psize=10, save_age=30}'` | PowerShell 下最省心；值自动按 JSON 解析（`flag=true` → 布尔） |

> PowerShell 提示：`--params` 的值**要用单引号包住**（`'{psize=10}'`），
> 否则 `{...}` 会被当成脚本块而不传参。

输出示例：

```
aco                      seed=0   cost=    7476.451 evals=20     cache=0      t=0.19s
tong                     seed=0   cost=    8462.206 evals=20     cache=3      t=0.19s
```

### 2.6 `experiment` —— 跑配置化实验（变体 × 算法 × 种子）

```powershell
python -m msgrp experiment --config configs/experiment_smoke.json
python -m msgrp experiment --config configs/experiment_heuristics.json --out-dir results/heur
python -m msgrp experiment --config configs/experiment_ablation.json --evals 2000 --quiet
```

参数：`--config`（RunConfig JSON，YAML 需 PyYAML）/ `--out-dir` / `--evals`（覆盖预算）/
`--quiet`。写出 `<out-dir>/<name>.json` 与 `<name>.config.json`，两者都自带来历信息。

---

## 3. 控制台脚本 `msgrp`（安装后）

```powershell
msgrp registries
msgrp plan --instance data/legacy_30.json
msgrp experiment --config configs/experiment_smoke.json
```

与 `python -m msgrp ...` 完全等价，由 `pyproject.toml` 的
`[project.scripts] msgrp = "msgrp.cli:main"` 提供。

---

## 4. 仓库脚本：`scripts/`

> 免安装即可运行（脚本自带 `sys.path` 引导），**必须在仓库根目录执行**。

### 4.1 `generate_datasets.py` —— 生成标准数据集套件

```powershell
python scripts/generate_datasets.py
python scripts/generate_datasets.py --out-dir data --only legacy_30 large_168
```

写出 `data/*.json` 与 `data/index.json`。套件含 5 个实例：`legacy_30`（基准）、
`large_168`（规模压测）、`clustered_30`（聚簇分布）、`sparse_capacity_24`（零件少）、
`forbidden_30`（含 15% 禁忌配对）。

### 4.2 `run_experiment.py` —— 跑一个实验配置（含退出码检查）

```powershell
python scripts/run_experiment.py configs/experiment_smoke.json
python scripts/run_experiment.py configs/experiment_ablation.json --out-dir results/ablation
python scripts/run_experiment.py configs/experiment_heuristics.json --evals 20000 --quiet
```

比 `msgrp experiment` 多一层：**任何一条解未通过独立校验，退出码为 1**（可直接用于 CI）。

### 4.3 `study_clustering.py` —— 聚类 / 轮次划分专项研究

```powershell
python scripts/study_clustering.py
python scripts/study_clustering.py --instance data/large_168.json --order-budget 800
python scripts/study_clustering.py --capacities 30 15 10 6
```

输出两张表：**A. 划分 headroom**（聚类基线 + 划分爬山 + 聚-序交替）与
**B. 容量粒度**（每轮可用吸盘数 ↔ 轮数 ↔ 成本/进出占比）。注意 `m > 14` 时改用
贪心分配，表格中以"上界"标注。

### 4.4 `verify_framework.py` —— 框架自认证（5 项）

```powershell
python scripts/verify_framework.py
python scripts/verify_framework.py --legacy-root "D:\path\to\旧项目"
```

5 项检查：几何（矢量化核 ↔ 通用复合式）、精确分配（DP ↔ 字典 DP ↔ 全枚举）、
端到端最优性 + 认证下界、legacy 复现（逐位重生成 + 已发表成本重算）、全尺度解校验。
**退出码 = 失败项数**（0 表示全通过）。

### 4.5 `study_seams.py` —— 接缝（首尾窗口）专项研究

```powershell
python scripts/study_seams.py
python scripts/study_seams.py --instance data/one_pass_60.json --evals 120 --seeds 0 1
```

在 `no_home` 口径下把"片段之间的衔接项"逐层拆开，跑四臂消融：A0 现有算法 →
A1 块内构造 + 块序枚举（`u=0`）→ A2 只钉扎端点 → A3 完整（钉扎 + 首尾窗口邻域搜索）。
表格按 **块内** 与 **接缝** 两列分开报告，因为创新点的主张就是"用一点点块内代价换掉
大量接缝代价"。同时给出 `no_home_mst` 认证下界与逐解校验结果。

默认只跑两个种子、120 次评估：一次精确评估 = 片段数 × 吸盘组数 次位掩码 DP
（60 零件 / 5x12 吸盘约 90 ms，命中分配器缓存后约 20 ms）。

### 4.6 `study_seam_steps.py` —— 接缝零件选择的逐步改进（每步留图）

```powershell
python scripts/study_seam_steps.py --evals 300 --seed 0 --out-dir results/seam_steps
```

把三处修正逐项打开，每一步都保存一张 `plot_cluster_seams` 图与一组指标：

| 步骤 | 改动 |
|---|---|
| S0 | 改造前行为（min 松弛矩阵 + 窗口内少量动作） |
| S1 | + 用当前最优解的**真实 (part, cup) 位姿**重建零件对矩阵 |
| S2 | + 端点候选穷举；且用"移到端点"而非"交换"，避免扰乱块内路径 |
| S3 | + 接缝级联合枚举（一次换掉两侧端点） |
| S4 | + 精确目标函数下的块内 or-opt |

输出 `results/seam_steps/S{n}_*_parts.png` 与 `summary.json`。指标里的
**实际 / 可实现最优** 是判断"端点选得准不准"的关键：固定当前吸盘分配、只允许换端点
零件时该接缝能做到多小——它把端点质量从目标函数的涨落里分离出来。

### 4.7 `run_interactive.py` —— 交互式跑单个搜索配置

```powershell
python scripts/run_interactive.py
```

启动后依次询问实例、口径、算法、聚类器、代价模型、预算、种子；若算法是
`block_islands_v2`，再问块序数、**每块序个体数 P**（自动换算 `max_size = 2P`）、
规模策略、交叉率等。全部回车即用默认值，最后打印摘要与**等价 CLI 命令**，确认后
在进程内调用 `msgrp` CLI 运行（记账与结果文件完全一致）。

```powershell
python scripts/run_interactive.py --defaults --evals 200 --seeds 0   # 免交互自检
python scripts/run_interactive.py --dry-run                          # 只打印命令
```

输出默认写到 `results/interactive/<算法>_<预算>_seeds<种子>.json`，并另存
`.solution.json`。运行结束后会在窗口打印：逐种子结果表（成本 / 评估次数 / 缓存命中 /
耗时 / 是否可行）、均值 / 最好 / 最差 / 标准差，以及全局最好解的成本分解与逐轮成本。

---

## 5. Python API（嵌入自己的代码 / notebook）

以下片段均实测可运行：

```python
from msgrp.core import EuclideanCost
from msgrp.data import InstanceConfig, generate_instance, load_instance
from msgrp.evaluation import (Evaluator, MstRelaxationBound, optimality_gap,
                              partition_from_solution, verify_solution)
from msgrp.experiments import RunConfig, run
from msgrp.search import SEARCHERS, Budget

# 1) 生成 / 载入实例
inst = generate_instance(InstanceConfig(name="demo", seed=1, n_groups=2,
                                       cup_cols=2, cup_rows=3, n_parts=12))
inst = load_instance("data/legacy_30.json")          # 也支持 legacy 格式

# 2) 出一个方案（三步 + 记账）
evaluator = Evaluator(inst, EuclideanCost())         # 可传 clusterer=/orderer=/assigner=/regime=
solution = evaluator.evaluate()                       # 也可 evaluate(零件排列)
print(solution.total_cost, solution.n_rounds, solution.cost_breakdown)

# 3) 搜索（预算与记账由框架统一负责）
result = SEARCHERS.build("vrdabc").solve(evaluator, Budget(max_evaluations=150, seed=0))
print(result.best_cost, result.best_sequence[:5], result.evaluations, result.budget["attempts"])

# 4) 认证下界与间隙（以报告方案的划分+组映射为条件）
bound = MstRelaxationBound().compute(
    inst, evaluator.cost_model, partition_from_solution(solution), tables=evaluator.tables
)
print(bound.value, optimality_gap(bound.value, solution.total_cost))

# 5) 独立复算校验
print(verify_solution(inst, evaluator.cost_model, solution).ok)

# 6) 程序化跑一个完整实验（等价于 CLI 的 experiment）
payload = run(RunConfig(name="api_demo", instance_path="data/legacy_30.json",
                        algorithms=["aco"], seeds=[0, 1], max_evaluations=60,
                        output_dir="results/api_demo"), verbose=False)
print(payload["summary"])
```

实测输出（片段）：

```
2) 默认方案 Z = 9846.6 轮数 = 5
3) vrdabc: Z = 7876.7 评估 = 150 尝试 = 155
4) LB = 5431.8 gap = 81.3%
5) 校验: True 最大偏差 = 0.0
6) 实验: {'n_runs': 2, 'n_feasible': 2, 'best': 7071.23, 'mean': 7313.73, ...,
          'mean_evaluations': 60.0, 'verification_failures': 0}
```

---

## 6. 测试入口

```powershell
$env:PYTHONPATH = "src"
python -m unittest                            # 全套 202 个用例（约 8 秒，exit 0）
python -m unittest discover -s tests -t .     # 等价写法；`-t .` 不能省
python -m unittest tests.test_bounds -v       # 单文件
python -m unittest tests.test_no_home -v      # 一次性抓取口径
python -m unittest tests.test_clustering.TestBalancedKMeans -v   # 单个类
pytest tests -q                                # 装了 pytest 也可以
```

> `python -m unittest discover -s tests`（不带 `-t .`）在 Python 3.13+ 上会把 `tests/`
> 当作顶层目录，导致 `from .support import ...` 报 `ImportError`。请用上面两种写法之一。

---

## 7. 环境变量

| 变量 | 作用 | 默认 |
|---|---|---|
| `PYTHONPATH` | 免安装运行时指向 `src` | 空（安装后不需要） |
| `PYTHONIOENCODING` | Windows 控制台正确输出中文 | 建议设为 `utf-8` |
| `MSGRP_LEGACY_ROOT` | 测试用：旧项目（`generated_tool_and_parts.json` 所在处）路径 | 仓库旁的 `机器人多吸盘抓取/机器人多吸盘抓取-暑假`；不存在时相关用例自动 skip |

---

## 8. 退出码约定

| 退出码 | 含义 |
|---|---|
| `0` | 成功 |
| `1` | 参数/路径错误抛出的异常，或 `run_experiment.py` 检测到**解未通过独立校验** |
| `N` | `verify_framework.py`：N = 失败的检查项数 |

---

## 9. 一页速查

```powershell
# 准备
$env:PYTHONPATH = "src"; $env:PYTHONIOENCODING = "utf-8"

python -m msgrp registries                                   # 有哪些策略可选
python scripts/generate_datasets.py                          # 生成 data/*.json
python -m msgrp describe --instance data/legacy_30.json      # 看实例
python -m msgrp plan --instance data/legacy_30.json --clusterer balanced_kmeans
python -m msgrp search --instance data/legacy_30.json --algorithm aco --evals 500 --seeds 0 1 2
python -m msgrp experiment --config configs/experiment_heuristics.json   # 完整实验
python scripts/study_clustering.py                           # 聚类专项研究
python scripts/verify_framework.py                           # 5 项认证
python -m unittest discover -s tests                         # 202 个契约用例
```

端到端最小工作流（6 步）：

```powershell
python scripts/generate_datasets.py                          # 1. 造数据
python -m msgrp describe --instance data/legacy_30.json      # 2. 看数据
python -m msgrp plan --instance data/legacy_30.json          # 3. 出一个基线方案 + 下界 + 校验
python -m msgrp search --instance data/legacy_30.json --algorithm aco `
    --evals 500 --seeds 0 1 2 3 4                            # 4. 搜索提质量
python scripts/run_experiment.py configs/experiment_heuristics.json
                                                             # 5. 多算法对比出表
python scripts/verify_framework.py                           # 6. 给证据
```

---

## 10. 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| `No module named msgrp` | 没设 `PYTHONPATH=src`，也没 `pip install -e .` |
| 控制台中文乱码 | 设 `$env:PYTHONIOENCODING = "utf-8"` |
| `legacy 数据集 not found` | 旧项目不在默认位置；用 `--legacy-root` 或设 `MSGRP_LEGACY_ROOT` |
| 搜索「跑得很快但结果没变」 | 聚类器忽略了传入排列（如 `balanced_kmeans`）⇒ 目标函数恒定。要用按排列切段的 `sequential`，见 `SearchAlgorithm` docstring |
| `NotImplementedError: limited to 20 cups per group` | 精确 DP 的内存护栏；改用 `LOCAL_SOLVERS["greedy"]`/`beam`，或把一轮拆成更小的吸盘组 |
| 下界的 gap 很大（60%+） | 当前只有 `trivial` 与 `mst_relaxation`；更强下界见 `docs/extension_points.md` 的 M2 |
| `no_home` 下 gap 大得离谱（数百 %） | `no_home_mst` 松弛了吸盘单射性，宽吸盘组（每组 10+ 个）时非常松——它是有效性证书，不是质量刻度 |
| 旧下界在 `no_home` 下返回 `valid=False` | 有意为之：式 (5) 含进入/退出项，`no_home` 下会让 LB > OPT。请改用 `--bound no_home_mst` |
| `boundary_stitched` 报 "needs a clusterer that uses the permutation" | 它需要按排列切段的聚类器；换 `sequential` 或 `cluster_blocks` |
| `tests/_tmp/` 删不掉 | 早期环境探测留下的受限权限空目录（已 gitignore），手动删除即可；测试本身会自动清理自己创建的临时目录 |
