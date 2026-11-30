"""交互式运行单个搜索配置。

启动后依次询问实例、口径、算法、预算、种子、块序数 / 每块序个体数等参数，
打印一份摘要与等价 CLI 命令，确认后直接调用 ``msgrp`` 的 CLI 入口运行。

用法::

    python scripts/run_interactive.py
    python scripts/run_interactive.py --defaults --evals 200 --seeds 0   # 免交互自检
    python scripts/run_interactive.py --dry-run                          # 只打印命令，不运行

参数换算：``block_islands*`` 的每块序个体数 P 由 ``max_size = 2 × P`` 决定
（评估器实际初始规模是 ``max_size // 2``）。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from msgrp.cli import main as cli_main  # noqa: E402
from msgrp.core.cost_models import COST_MODELS  # noqa: E402
from msgrp.decomposition.interfaces import CLUSTERERS  # noqa: E402
from msgrp.search import SEARCHERS  # noqa: E402
from msgrp.search.block_islands import SIZING_POLICIES  # noqa: E402

REGIMES = ("no_home", "per_round", "continuous")
DEFAULTS = {
    "instance": "data/one_pass_100_k10.json" if (ROOT / "data/one_pass_100_k10.json").exists() else "data/legacy_30.json",
    "regime": "no_home",
    "algorithm": "block_islands_v2",
    "clusterer": "cluster_blocks",
    "cost_model": "euclidean",
    "evals": 5000,
    "seeds": [0, 1, 2],
    "max_islands": 8,
    "individuals": 5,
    "sizing": "equal",
    "crossover_rate": 0.0,
    "evals_per_island": 50,
    "max_generations": 100000,
    "max_pi_candidates": 64,
    "ant_count": 32,
}


# --------------------------------------------------------------------------- #
# 输入工具
# --------------------------------------------------------------------------- #
def ask(message: str, default=None, cast=str, validate=None, auto: bool = False):
    """询问一个参数；``auto=True`` 时直接取默认值。"""
    suffix = f" [{default}]" if default is not None else ""
    while True:
        if auto and default is not None:
            raw = ""
        else:
            try:
                raw = input(f"{message}{suffix}: ").strip()
            except EOFError:
                raw = ""
        if raw == "":
            if default is None:
                print("  必填，请重新输入。")
                continue
            value = default
        else:
            try:
                value = cast(raw)
            except Exception as exc:  # noqa: BLE001 - 交互输入统一提示
                print(f"  输入无效：{exc}")
                continue
        if validate is not None:
            ok, reason = validate(value)
            if not ok:
                print(f"  {reason}")
                continue
        return value


def parse_seeds(text: str):
    parts = str(text).replace(",", " ").split()
    if not parts:
        raise ValueError("至少给一个种子")
    seeds = [int(part) for part in parts]
    if len(set(seeds)) != len(seeds):
        raise ValueError("种子有重复")
    return seeds


def _in(names):
    def check(value):
        if value not in names:
            return False, f"只能是：{', '.join(names)}"
        return True, ""

    return check


def _positive(value):
    return (value > 0, "必须是正整数") if value <= 0 else (True, "")


def _ratio(value):
    return (0.0 <= value <= 1.0, "必须在 [0, 1] 之间")


def _existing(path):
    if not (ROOT / path).exists() and not Path(path).exists():
        return False, f"文件不存在：{path}"
    return True, ""


# --------------------------------------------------------------------------- #
# 收集参数
# --------------------------------------------------------------------------- #
def collect(auto: bool = False) -> dict:
    print("=" * 72)
    print("MSGRP 交互式运行器：直接回车使用方括号里的默认值")
    print("=" * 72)

    cfg = {}
    cfg["instance"] = ask(
        "实例 JSON 路径", DEFAULTS["instance"], validate=_existing, auto=auto
    )
    cfg["regime"] = ask(
        "成本口径 no_home / per_round / continuous",
        DEFAULTS["regime"],
        validate=_in(REGIMES),
        auto=auto,
    )
    cfg["algorithm"] = ask(
        "搜索算法（registries 可看全表）",
        DEFAULTS["algorithm"],
        validate=_in(SEARCHERS.names()),
        auto=auto,
    )
    cfg["clusterer"] = ask(
        "聚类器",
        DEFAULTS["clusterer"],
        validate=_in(CLUSTERERS.names()),
        auto=auto,
    )
    cfg["cost_model"] = ask(
        "代价模型", DEFAULTS["cost_model"], validate=_in(COST_MODELS.names()), auto=auto
    )
    cfg["evals"] = ask(
        "评估预算（唯一精确评估次数）", DEFAULTS["evals"], cast=int, validate=_positive, auto=auto
    )
    cfg["seeds"] = ask(
        "随机种子（空格或逗号分隔）",
        DEFAULTS["seeds"],
        cast=parse_seeds,
        auto=auto,
    )

    algorithm = cfg["algorithm"]
    params: dict = {}
    if algorithm in ("block_islands", "block_islands_v2"):
        cfg["max_islands"] = ask(
            "块序数 max_islands（岛的数量）",
            DEFAULTS["max_islands"],
            cast=int,
            validate=_positive,
            auto=auto,
        )
        cfg["individuals"] = ask(
            "每个块序的个体数 P（自动换算 max_size = 2P）",
            DEFAULTS["individuals"],
            cast=int,
            validate=_positive,
            auto=auto,
        )
        cfg["sizing"] = ask(
            "规模策略 equal / racing / ucb / sh",
            DEFAULTS["sizing"],
            validate=_in(SIZING_POLICIES.names()),
            auto=auto,
        )
        if algorithm == "block_islands_v2":
            cfg["crossover_rate"] = ask(
                "岛内 OX 交叉率（0 表示关闭）",
                DEFAULTS["crossover_rate"],
                cast=float,
                validate=_ratio,
                auto=auto,
            )
            cfg["max_pi_candidates"] = ask(
                "大 K 候选池大小 max_pi_candidates",
                DEFAULTS["max_pi_candidates"],
                cast=int,
                validate=_positive,
                auto=auto,
            )
        cfg["evals_per_island"] = ask(
            "每个岛分摊的评估数（预算截断用）",
            DEFAULTS["evals_per_island"],
            cast=int,
            validate=_positive,
            auto=auto,
        )
        cfg["max_generations"] = ask(
            "代数上限 max_generations",
            DEFAULTS["max_generations"],
            cast=int,
            validate=_positive,
            auto=auto,
        )
        params.update(
            {
                "max_islands": cfg["max_islands"],
                "max_size": 2 * cfg["individuals"],
                "sizing": cfg["sizing"],
                "evals_per_island": cfg["evals_per_island"],
                "max_generations": cfg["max_generations"],
            }
        )
        if algorithm == "block_islands_v2":
            params["crossover_rate"] = cfg["crossover_rate"]
            params["max_pi_candidates"] = cfg["max_pi_candidates"]
    elif algorithm == "aco_flat":
        cfg["ant_count"] = ask(
            "每轮蚂蚁数 ant_count", DEFAULTS["ant_count"], cast=int, validate=_positive, auto=auto
        )
        params["ant_count"] = cfg["ant_count"]

    cfg["params"] = params
    default_out = (
        "results/interactive/"
        f"{algorithm}_{cfg['evals']}_seeds{'-'.join(map(str, cfg['seeds']))}.json"
    )
    cfg["out"] = ask("结果输出路径 --out", default_out, auto=auto)
    return cfg


# --------------------------------------------------------------------------- #
# 摘要与运行
# --------------------------------------------------------------------------- #
def build_argv(cfg: dict) -> list:
    argv = [
        "search",
        "--instance",
        str(cfg["instance"]),
        "--algorithm",
        str(cfg["algorithm"]),
        "--regime",
        str(cfg["regime"]),
        "--clusterer",
        str(cfg["clusterer"]),
        "--cost-model",
        str(cfg["cost_model"]),
        "--evals",
        str(cfg["evals"]),
        "--seeds",
        *[str(seed) for seed in cfg["seeds"]],
        "--out",
        str(cfg["out"]),
    ]
    if cfg["params"]:
        argv += ["--params", json.dumps(cfg["params"], ensure_ascii=False)]
    return argv


def print_summary(cfg: dict, argv: list) -> None:
    print()
    print("-" * 72)
    print("将按以下配置运行")
    print("-" * 72)
    print(f"  算法      : {cfg['algorithm']}")
    print(f"  实例      : {cfg['instance']}")
    print(f"  口径      : {cfg['regime']}    聚类器: {cfg['clusterer']}    代价模型: {cfg['cost_model']}")
    print(f"  预算      : {cfg['evals']} 次评估    种子: {cfg['seeds']}")
    if "max_islands" in cfg:
        print(
            f"  块序数    : {cfg['max_islands']}    每序个体 P: {cfg['individuals']}"
            f"（max_size={2 * cfg['individuals']}）    规模策略: {cfg['sizing']}"
        )
        if cfg["algorithm"] == "block_islands_v2":
            print(
                f"  交叉率    : {cfg['crossover_rate']}    候选池: {cfg['max_pi_candidates']}"
                f"    每岛评估配额: {cfg['evals_per_island']}"
            )
    elif cfg["algorithm"] == "aco_flat":
        print(f"  蚂蚁数    : {cfg['ant_count']}")
    print(f"  输出      : {cfg['out']}（另有 .solution.json）")
    print()
    print("等价命令：")
    print("  python -m msgrp " + subprocess.list2cmdline(argv))
    print("-" * 72)


def print_result_summary(out_path: Path) -> None:
    """把 ``--out`` 写出的 JSON 汇总成窗口里的结果表。"""
    if not out_path.exists():
        print(f"\n（未找到结果文件：{out_path}）")
        return
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    runs = payload.get("runs") or []
    if not runs:
        print("\n（结果文件里没有任何 run）")
        return

    print()
    print("=" * 72)
    print("运行结果")
    print("=" * 72)
    header = (
        f"{'seed':>5}  {'cost':>13}  {'evals':>6}  {'cache':>6}  "
        f"{'time(s)':>8}  {'feasible':>8}"
    )
    print(header)
    print("-" * len(header))
    costs = []
    for row in runs:
        seed = row.get("seed")
        if seed is None:
            seed = (row.get("budget") or {}).get("seed", "-")
        cost = row.get("best_cost")
        if cost is None:
            cost_text = "INFEASIBLE"
        else:
            cost_text = f"{float(cost):.1f}"
            costs.append(float(cost))
        print(
            f"{seed:>5}  {cost_text:>13}  {row.get('evaluations', 0):>6}  "
            f"{row.get('cache_hits', 0):>6}  {row.get('elapsed_sec', 0.0):>8.2f}  "
            f"{'yes' if cost is not None else 'no':>8}"
        )
    if costs:
        mean = sum(costs) / len(costs)
        variance = sum((value - mean) ** 2 for value in costs) / len(costs)
        print("-" * len(header))
        print(f"{'mean':>5}  {mean:>13.1f}  {'':>6}  {'':>6}  {'':>8}")
        print(f"{'best':>5}  {min(costs):>13.1f}")
        print(f"{'worst':>5}  {max(costs):>13.1f}")
        print(f"{'std':>5}  {variance ** 0.5:>13.1f}")

    solution_path = out_path.with_name(out_path.stem + ".solution.json")
    if not solution_path.exists():
        return
    solution = json.loads(solution_path.read_text(encoding="utf-8"))
    print()
    print("-" * 72)
    print("全局最好解")
    print("-" * 72)
    if not solution.get("feasible"):
        print("  不可行（no feasible cup assignment）")
        return
    print(
        f"  total_cost = {solution.get('total_cost'):.1f}"
        f"    makespan = {solution.get('makespan'):.1f}"
        f"    rounds = {solution.get('n_rounds')}"
        f"    parts = {solution.get('n_parts')}"
        f"    balance = {solution.get('balance_ratio'):.3f}"
    )
    detail = solution.get("cost_detail") or {}
    print(
        "  成本分解: "
        + "  ".join(
            f"{key}={detail.get(key, 0.0):.1f}"
            for key in ("entry", "internal", "connection", "exit", "suction")
        )
    )
    rounds = solution.get("rounds") or []
    for item in rounds[:12]:
        print(
            f"  round {item.get('round'):>2}: group={item.get('group_id')}"
            f"  parts={item.get('n_parts')}  cost={item.get('cost', 0.0):.1f}"
        )
    if len(rounds) > 12:
        print(f"  …… 其余 {len(rounds) - 12} 轮略")
    print(f"\n  记录文件: {out_path}")
    print(f"  最好解  : {solution_path}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="交互式运行单个 MSGRP 搜索配置")
    parser.add_argument("--defaults", action="store_true", help="全部使用默认值，不询问")
    parser.add_argument("--dry-run", action="store_true", help="只打印摘要与命令，不运行")
    parser.add_argument("--evals", type=int, default=None, help="覆盖默认预算（便于自检）")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="覆盖默认种子")
    parser.add_argument("--out", default=None, help="覆盖输出路径")
    args = parser.parse_args(argv)

    if args.evals is not None:
        DEFAULTS["evals"] = args.evals
    if args.seeds is not None:
        DEFAULTS["seeds"] = list(args.seeds)

    try:
        cfg = collect(auto=args.defaults)
    except KeyboardInterrupt:
        print("\n已取消。")
        return 130
    if args.out:
        cfg["out"] = args.out

    argv_cli = build_argv(cfg)
    print_summary(cfg, argv_cli)

    if args.dry_run:
        print("dry-run：未执行。")
        return 0

    if not args.defaults:
        try:
            answer = input("确认运行？[Y/n]: ").strip().lower()
        except EOFError:
            answer = ""
        if answer not in ("", "y", "yes"):
            print("已取消。")
            return 0

    output = ROOT / cfg["out"]
    output.parent.mkdir(parents=True, exist_ok=True)
    print("\n开始运行……\n")
    try:
        code = int(cli_main(argv_cli) or 0)
    except KeyboardInterrupt:
        print("\n运行被中断。")
        return 130
    if code == 0:
        print_result_summary(output)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
