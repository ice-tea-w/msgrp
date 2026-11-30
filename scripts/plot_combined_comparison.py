"""一张图里对比：BOIS + 基础启发式 + 文献迁移算法（不同图表类型）。

面板：
(a) 60/100 零件相对 BOIS 的成本差（bar + dot）；
(b) 60 零件 / 2k 的 10 seeds 分布（violin + strip）；
(c) 60 零件 / 2k 的相对成本 vs 墙钟（bubble，气泡大小 = 吞吐）；
(d) 60 零件 / 2k 的多指标归一化热图（cost gap / time / throughput）。

用法::

    python scripts/plot_combined_comparison.py
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = _REPO_ROOT / "results" / "paper"

ORDER = ["V2", "SA", "GA", "ABC", "ACO", "VRDABC", "AEDGA", "HGA", "DUTTA", "TONG"]
LABELS = {
    "V2": "BOIS",
    "SA": "SA",
    "GA": "GA",
    "ABC": "ABC",
    "ACO": "ACO",
    "VRDABC": "VRDABC",
    "AEDGA": "AEDGA",
    "HGA": "HGA",
    "DUTTA": "DUTTA",
    "TONG": "TONG",
}
FAMILY = {
    "V2": "BOIS",
    "SA": "basic",
    "GA": "basic",
    "ABC": "basic",
    "ACO": "basic",
    "VRDABC": "literature",
    "AEDGA": "literature",
    "HGA": "literature",
    "DUTTA": "literature",
    "TONG": "literature",
}
COLORS = {
    "V2": "#0072B2",
    "SA": "#D55E00",
    "GA": "#009E73",
    "ABC": "#E69F00",
    "ACO": "#CC79A7",
    "VRDABC": "#56B4E9",
    "AEDGA": "#7570B3",
    "HGA": "#A6761D",
    "DUTTA": "#E7298A",
    "TONG": "#666666",
}


def use_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "legend.fontsize": 6.5,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "axes.linewidth": 0.6,
            "grid.linewidth": 0.4,
            "lines.linewidth": 1.2,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save(fig, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf")
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"  written: {OUT / (stem + '.pdf')}")


def _rows(path: Path, budget: str) -> Dict[str, Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("budgets", {}).get(str(budget), [])
    return {str(row["arm"]): row for row in rows}


def _mean(rows: Dict[str, Dict[str, Any]], arm: str) -> Optional[float]:
    row = rows.get(arm)
    if not row or row.get("mean") is None:
        return None
    return float(row["mean"])


def _runs(rows: Dict[str, Dict[str, Any]], arm: str) -> List[float]:
    row = rows.get(arm, {})
    out = []
    for run in row.get("runs", []):
        value = run.get("exact_cost")
        if value is not None:
            out.append(float(value))
    return out


def _family_marker(arm: str) -> str:
    if FAMILY[arm] == "BOIS":
        return "*"
    if FAMILY[arm] == "basic":
        return "s"
    return "^"


def _panel_bars(ax, sixty, hundred) -> None:
    base60 = _mean(sixty, "V2")
    base100 = _mean(hundred, "V2")
    arms = [arm for arm in ORDER if _mean(sixty, arm) is not None]
    arms.sort(key=lambda arm: (_mean(sixty, arm) or 0.0) / (base60 or 1.0))
    positions = list(range(len(arms)))
    gap60 = [100.0 * ((_mean(sixty, arm) or base60) - base60) / base60 for arm in arms]
    gap100 = [
        100.0 * ((_mean(hundred, arm) or base100) - base100) / base100
        if _mean(hundred, arm) is not None and base100
        else None
        for arm in arms
    ]
    ax.barh(
        positions,
        gap60,
        color=[COLORS[arm] for arm in arms],
        edgecolor="black",
        linewidth=0.35,
        height=0.65,
        alpha=0.9,
    )
    for index, value in enumerate(gap100):
        if value is None:
            continue
        ax.scatter(
            value,
            index,
            marker="D",
            s=20,
            facecolor="white",
            edgecolor="black",
            linewidth=0.6,
            zorder=5,
        )
    ax.barh([], [], color="#999999", label="60 parts (bar)")
    ax.scatter([], [], marker="D", s=20, facecolor="white", edgecolor="black", label="100 parts")
    ax.legend(loc="lower right", fontsize=5.8)
    ax.axvline(0, color="black", linewidth=0.7)
    ax.set_yticks(positions)
    ax.set_yticklabels([LABELS[arm] for arm in arms], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlabel("cost above BOIS (%) at 2,000 evals")
    ax.set_title("(a) mean gap: 60 parts (bar) vs 100 parts (diamond)", fontsize=7.5, loc="left")
    ax.grid(axis="x", alpha=0.2, linewidth=0.4)
    ax.set_xlim(min(-2, min(gap60) - 2), max(gap60 + [v for v in gap100 if v is not None]) + 8)


def _panel_violin(ax, sixty) -> None:
    arms = [arm for arm in ORDER if _runs(sixty, arm)]
    data = [_runs(sixty, arm) for arm in arms]
    parts = ax.violinplot(
        data,
        positions=range(len(arms)),
        widths=0.75,
        showmeans=False,
        showmedians=True,
        showextrema=False,
    )
    for index, body in enumerate(parts["bodies"]):
        body.set_facecolor(COLORS[arms[index]])
        body.set_edgecolor("black")
        body.set_linewidth(0.35)
        body.set_alpha(0.65)
    for index, values in enumerate(data):
        jitter = np.linspace(-0.12, 0.12, len(values))
        ax.scatter(
            index + jitter,
            values,
            s=4,
            color="black",
            alpha=0.45,
            linewidths=0,
            zorder=3,
        )
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([LABELS[arm] for arm in arms], rotation=45, ha="right", fontsize=6.2)
    ax.set_ylabel("exact cost (60 parts, 2k)")
    ax.set_title("(b) distribution over 10 seeds", fontsize=7.5, loc="left")
    ax.grid(axis="y", alpha=0.2, linewidth=0.4)


def _panel_bubble(ax, sixty) -> None:
    base = _mean(sixty, "V2")
    for arm in ORDER:
        if _mean(sixty, arm) is None:
            continue
        row = sixty[arm]
        x = float(row.get("mean_seconds") or 0.0)
        gap = 100.0 * ((_mean(sixty, arm) or base) - base) / base
        speed = float(row.get("evals_per_sec") or 1.0)
        ax.scatter(
            x,
            gap,
            s=18 + 1.5 * speed,
            color=COLORS[arm],
            marker=_family_marker(arm),
            edgecolor="black",
            linewidth=0.4,
            alpha=0.85,
            zorder=3,
        )
        ax.annotate(
            LABELS[arm],
            (x, gap),
            textcoords="offset points",
            xytext=(4, 3),
            fontsize=5.4,
            color="black",
        )
    ax.set_xscale("log")
    ax.set_xlabel("mean wall-clock (s, log)")
    ax.set_ylabel("cost above BOIS (%)")
    ax.set_title("(c) quality vs time (bubble = throughput)", fontsize=7.5, loc="left")
    ax.axhline(0, color="black", linewidth=0.6)
    ax.grid(alpha=0.2, linewidth=0.4)


def _panel_heatmap(ax, sixty) -> None:
    base = _mean(sixty, "V2")
    arms = [arm for arm in ORDER if _mean(sixty, arm) is not None]
    gap = np.array([100.0 * ((_mean(sixty, arm) or base) - base) / base for arm in arms])
    times = np.array([float(sixty[arm].get("mean_seconds") or 0.0) for arm in arms])
    speed = np.array([float(sixty[arm].get("evals_per_sec") or 0.0) for arm in arms])

    def norm_lower(values: np.ndarray) -> np.ndarray:
        span = values.max() - values.min()
        return (values.max() - values) / span if span > 0 else np.ones_like(values)

    def norm_higher(values: np.ndarray) -> np.ndarray:
        span = values.max() - values.min()
        return (values - values.min()) / span if span > 0 else np.ones_like(values)

    matrix = np.column_stack([norm_lower(gap), norm_lower(times), norm_higher(speed)])
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["cost gap", "wall-clock", "throughput"], fontsize=6.2)
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([LABELS[arm] for arm in arms], fontsize=6.2)
    for row in range(len(arms)):
        ax.text(0, row, f"{gap[row]:+.0f}%", ha="center", va="center", fontsize=5.4)
        ax.text(1, row, f"{times[row]:.0f}s", ha="center", va="center", fontsize=5.4)
        ax.text(2, row, f"{speed[row]:.0f}/s", ha="center", va="center", fontsize=5.4)
    ax.set_title("(d) normalized metrics (green = better)", fontsize=7.5, loc="left")
    ax.figure.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    ax.set_xlabel("60 parts / 2,000 evals")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="一张图：BOIS + 基础 + 文献算法")
    parser.add_argument("--out", default="fig_all_algorithms_composite")
    args = parser.parse_args(argv)

    use_ieee_style()
    sixty_basic = _rows(_REPO_ROOT / "results" / "baselines" / "one_pass_60" / "combined.json", "2000")
    hundred_basic = _rows(_REPO_ROOT / "results" / "baselines" / "one_pass_100_k10" / "combined.json", "2000")
    sixty_lit = _rows(_REPO_ROOT / "results" / "literature" / "one_pass_60" / "combined.json", "2000")
    hundred_lit = _rows(_REPO_ROOT / "results" / "literature" / "one_pass_100_k10" / "combined.json", "2000")
    sixty = {**sixty_basic, **sixty_lit}
    hundred = {**hundred_basic, **hundred_lit}

    fig = plt.figure(figsize=(7.16, 6.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.0], height_ratios=[1.0, 1.0])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    _panel_bars(ax_a, sixty, hundred)
    _panel_violin(ax_b, sixty)
    _panel_bubble(ax_c, sixty)
    _panel_heatmap(ax_d, sixty)
    fig.tight_layout()
    _save(fig, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
