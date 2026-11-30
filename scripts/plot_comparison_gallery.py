"""多样化的对比图（radar / heatmap / bump / bubble / dumbbell）。

数据来自主基线与文献迁移算法的合并结果：
``results/baselines/one_pass_*/combined.json``、
``results/literature/one_pass_*/combined.json``。

用法::

    python scripts/plot_comparison_gallery.py
    python scripts/plot_comparison_gallery.py --fig radar heatmap
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = _REPO_ROOT / "results" / "paper"

MAIN_ARMS = ["V2", "SA", "GA", "ABC", "ACO"]
LABELS = {"V2": "BOIS", "SA": "SA", "GA": "GA", "ABC": "ABC", "ACO": "ACO"}
COLORS = {
    "V2": "#0072B2",
    "SA": "#D55E00",
    "GA": "#009E73",
    "ABC": "#E69F00",
    "ACO": "#CC79A7",
}
LIT_ARMS = ["V2", "VRDABC", "AEDGA", "HGA", "DUTTA", "TONG"]
LIT_LABELS = {
    "V2": "BOIS",
    "VRDABC": "VRDABC",
    "AEDGA": "AEDGA",
    "HGA": "HGA",
    "DUTTA": "DUTTA",
    "TONG": "TONG",
}
INSTANCES: "List[Tuple[str, str, int]]" = [
    ("one_pass_30_k3", "30", 3),
    ("one_pass_60", "60", 5),
    ("one_pass_100_k10", "100", 10),
]
BUDGETS = [("2000", "2k"), ("5000", "5k")]


def use_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.linewidth": 0.6,
            "grid.linewidth": 0.4,
            "lines.linewidth": 1.2,
            "lines.markersize": 3.5,
            "legend.frameon": False,
            "legend.handlelength": 2.2,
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


def _load_combined(path: Path, budget: str) -> Dict[str, Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("budgets", {}).get(str(budget), [])
    return {str(row["arm"]): row for row in rows}


def _mean(row: Optional[Dict[str, Any]]) -> Optional[float]:
    if not row:
        return None
    value = row.get("mean")
    return None if value is None else float(value)


def _scenarios() -> "List[Tuple[str, str, str]]":
    """(instance_dir, K label, budget label, budget key)"""
    out = []
    for name, klabel, _k in INSTANCES:
        for key, blabel in BUDGETS:
            out.append((name, klabel, blabel, key))
    return out


def fig_radar() -> None:
    scenarios = _scenarios()
    values: Dict[str, List[float]] = {arm: [] for arm in MAIN_ARMS}
    for name, _klabel, _blabel, key in scenarios:
        rows = _load_combined(_REPO_ROOT / "results" / "baselines" / name / "combined.json", key)
        available = {arm: _mean(rows.get(arm)) for arm in MAIN_ARMS}
        finite = [v for v in available.values() if v is not None]
        best = min(finite)
        for arm in MAIN_ARMS:
            value = available[arm]
            values[arm].append(100.0 * best / value if value else 0.0)

    labels = [f"{klabel}/{blabel}" for _n, klabel, blabel, _k in scenarios]
    angles = np.linspace(0, 2 * math.pi, len(labels), endpoint=False).tolist()
    angles += [angles[0]]
    fig = plt.figure(figsize=(3.5, 3.4))
    ax = fig.add_subplot(111, polar=True)
    ax.set_theta_offset(math.pi / 2)
    ax.set_theta_direction(-1)
    for arm in MAIN_ARMS:
        series = values[arm] + [values[arm][0]]
        ax.plot(angles, series, color=COLORS[arm], linewidth=1.1, label=LABELS[arm])
        ax.fill(angles, series, color=COLORS[arm], alpha=0.06)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=6.3)
    ax.set_ylim(60, 101)
    ax.set_yticks([60, 70, 80, 90, 100])
    ax.set_yticklabels(["60", "70", "80", "90", "100"], fontsize=6)
    ax.set_title("Relative performance (100 = best; outer = better)", fontsize=8, pad=14)
    ax.legend(loc="upper right", bbox_to_anchor=(1.28, 1.15), fontsize=6.5)
    _save(fig, "fig_radar_baselines")


def fig_heatmap() -> None:
    scenarios = _scenarios()
    table = np.full((len(MAIN_ARMS), len(scenarios)), np.nan)
    for col, (name, _klabel, _blabel, key) in enumerate(scenarios):
        rows = _load_combined(_REPO_ROOT / "results" / "baselines" / name / "combined.json", key)
        base = _mean(rows.get("V2"))
        for row, arm in enumerate(MAIN_ARMS):
            value = _mean(rows.get(arm))
            if value is not None and base:
                table[row, col] = 100.0 * (value - base) / base

    fig, ax = plt.subplots(figsize=(5.0, 2.35))
    im = ax.imshow(table, cmap="RdYlGn_r", vmin=-15, vmax=55, aspect="auto")
    ax.set_xticks(range(len(scenarios)))
    ax.set_xticklabels(
        [f"{klabel}/{blabel}" for _n, klabel, blabel, _k in scenarios], rotation=0, fontsize=6.5
    )
    ax.set_yticks(range(len(MAIN_ARMS)))
    ax.set_yticklabels([LABELS[a] for a in MAIN_ARMS], fontsize=7)
    for row in range(len(MAIN_ARMS)):
        for col in range(len(scenarios)):
            value = table[row, col]
            if np.isnan(value):
                continue
            text = "0" if abs(value) < 0.05 else f"{value:+.1f}"
            color = "white" if value > 30 else "black"
            ax.text(col, row, text, ha="center", va="center", fontsize=6.2, color=color)
    ax.set_xlabel("instance / budget")
    ax.set_title("Cost above BOIS (%)  (green = better than BOIS)", fontsize=8, loc="left")
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="%")
    fig.tight_layout()
    _save(fig, "fig_heatmap_gap")


def fig_bump() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.5), sharey=True)
    for ax, (name, klabel, _k) in zip(axes, INSTANCES):
        ranks: Dict[str, List[int]] = {arm: [] for arm in MAIN_ARMS}
        for key, _blabel in BUDGETS:
            rows = _load_combined(_REPO_ROOT / "results" / "baselines" / name / "combined.json", key)
            ordered = sorted(
                [arm for arm in MAIN_ARMS if _mean(rows.get(arm)) is not None],
                key=lambda arm: float(_mean(rows[arm])),
            )
            for rank, arm in enumerate(ordered, start=1):
                ranks[arm].append(rank)
        for arm in MAIN_ARMS:
            if len(ranks[arm]) != 2:
                continue
            ax.plot([0, 1], ranks[arm], marker="o", color=COLORS[arm], linewidth=1.2)
            ax.text(1.05, ranks[arm][-1], LABELS[arm], fontsize=6.2, va="center", color=COLORS[arm])
        ax.set_xlim(-0.1, 1.55)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["2k", "5k"])
        ax.set_title(f"{klabel} parts (K={_k})", fontsize=7.5, loc="left")
        ax.grid(axis="y", alpha=0.2, linewidth=0.4)
    axes[0].set_ylabel("rank (1 = best)")
    axes[0].set_ylim(5.6, 0.4)
    axes[0].set_yticks([1, 2, 3, 4, 5])
    fig.suptitle("Rank changes when the budget doubles", fontsize=8, y=1.0)
    fig.tight_layout()
    _save(fig, "fig_bump_budget")


def fig_bubble() -> None:
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    for name, klabel, k in INSTANCES:
        rows = _load_combined(_REPO_ROOT / "results" / "baselines" / name / "combined.json", "2000")
        for arm in MAIN_ARMS:
            row = rows.get(arm)
            if not row:
                continue
            x = float(row.get("mean_seconds") or 0.0)
            y = float(row["mean"])
            ax.scatter(
                x,
                y,
                s=18 + 4.0 * k,
                color=COLORS[arm],
                marker="o",
                edgecolor="black",
                linewidth=0.35,
                alpha=0.85,
            )
            ax.annotate(
                str(k),
                (x, y),
                textcoords="offset points",
                xytext=(3, -7),
                fontsize=5.0,
                color="#555555",
            )
            if arm in ("V2", "SA") and k in (30, 100):
                ax.annotate(
                    f"{LABELS[arm]}-{klabel}",
                    (x, y),
                    textcoords="offset points",
                    xytext=(4, 3),
                    fontsize=5.6,
                )
    ax.set_xscale("log")
    ax.set_xticks([20, 30, 50, 100, 200])
    ax.set_xticklabels(["20", "30", "50", "100", "200"])
    ax.set_xlabel("mean wall-clock (s, log)")
    ax.set_ylabel("mean exact cost (2,000 evals)")
    ax.set_title("Cost vs time (bubble size = K)", fontsize=8, loc="left")
    for arm in MAIN_ARMS:
        ax.scatter([], [], color=COLORS[arm], s=20, label=LABELS[arm], edgecolor="black", linewidth=0.3)
    ax.legend(fontsize=6, loc="upper left")
    ax.grid(alpha=0.2, linewidth=0.4)
    _save(fig, "fig_bubble_tradeoff")


def fig_dumbbell() -> None:
    sixty = _load_combined(_REPO_ROOT / "results" / "literature" / "one_pass_60" / "combined.json", "2000")
    hundred = _load_combined(
        _REPO_ROOT / "results" / "literature" / "one_pass_100_k10" / "combined.json", "2000"
    )
    base60, base100 = _mean(sixty.get("V2")), _mean(hundred.get("V2"))
    rows = []
    for arm in LIT_ARMS:
        if arm == "V2":
            continue
        a, b = _mean(sixty.get(arm)), _mean(hundred.get(arm))
        if a is None or b is None or not base60 or not base100:
            continue
        rows.append((arm, 100.0 * (a - base60) / base60, 100.0 * (b - base100) / base100))
    rows.sort(key=lambda item: item[1])

    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    max_gap = max(max(gap60, gap100) for _arm, gap60, gap100 in rows)
    for index, (arm, gap60, gap100) in enumerate(rows):
        ax.plot([gap60, gap100], [index, index], color="#bdbdbd", linewidth=1.4, zorder=1)
        ax.scatter(gap60, index, color="#1f5fa8", s=24, zorder=3, label="60 parts" if index == 0 else None)
        ax.scatter(gap100, index, color="#D55E00", s=24, zorder=3, label="100 parts" if index == 0 else None)
        ax.text(max(gap60, gap100) + 1.5, index, f"+{gap60:.0f}% / +{gap100:.0f}%", va="center", fontsize=5.8)
    ax.axvline(0, color="black", linewidth=0.7)
    ax.set_xlim(-2, max_gap + 25)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([LIT_LABELS[arm] for arm, _a, _b in rows], fontsize=7)
    ax.set_xlabel("cost above BOIS (%)")
    ax.set_title("Literature baselines: 60 vs 100 parts", fontsize=8, loc="left")
    ax.grid(axis="x", alpha=0.2, linewidth=0.4)
    ax.legend(fontsize=6, loc="lower right")
    fig.tight_layout()
    _save(fig, "fig_literature_dumbbell")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="多样化对比图")
    parser.add_argument(
        "--fig",
        nargs="+",
        default=["all"],
        choices=["all", "radar", "heatmap", "bump", "bubble", "dumbbell"],
    )
    args = parser.parse_args(argv)
    use_ieee_style()
    OUT.mkdir(parents=True, exist_ok=True)
    selected = set(args.fig)
    if "all" in selected:
        selected = {"radar", "heatmap", "bump", "bubble", "dumbbell"}
    if "radar" in selected:
        print("radar")
        fig_radar()
    if "heatmap" in selected:
        print("heatmap")
        fig_heatmap()
    if "bump" in selected:
        print("bump")
        fig_bump()
    if "bubble" in selected:
        print("bubble")
        fig_bubble()
    if "dumbbell" in selected:
        print("dumbbell")
        fig_dumbbell()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
