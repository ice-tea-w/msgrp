"""文献迁移算法对比图（60 / 100 零件，2k evals）。

读 ``results/literature/*/combined.json``，画两个面板的均值柱状图；
柱上标注相对 V2 的百分比。用于正文/附录的“文献迁移算法”对比。
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = _REPO_ROOT / "results" / "paper"
ORDER = ["V2", "VRDABC", "AEDGA", "HGA", "DUTTA", "TONG"]
COLORS = {
    "V2": "#0072B2",
    "SA": "#D55E00",
    "GA": "#009E73",
    "ACO": "#CC79A7",
    "ABC": "#E69F00",
    "VRDABC": "#56B4E9",
    "AEDGA": "#8C6BB1",
    "HGA": "#009E73",
    "DUTTA": "#E69F00",
    "TONG": "#CC79A7",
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
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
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


def _means(path: Path) -> Dict[str, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("budgets", {}).get("2000", [])
    return {
        str(row["arm"]): float(row["mean"])
        for row in rows
        if row.get("mean") is not None
    }


def _panel(ax, means: Dict[str, float], title: str) -> None:
    arms = [arm for arm in ORDER if arm in means]
    baseline = means.get("V2")
    values = [means[arm] for arm in arms]
    positions = list(range(len(arms)))
    bars = ax.bar(
        positions,
        values,
        color=[COLORS.get(arm, "#777777") for arm in arms],
        edgecolor="black",
        linewidth=0.4,
        width=0.7,
    )
    for index, (arm, value, bar) in enumerate(zip(arms, values, bars)):
        if arm == "V2" or baseline is None:
            text = f"{value:.0f}"
        else:
            text = f"{(value - baseline) / baseline:+.0%}"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + max(values) * 0.015,
            text,
            ha="center",
            va="bottom",
            fontsize=6.2,
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(
        ["BOIS" if arm == "V2" else arm for arm in arms], rotation=25, ha="right"
    )
    ax.set_ylabel("Mean exact cost")
    ax.set_title(title, fontsize=8, loc="left")
    ax.grid(axis="y", alpha=0.25, linewidth=0.4)
    ax.set_ylim(0, max(values) * 1.16)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="文献迁移算法对比图")
    parser.add_argument(
        "--sixty", default="results/literature/one_pass_60/combined.json"
    )
    parser.add_argument(
        "--hundred", default="results/literature/one_pass_100_k10/combined.json"
    )
    parser.add_argument("--out", default="fig_literature_comparison")
    args = parser.parse_args(argv)

    use_ieee_style()
    sixty = _means(_REPO_ROOT / args.sixty)
    hundred = _means(_REPO_ROOT / args.hundred)
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.16, 3.0))
    _panel(ax_a, sixty, "(a) 60 parts, 2,000 evals, 10 seeds")
    _panel(ax_b, hundred, "(b) 100 parts, 2,000 evals, 5 seeds")
    fig.tight_layout()
    _save(fig, args.out)

    with (OUT / f"{args.out}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["instance", "arm", "mean", "relative_to_V2"])
        for label, means in (("one_pass_60", sixty), ("one_pass_100_k10", hundred)):
            base = means.get("V2")
            for arm in ORDER:
                if arm not in means:
                    continue
                value = means[arm]
                rel = (value - base) / base if base else None
                writer.writerow([label, arm, value, rel])
    print(f"  written: {OUT / (args.out + '.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
