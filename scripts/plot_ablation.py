"""接缝逐步消融图（S0–S5，10 个布局）。

数据来自 ``results/seam_steps_instances/study.json``：
(a) 每步的总成本，拆成块内 + 接缝（堆叠柱），误差棒为总成本标准差；
(b) 端点质量指标“实际接缝 / 可实现最优接缝”（越接近 1 越好）。

用法::

    python scripts/plot_ablation.py
    python scripts/plot_ablation.py --study results/seam_steps_instances/study.json
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = _REPO_ROOT / "results" / "paper"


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


def _load(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data["aggregate"])


def plot(rows: Sequence[Dict[str, Any]], out_stem: str = "fig_ablation") -> None:
    labels = [str(row["step"]).split("_")[0] for row in rows]
    x = list(range(len(rows)))
    internal = [float(row["internal_mean"]) for row in rows]
    seam = [float(row["connection_mean"]) for row in rows]
    total = [float(row["total_mean"]) for row in rows]
    total_std = [float(row["total_std"]) for row in rows]
    ratio = [float(row["seam_ratio_mean"]) for row in rows]
    gain = [float(row["total_gain_vs_S0_pct"]) for row in rows]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.16, 2.95))

    # (a) 堆叠柱：块内 + 接缝
    ax_a.bar(x, internal, color="#9ecae1", edgecolor="black", linewidth=0.4, label="internal")
    ax_a.bar(
        x,
        seam,
        bottom=internal,
        color="#f4a261",
        edgecolor="black",
        linewidth=0.4,
        label="seam",
    )
    ax_a.errorbar(x, total, yerr=total_std, fmt="none", ecolor="black", elinewidth=0.6, capsize=2)
    for index, row in enumerate(rows):
        ax_a.text(
            index,
            total[index] + total_std[index] + 80,
            f"{gain[index]:+.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.2,
            color="#1f5fa8" if labels[index] in ("S2", "S5") else "black",
        )
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(labels)
    ax_a.set_ylabel("Mean exact cost $Z$")
    ax_a.set_xlabel("seam-refinement step")
    ax_a.set_title("(a) where the cost changes", fontsize=8, loc="left")
    ax_a.grid(axis="y", alpha=0.25, linewidth=0.4)
    ax_a.legend(loc="upper right", fontsize=6.5)
    ax_a.set_ylim(0, max(total) * 1.18)

    # (b) 端点选择质量：实际/可实现
    colors = ["#bdbdbd"] * len(rows)
    for index, row in enumerate(rows):
        if labels[index] in ("S2", "S5"):
            colors[index] = "#1f5fa8"
    ax_b.bar(x, ratio, color=colors, edgecolor="black", linewidth=0.4, alpha=0.9)
    ax_b.axhline(1.0, color="black", linewidth=0.8, linestyle="--")
    for index, value in enumerate(ratio):
        ax_b.text(index, value + 0.03, f"{value:.2f}x", ha="center", va="bottom", fontsize=6.2)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(labels)
    ax_b.set_ylabel("realized / achievable seam")
    ax_b.set_xlabel("seam-refinement step")
    ax_b.set_title("(b) endpoint quality", fontsize=8, loc="left")
    ax_b.grid(axis="y", alpha=0.25, linewidth=0.4)
    ax_b.set_ylim(0, max(ratio) * 1.22)

    fig.tight_layout()
    _save(fig, out_stem)

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / f"{out_stem}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["step", "total_mean", "total_std", "internal_mean", "connection_mean",
             "seam_ratio_mean", "total_gain_vs_S0_pct", "seam_gain_vs_S0_pct"]
        )
        for row in rows:
            writer.writerow(
                [
                    row["step"],
                    row["total_mean"],
                    row["total_std"],
                    row["internal_mean"],
                    row["connection_mean"],
                    row["seam_ratio_mean"],
                    row["total_gain_vs_S0_pct"],
                    row["seam_gain_vs_S0_pct"],
                ]
            )
    print(f"  written: {OUT / (out_stem + '.csv')}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="接缝消融图")
    parser.add_argument(
        "--study", default="results/seam_steps_instances/study.json"
    )
    parser.add_argument("--out", default="fig_ablation")
    args = parser.parse_args(argv)

    path = Path(args.study)
    if not path.is_absolute():
        path = _REPO_ROOT / path
    rows = _load(path)
    use_ieee_style()
    plot(rows, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
