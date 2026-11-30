"""画 K 趋势图：V2 vs SA 的绝对成本与相对改进。

数据来自主基线合并结果：
``results/baselines/one_pass_*/combined.json`` 与
``results/baselines/scaling/large_168/combined.json``。

用法::

    python scripts/plot_k_trend.py
    python scripts/plot_k_trend.py --out results/baselines/fig_k_trend
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# IEEE 样式：Times + STIX、8 pt、细线、Type 42 字体。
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

_REPO_ROOT = Path(__file__).resolve().parents[1]

#: (instance 目录, K)
INSTANCES: "List[Tuple[str, int]]" = [
    ("one_pass_30_k3", 3),
    ("one_pass_60", 5),
    ("one_pass_100_k10", 10),
]

SCALING = ("scaling/large_168", 14)


def _read_means(path: Path, budget: str) -> Dict[str, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("budgets", {}).get(str(budget), [])
    out: Dict[str, float] = {}
    for row in rows:
        arm = row.get("arm")
        mean = row.get("mean")
        if arm in ("V2", "SA") and mean is not None:
            out[arm] = float(mean)
    return out


def collect(root: Path) -> "List[Dict[str, object]]":
    rows: "List[Dict[str, object]]" = []
    for name, k in INSTANCES:
        path = root / "results" / "baselines" / name / "combined.json"
        if not path.exists():
            raise FileNotFoundError(path)
        for budget in ("2000", "5000"):
            means = _read_means(path, budget)
            if {"V2", "SA"} <= means.keys():
                rows.append(
                    {
                        "instance": name,
                        "K": k,
                        "budget": int(budget),
                        "V2": means["V2"],
                        "SA": means["SA"],
                        "relative_pct": (means["SA"] - means["V2"]) / means["V2"] * 100.0,
                    }
                )
    path = root / "results" / "baselines" / SCALING[0] / "combined.json"
    if path.exists():
        means = _read_means(path, "2000")
        if {"V2", "SA"} <= means.keys():
            rows.append(
                {
                    "instance": SCALING[0],
                    "K": SCALING[1],
                    "budget": 2000,
                    "V2": means["V2"],
                    "SA": means["SA"],
                    "relative_pct": (means["SA"] - means["V2"]) / means["V2"] * 100.0,
                }
            )
    rows.sort(key=lambda r: (int(r["budget"]), int(r["K"])))
    return rows


def plot(rows: "Sequence[Dict[str, object]]", out_base: Path) -> None:
    ks = sorted({int(r["K"]) for r in rows})
    positions = {k: i for i, k in enumerate(ks)}

    fig, (ax_abs, ax_rel) = plt.subplots(
        1, 2, figsize=(7.16, 3.0), gridspec_kw={"width_ratios": [1.0, 1.15]}
    )

    # 左图：2k 预算的绝对均值
    v2_abs = {int(r["K"]): float(r["V2"]) for r in rows if int(r["budget"]) == 2000}
    sa_abs = {int(r["K"]): float(r["SA"]) for r in rows if int(r["budget"]) == 2000}
    ax_abs.plot(
        [positions[k] for k in ks if k in v2_abs],
        [v2_abs[k] for k in ks if k in v2_abs],
        marker="o",
        color="#1f5fa8",
        linewidth=1.8,
        label="BOIS (ours)",
    )
    ax_abs.plot(
        [positions[k] for k in ks if k in sa_abs],
        [sa_abs[k] for k in ks if k in sa_abs],
        marker="s",
        color="#d1701f",
        linewidth=1.8,
        label="SA",
    )
    ax_abs.set_xticks(range(len(ks)))
    ax_abs.set_xticklabels([str(k) for k in ks])
    ax_abs.set_xlabel("Number of cup groups $K$")
    ax_abs.set_ylabel("Mean exact cost (2,000 evals)")
    ax_abs.set_title("(a) Absolute cost", fontsize=9.5, loc="left")
    ax_abs.grid(alpha=0.25, linewidth=0.6)
    ax_abs.legend(frameon=False, fontsize=8)

    # 右图：相对改进（正 = SA 更差，V2 更好）
    rel_2k = {int(r["K"]): float(r["relative_pct"]) for r in rows if int(r["budget"]) == 2000}
    rel_5k = {int(r["K"]): float(r["relative_pct"]) for r in rows if int(r["budget"]) == 5000}
    ax_rel.axhline(0.0, color="black", linewidth=0.9)
    ax_rel.axhspan(0, 100, color="#2a9d5c", alpha=0.06)
    ax_rel.axhspan(-100, 0, color="#c0392b", alpha=0.06)
    ax_rel.plot(
        [positions[k] for k in ks if k in rel_2k],
        [rel_2k[k] for k in ks if k in rel_2k],
        marker="o",
        color="#1f5fa8",
        linewidth=1.8,
        label="2,000 evals",
    )
    ax_rel.plot(
        [positions[k] for k in ks if k in rel_5k],
        [rel_5k[k] for k in ks if k in rel_5k],
        marker="^",
        color="#7a3e9d",
        linewidth=1.8,
        linestyle="--",
        label="5,000 evals",
    )
    for k in ks:
        if k in rel_2k:
            last = k == ks[-1]
            ax_rel.annotate(
                f"{rel_2k[k]:+.1f}%",
                (positions[k], rel_2k[k]),
                textcoords="offset points",
                xytext=(-6, 8) if last else (0, 8),
                ha="right" if last else "center",
                fontsize=7.5,
                color="#1f5fa8",
            )
        if k in rel_5k:
            ax_rel.annotate(
                f"{rel_5k[k]:+.1f}%",
                (positions[k], rel_5k[k]),
                textcoords="offset points",
                xytext=(0, -14),
                ha="center",
                fontsize=7.5,
                color="#7a3e9d",
            )
    ax_rel.set_xticks(range(len(ks)))
    ax_rel.set_xticklabels([str(k) for k in ks])
    ax_rel.set_xlim(-0.35, len(ks) - 0.55)
    ax_rel.set_xlabel("Number of cup groups $K$")
    ax_rel.set_ylabel("SA cost above BOIS (%)")
    ax_rel.set_title("(b) Relative gap (positive = BOIS better)", fontsize=9.5, loc="left")
    ax_rel.grid(alpha=0.25, linewidth=0.6)
    ax_rel.legend(frameon=False, fontsize=8, loc="upper left")

    fig.tight_layout()
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def write_csv(rows: "Sequence[Dict[str, object]]", path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["instance", "K", "budget", "V2", "SA", "relative_pct"]
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="画 K 趋势图")
    parser.add_argument(
        "--out",
        default="results/baselines/fig_k_trend",
        help="输出前缀（会写 .png/.pdf/.csv）",
    )
    args = parser.parse_args(argv)

    rows = collect(_REPO_ROOT)
    out_base = Path(args.out)
    if not out_base.is_absolute():
        out_base = _REPO_ROOT / out_base
    plot(rows, out_base)
    write_csv(rows, out_base.with_suffix(".csv"))

    print("K  trend (relative = SA above V2, positive means V2 better):")
    for row in rows:
        print(
            f"  K={row['K']:>2}  budget={row['budget']:>4}  "
            f"V2={row['V2']:.1f}  SA={row['SA']:.1f}  "
            f"rel={row['relative_pct']:+.2f}%"
        )
    print(f"\nwritten: {out_base.with_suffix('.png')}")
    print(f"written: {out_base.with_suffix('.pdf')}")
    print(f"written: {out_base.with_suffix('.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
