"""Rebuild Main Figure 6 from the frozen R2-B fold-summary record only."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "figure_data" / "oem_r2b_fold_summary_frozen.csv"
EXPECTED = {
    "F01": (-3.19, 1.28, -2.36, 2.11),
    "F02": (3.25, 1.90, 3.70, 0.60),
    "F03": (1.35, 4.38, 1.28, 3.90),
    "F04": (-1.33, 0.95, 1.06, 1.10),
    "F05": (0.12, 1.77, 1.12, 0.99),
}


def load_rows() -> list[dict[str, str]]:
    with FROZEN.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [row["fold"] for row in rows] != list(EXPECTED):
        raise ValueError("Frozen summary must contain F01-F05 exactly once and in order")
    required = (
        "n_paired_seeds",
        "Delta_F_Overall_pp_mean",
        "Delta_F_Overall_pp_sample_SD",
        "Delta_F_Macro_pp_mean",
        "Delta_F_Macro_pp_sample_SD",
    )
    for row in rows:
        if int(row["n_paired_seeds"]) != 3:
            raise ValueError(f"Unexpected seed count for {row['fold']}")
        for key in required[1:]:
            if not np.isfinite(float(row[key])):
                raise ValueError(f"Non-finite frozen value: {row['fold']} / {key}")
        observed = (
            float(row["Delta_F_Overall_pp_mean"]),
            float(row["Delta_F_Overall_pp_sample_SD"]),
            float(row["Delta_F_Macro_pp_mean"]),
            float(row["Delta_F_Macro_pp_sample_SD"]),
        )
        for actual, expected in zip(observed, EXPECTED[row["fold"]]):
            if round(actual, 2) != expected:
                raise ValueError(f"Frozen source differs from verified S7 summary for {row['fold']}")
    return rows


def build(output: Path, preview: Path | None = None) -> None:
    rows = load_rows()
    folds = [row["fold"] for row in rows]
    overall = np.array([float(row["Delta_F_Overall_pp_mean"]) for row in rows])
    overall_sd = np.array([float(row["Delta_F_Overall_pp_sample_SD"]) for row in rows])
    macro = np.array([float(row["Delta_F_Macro_pp_mean"]) for row in rows])
    macro_sd = np.array([float(row["Delta_F_Macro_pp_sample_SD"]) for row in rows])

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "font.size": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    x = np.arange(len(folds))
    width = 0.34
    series = (
        (overall, overall_sd, -width / 2, "#315F8C", "Overall mIoU"),
        (macro, macro_sd, width / 2, "#25877E", "Macro-geography mIoU"),
    )
    for means, sds, offset, color, label in series:
        bars = ax.bar(
            x + offset,
            means,
            width,
            color=color,
            edgecolor="#24333F",
            linewidth=0.55,
            label=label,
            zorder=3,
        )
        for bar, mean in zip(bars, means):
            dy = 0.14 if mean >= 0 else -0.14
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                mean + dy,
                f"{mean:+.2f}",
                ha="center",
                va="bottom" if mean >= 0 else "top",
                color="#20262B",
                fontsize=8.2,
                clip_on=False,
            )

    ax.axhline(0, color="#B8C2CC", linewidth=0.75, zorder=2)
    ax.set_xticks(x, folds)
    ax.set_xlim(-0.55, len(folds) - 0.45)
    ax.set_ylim(-6.0, 7.0)
    ax.set_yticks(np.arange(-6, 8, 2))
    ax.set_ylabel("Effect (percentage points)")
    ax.set_xlabel("Held-out OpenEarthMap fold")
    ax.grid(axis="y", color="#D9DEE2", linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, ncol=2, handlelength=1.4, columnspacing=1.4)
    fig.text(
        0.5,
        0.015,
        "Bars: means across three paired seeds; seed-level variability is reported in Supplementary S7.",
        ha="center",
        va="bottom",
        fontsize=8.2,
        color="#343A40",
    )
    fig.subplots_adjust(left=0.11, right=0.985, bottom=0.14, top=0.94)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", metadata={"Title": "OpenEarthMap direct Feature comparison"})
    if preview:
        preview.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview, dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "figures" / "figure6_oem_direct_comparisons.pdf")
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    build(args.output.resolve(), args.preview.resolve() if args.preview else None)
    print(f"Generated {args.output.resolve()} from {FROZEN}")
