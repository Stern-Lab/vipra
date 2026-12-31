#!/usr/bin/env python3
"""Supplementary Figure S4: percent change in support-weighted AP, ESMFold and OpenFold against ESM2.

Usage: make_supp_figure4_embedding_change.py [after|before]
  after  (default) per-term AP averaged over folds with at least one positive; published
  before           empty folds scored AP = 0; reproduces reference_stats.tsv

Panels are drawn by benchmark_delta_panels.py, vendored from the thesis figure code.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_delta_panels as panels

HERE = Path(__file__).resolve().parent
RELEASE_ROOT = HERE.parents[2]
OUT_FIGS = RELEASE_ROOT / "outputs/figures"
OUT_TABLES = RELEASE_ROOT / "outputs/tables"

STAT_COLUMNS = [
    "mean_delta_percentage_points",
    "median_delta_percentage_points",
    "p_two_sided_exact_wilcoxon",
    "q_holm_within_comparison",
]


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "after"
    assert mode in ("after", "before"), f"mode must be after or before, got {mode!r}"
    panels.MODE = mode
    tag = "empty_fold_fixed" if mode == "after" else "before_fix_check"
    print(f"mode: {mode}")

    sns.set_theme(style="whitegrid", context="talk", font="DejaVu Sans")
    plt.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 120,
        "savefig.dpi": 300, "savefig.bbox": "tight",
    })

    delta, tests = panels.summarize_delta()

    reference = pd.read_csv(panels.EMBEDDING_STATS, sep="\t")
    gap = (tests[STAT_COLUMNS].reset_index(drop=True) - reference[STAT_COLUMNS]).abs().max()
    print("max |diff| vs reference stats:")
    print(gap.to_string())
    if mode == "before":
        assert gap.max() < 1e-9, "'before' must reproduce the reference statistics"
        assert (tests["significance"].values == reference["significance"].values).all()

    OUT_FIGS.mkdir(parents=True, exist_ok=True)
    OUT_TABLES.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.6, 6.8))
    fig._thesis_axis_label_size = 17
    fig._thesis_ytick_label_size = 14
    panels.plot_delta(ax, delta, tests)
    fig_path = OUT_FIGS / f"supp_figure_s4_embedding_pct_change_{tag}.png"
    fig.savefig(fig_path, dpi=400, bbox_inches="tight")
    plt.close(fig)

    tab = OUT_TABLES / f"supp_figure_s4_embedding_pct_change_stats_{tag}.tsv"
    tests.to_csv(tab, sep="\t", index=False)
    print(f"wrote {fig_path}")
    print(f"wrote {tab}")


if __name__ == "__main__":
    main()
